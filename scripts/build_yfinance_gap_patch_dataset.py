from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_yfinance_gap_patch_20260626_v1"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build research-only Polygon + yfinance gap-patched 1m datasets."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--symbols",
        default="TQQQ,QQQ,SPY,UVXY",
        help="Comma-separated symbols with standard local file names.",
    )
    parser.add_argument("--min-gap-timestamp", default="", help="Optional UTC ISO lower bound for yfinance rows.")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    min_gap_ts = pd.Timestamp(args.min_gap_timestamp, tz="UTC") if args.min_gap_timestamp else None
    rows: list[dict[str, Any]] = []

    for symbol in parse_symbols(args.symbols):
        paths = symbol_paths(symbol)
        patched, summary = build_symbol_patch(paths["polygon"], paths["yfinance"], min_gap_ts)
        output_path = args.out_dir / f"{symbol.lower()}_1m_polygon_yfinance_patch.csv"
        source_map_path = args.out_dir / f"{symbol.lower()}_1m_polygon_yfinance_patch_sources.csv"
        manifest_path = args.out_dir / f"{symbol.lower()}_1m_polygon_yfinance_patch_manifest.json"
        write_csv(output_path, patched[CSV_COLUMNS].to_dict("records"))
        write_source_map(source_map_path, patched[["timestamp", "source"]].to_dict("records"), symbol, output_path)
        summary.update(
            {
                "symbol": symbol,
                "polygon_path": str(paths["polygon"]),
                "yfinance_path": str(paths["yfinance"]),
                "output_path": str(output_path),
                "source_map_path": str(source_map_path),
                "manifest_path": str(manifest_path),
                "generated_at": datetime.now(UTC).isoformat(),
                "research_only": True,
            }
        )
        manifest_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows.append(summary)

    summary_path = args.out_dir / "gap_patch_summary.json"
    report_path = args.out_dir / "gap_patch_report.md"
    summary = {
        "out_dir": str(args.out_dir),
        "symbols": rows,
        "summary_path": str(summary_path),
        "report_path": str(report_path),
        "generated_at": datetime.now(UTC).isoformat(),
        "audit": {
            "polygon_rows_preserved_when_timestamp_overlaps": True,
            "yfinance_used_only_for_missing_timestamps": True,
            "research_only_patch": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_symbols(raw: str) -> list[str]:
    return [item.strip().upper() for item in raw.split(",") if item.strip()]


def symbol_paths(symbol: str) -> dict[str, Path]:
    lower = symbol.lower()
    return {
        "polygon": ROOT_DIR / f"data/training/{lower}_1m_730d_polygon.csv",
        "yfinance": ROOT_DIR / f"data/training/{lower}_1m_yfinance_prepost_20260625_20260626.csv",
    }


def build_symbol_patch(
    polygon_path: Path,
    yfinance_path: Path,
    min_gap_ts: pd.Timestamp | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    polygon = load_frame(polygon_path, "polygon")
    yfinance = load_frame(yfinance_path, "yfinance")
    polygon_max = polygon["timestamp_dt"].max()
    lower_bound = min_gap_ts if min_gap_ts is not None else polygon_max
    gap = yfinance[yfinance["timestamp_dt"] > lower_bound].copy()
    combined = pd.concat([polygon, gap], ignore_index=True)
    combined = combined.sort_values(["timestamp_dt", "source_priority"]).drop_duplicates("timestamp_dt", keep="first")
    combined = combined.sort_values("timestamp_dt").reset_index(drop=True)
    combined["timestamp"] = combined["timestamp_dt"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    yfinance_added = combined[combined["source"] == "yfinance"]
    return combined, {
        "polygon_rows": int(len(polygon)),
        "yfinance_rows": int(len(yfinance)),
        "yfinance_added_rows": int(len(yfinance_added)),
        "polygon_start_time": fmt_ts(polygon["timestamp_dt"].min()),
        "polygon_end_time": fmt_ts(polygon_max),
        "patched_start_time": fmt_ts(combined["timestamp_dt"].min()),
        "patched_end_time": fmt_ts(combined["timestamp_dt"].max()),
        "yfinance_added_start_time": fmt_ts(yfinance_added["timestamp_dt"].min()) if not yfinance_added.empty else "",
        "yfinance_added_end_time": fmt_ts(yfinance_added["timestamp_dt"].max()) if not yfinance_added.empty else "",
        "yfinance_zero_volume_rows_added": int((yfinance_added["volume"] == 0).sum()) if not yfinance_added.empty else 0,
    }


def load_frame(path: Path, source: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp_dt"] = pd.to_datetime(frame["timestamp"], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp_dt", "open", "high", "low", "close"]).copy()
    frame["volume"] = frame["volume"].fillna(0).clip(lower=0).astype(int)
    frame = frame[frame["high"] >= frame[["open", "close", "low"]].max(axis=1)]
    frame = frame[frame["low"] <= frame[["open", "close", "high"]].min(axis=1)]
    frame["source"] = source
    frame["source_priority"] = 0 if source == "polygon" else 1
    return frame


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_source_map(path: Path, rows: list[dict[str, Any]], symbol: str, output_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["timestamp", "source", "source_symbol", "source_path"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "timestamp": row["timestamp"],
                    "source": row["source"],
                    "source_symbol": symbol,
                    "source_path": str(output_path),
                }
            )
    tmp.replace(path)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Polygon + yfinance Gap Patch",
        "",
        "## Summary",
        "",
        "| symbol | polygon end | patched end | yfinance rows added | zero-volume added |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["symbols"]:
        lines.append(
            f"| `{row['symbol']}` | `{row['polygon_end_time']}` | `{row['patched_end_time']}` | "
            f"{row['yfinance_added_rows']} | {row['yfinance_zero_volume_rows_added']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Polygon rows win on overlapping timestamps.",
            "- yfinance rows are used only after the Polygon dataset end timestamp unless a lower bound is supplied.",
            "- These files are research-only because yfinance extended-hours volume can be zero.",
            "",
            "## Files",
            "",
        ]
    )
    for row in summary["symbols"]:
        lines.append(f"- `{row['symbol']}` patched CSV: `{row['output_path']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_ts(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%S%z")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
