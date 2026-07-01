from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = ROOT_DIR / "data/training"
DEFAULT_PATCH_DIR = ROOT_DIR / "data/tmp"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_SYMBOLS = ("TQQQ", "QQQ", "SPY", "UVXY")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge latest single-day Polygon refresh files into existing 730d Polygon datasets."
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--patch-dir", type=Path, default=DEFAULT_PATCH_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--patch-date", default="20260626")
    parser.add_argument("--symbol", action="append", default=[])
    args = parser.parse_args(argv)

    symbols = tuple(symbol.upper() for symbol in args.symbol) if args.symbol else DEFAULT_SYMBOLS
    args.out_dir.mkdir(parents=True, exist_ok=True)

    symbol_summaries = []
    for symbol in symbols:
        symbol_summaries.append(
            build_symbol(
                symbol=symbol,
                base_dir=args.base_dir,
                patch_dir=args.patch_dir,
                out_dir=args.out_dir,
                patch_date=args.patch_date,
            )
        )

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "out_dir": str(args.out_dir),
        "patch_date": args.patch_date,
        "symbols": symbol_summaries,
        "audit": {
            "polygon_refresh_preferred_on_duplicate_timestamp": True,
            "non_overlapping_base_rows_preserved": True,
            "intended_for_extended_hours_research": True,
        },
    }
    summary_path = args.out_dir / "polygon_latest_day_refresh_summary.json"
    report_path = args.out_dir / "polygon_latest_day_refresh_report.md"
    summary["summary_path"] = str(summary_path)
    summary["report_path"] = str(report_path)
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_symbol(
    *,
    symbol: str,
    base_dir: Path,
    patch_dir: Path,
    out_dir: Path,
    patch_date: str,
) -> dict[str, Any]:
    lower = symbol.lower()
    base_path = base_dir / f"{lower}_1m_730d_polygon.csv"
    patch_path = patch_dir / f"{lower}_polygon_{patch_date}_probe.csv"
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    if not patch_path.exists():
        raise FileNotFoundError(patch_path)

    base = load_frame(base_path, "polygon_base")
    patch = load_frame(patch_path, "polygon_refresh")
    combined = pd.concat([patch, base], ignore_index=True)
    combined = combined.sort_values(["timestamp_dt", "source_priority"]).drop_duplicates(
        "timestamp_dt",
        keep="first",
    )
    combined = combined.sort_values("timestamp_dt").reset_index(drop=True)

    output_path = out_dir / f"{lower}_1m_730d_polygon_refresh.csv"
    source_map_path = out_dir / f"{lower}_1m_730d_polygon_refresh_sources.csv"
    manifest_path = out_dir / f"{lower}_1m_730d_polygon_refresh_manifest.json"

    output_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    combined[output_cols].to_csv(output_path, index=False)
    combined[["timestamp", "source"]].assign(source_symbol=symbol, source_path=str(output_path)).to_csv(
        source_map_path,
        index=False,
    )

    refresh_rows_used = int((combined["source"] == "polygon_refresh").sum())
    overlap_rows = int(base["timestamp_dt"].isin(set(patch["timestamp_dt"])).sum())
    manifest = {
        "symbol": symbol,
        "base_path": str(base_path),
        "patch_path": str(patch_path),
        "output_path": str(output_path),
        "source_map_path": str(source_map_path),
        "manifest_path": str(manifest_path),
        "base_rows": int(len(base)),
        "patch_rows": int(len(patch)),
        "overlap_rows": overlap_rows,
        "rows": int(len(combined)),
        "refresh_rows_used": refresh_rows_used,
        "start_time": str(combined.iloc[0]["timestamp"]) if not combined.empty else "",
        "end_time": str(combined.iloc[-1]["timestamp"]) if not combined.empty else "",
        "zero_volume_refresh_rows": int((patch["volume"] == 0).sum()),
        "generated_at": datetime.now(UTC).isoformat(),
    }
    manifest_path.write_text(json.dumps(to_native(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_frame(path: Path, source: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    frame = frame[required].copy()
    frame["timestamp_dt"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp_dt").drop_duplicates("timestamp_dt").reset_index(drop=True)
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    frame = frame.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    frame["source"] = source
    frame["source_priority"] = 0 if source == "polygon_refresh" else 1
    return frame


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Polygon Latest-Day Refresh",
        "",
        "## Scope",
        "",
        "- Merges forced Polygon single-day refresh files into the existing 730d Polygon datasets.",
        "- Duplicate timestamps prefer the refreshed Polygon day.",
        "- This is intended to remove the latest-day Yahoo pre/post patch where Polygon is now available.",
        "",
        "## Outputs",
        "",
    ]
    for item in summary["symbols"]:
        lines.append(f"- {item['symbol']}: `{item['output_path']}`")
    lines.extend(
        [
            "",
            "## Coverage",
            "",
            "| symbol | base rows | patch rows | refresh rows used | overlap rows | zero-volume refresh rows | end time |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for item in summary["symbols"]:
        lines.append(
            "| {symbol} | {base_rows} | {patch_rows} | {refresh_rows_used} | {overlap_rows} | "
            "{zero_volume_refresh_rows} | {end_time} |".format(**item)
        )
    return "\n".join(lines) + "\n"


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
