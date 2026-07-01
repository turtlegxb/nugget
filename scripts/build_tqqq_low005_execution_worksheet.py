from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROBE = ROOT_DIR / "data/research/tqqq_paper_logger_polygon_refresh_low005_20260627_v1/paper_order_probe.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_execution_worksheet_v1"
LIVE_COLUMNS = (
    "live_broker_order_id",
    "live_submitted_at",
    "live_intended_qty",
    "live_submitted_qty",
    "live_submitted_limit_price",
    "live_status",
    "live_touched_observed",
    "live_filled_qty",
    "live_avg_fill_price",
    "live_first_fill_at",
    "live_last_fill_at",
    "live_cancel_at",
    "live_cancel_reason",
    "live_notes",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a compact live-fill worksheet for the active TQQQ low005 paper strategy."
    )
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--policy", default="scale_full_limit_low_patient_1c")
    parser.add_argument("--recent-days", type=int, default=30)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    probe = pd.read_csv(args.probe)
    worksheet = build_worksheet(probe, args.policy)
    recent = recent_slice(worksheet, args.recent_days)

    worksheet_csv = args.out_dir / "active_execution_worksheet.csv"
    recent_csv = args.out_dir / "recent_execution_worksheet.csv"
    report_path = args.out_dir / "execution_worksheet_report.md"
    summary_path = args.out_dir / "execution_worksheet_summary.json"
    worksheet.to_csv(worksheet_csv, index=False)
    recent.to_csv(recent_csv, index=False)

    summary = build_summary(args, worksheet, recent, worksheet_csv, recent_csv, report_path, summary_path)
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_worksheet(probe: pd.DataFrame, policy: str) -> pd.DataFrame:
    if "paper_policy" not in probe.columns:
        raise ValueError("Probe is missing paper_policy.")
    frame = probe[probe["paper_policy"].astype(str) == policy].copy()
    if frame.empty:
        raise ValueError(f"No probe rows matched policy={policy!r}.")
    for column in LIVE_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    frame["signal_time_utc"] = pd.to_datetime(frame["signal_time"], utc=True, errors="coerce")
    frame["signal_time_et"] = frame["signal_time_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d %H:%M:%S%z")
    frame["is_low_tier"] = pd.to_numeric(frame.get("wf_position_scale"), errors="coerce").fillna(0.0) < 0.5
    frame["is_full_tier"] = pd.to_numeric(frame.get("wf_position_scale"), errors="coerce").fillna(0.0) >= 0.999
    frame["paper_limit_price"] = pd.to_numeric(frame["paper_limit_price"], errors="coerce").round(4)
    frame["estimated_intended_qty"] = pd.to_numeric(frame["estimated_intended_qty"], errors="coerce").fillna(0).round().astype(int)
    frame["touch_proxy"] = bool_series(frame.get("touch_hit"))
    frame["through_1c_proxy"] = bool_series(frame.get("through_1c_hit"))
    frame["through_2c_proxy"] = bool_series(frame.get("through_2c_hit"))
    frame["through_3c_proxy"] = bool_series(frame.get("through_3c_hit"))
    frame["queue_ambiguity_proxy"] = bool_series(frame.get("touched_but_not_through_1c"))
    frame["shadow_full_tier_would_block"] = bool_series(frame.get("wf_shadow_full_tier_quality_would_block"))
    frame["live_has_any_value"] = frame[list(LIVE_COLUMNS)].apply(lambda row: any(is_nonblank(item) for item in row), axis=1)
    frame["worksheet_status"] = frame["live_has_any_value"].map(lambda value: "has_live_entry" if value else "needs_live_entry")
    frame = frame.sort_values(["session_date", "signal_index"], ascending=[False, True]).reset_index(drop=True)
    frame.insert(0, "worksheet_id", [f"tqqq_low005_exec_{index:04d}" for index in range(1, len(frame) + 1)])

    columns = [
        "worksheet_id",
        "worksheet_status",
        "strategy_label",
        "paper_policy",
        "session_date",
        "signal_time_utc",
        "signal_time_et",
        "signal_index",
        "minute",
        "side",
        "paper_limit_price",
        "original_limit_price",
        "paper_patient_delta_cents",
        "entry_timeout_bars",
        "estimated_intended_qty",
        "estimated_full_qty",
        "wf_position_scale",
        "is_full_tier",
        "is_low_tier",
        "wf_ext_open_path_gate",
        "wf_ext_open_path_gate_downscaled",
        "wf_shadow_full_tier_quality_pass",
        "shadow_full_tier_would_block",
        "touch_proxy",
        "through_1c_proxy",
        "through_2c_proxy",
        "through_3c_proxy",
        "queue_ambiguity_proxy",
        "touch_time",
        "through_1c_time",
        "through_2c_time",
        "through_3c_time",
        "max_touch_qty_0p10pct_volume",
        "max_touch_qty_0p25pct_volume",
        "max_touch_qty_1p00pct_volume",
        *LIVE_COLUMNS,
    ]
    available = [column for column in columns if column in frame.columns]
    return frame[available]


def recent_slice(worksheet: pd.DataFrame, recent_days: int) -> pd.DataFrame:
    dates = pd.to_datetime(worksheet["session_date"], errors="coerce")
    latest = dates.max()
    if pd.isna(latest):
        return worksheet.head(0).copy()
    cutoff = latest - timedelta(days=int(recent_days))
    return worksheet[dates >= cutoff].copy()


def build_summary(
    args: argparse.Namespace,
    worksheet: pd.DataFrame,
    recent: pd.DataFrame,
    worksheet_csv: Path,
    recent_csv: Path,
    report_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    live_rows = int((worksheet["worksheet_status"] == "has_live_entry").sum())
    touched = int(worksheet["touch_proxy"].sum())
    through_1c = int(worksheet["through_1c_proxy"].sum())
    queue_ambiguous = int(worksheet["queue_ambiguity_proxy"].sum())
    full_tier = int(worksheet["is_full_tier"].sum())
    low_tier = int(worksheet["is_low_tier"].sum())
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "probe": str(args.probe),
        "policy": args.policy,
        "rows": int(len(worksheet)),
        "recent_rows": int(len(recent)),
        "date_start": str(worksheet["session_date"].min()),
        "date_end": str(worksheet["session_date"].max()),
        "full_tier_rows": full_tier,
        "low_tier_rows": low_tier,
        "live_rows": live_rows,
        "historical_proxy": {
            "touch_rows": touched,
            "through_1c_rows": through_1c,
            "queue_ambiguous_rows": queue_ambiguous,
            "touch_rate": touched / len(worksheet) if len(worksheet) else 0.0,
            "through_1c_rate": through_1c / len(worksheet) if len(worksheet) else 0.0,
            "queue_ambiguity_given_touch": queue_ambiguous / touched if touched else 0.0,
        },
        "outputs": {
            "worksheet_csv": str(worksheet_csv),
            "recent_csv": str(recent_csv),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    proxy = summary["historical_proxy"]
    lines = [
        "# TQQQ Low005 Execution Worksheet",
        "",
        "## Summary",
        "",
        f"- generated at: `{summary['generated_at']}`",
        f"- policy: `{summary['policy']}`",
        f"- rows: {summary['rows']} ({summary['date_start']} -> {summary['date_end']})",
        f"- recent rows: {summary['recent_rows']}",
        f"- full-tier rows: {summary['full_tier_rows']}",
        f"- low-tier rows: {summary['low_tier_rows']}",
        f"- rows with live entries: {summary['live_rows']}",
        "",
        "## Historical Queue Proxy",
        "",
        f"- touch rate: {proxy['touch_rate']:.1%}",
        f"- 1c trade-through rate: {proxy['through_1c_rate']:.1%}",
        f"- touched-but-not-1c given touch: {proxy['queue_ambiguity_given_touch']:.1%}",
        "",
        "## How To Use",
        "",
        "- Fill only the `live_*` columns from paper/broker records.",
        "- Keep `live_intended_qty`, `live_submitted_qty`, and `live_submitted_limit_price`; quantity mismatch is part of the execution evidence.",
        "- Mark `live_touched_observed` even when the order does not fill, because queue miss is the main production gate.",
        "- Import with `scripts/import_tqqq_live_fills.py`, then refresh the low005 package.",
        "",
        "## Files",
        "",
    ]
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bool_series(series: Any) -> pd.Series:
    if series is None:
        return pd.Series(dtype=bool)
    return pd.Series(series).astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def is_nonblank(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    return str(value).strip() != ""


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
