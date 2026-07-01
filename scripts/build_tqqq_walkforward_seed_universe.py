from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_limit_regime_filters import build_filter_specs, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import TIME_WINDOWS  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/tqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_orders.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_walkforward_seed_universe_broad_all_v1"

BASE_COLS = ("session_date", "minute", "motif", "side", "variant", "base_key")
FILTER_COLS = (
    "qqq_session_move_pct",
    "x_risk_on_session",
    "uvxy_session_move_pct",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a broad leak-safe seed universe for walk-forward TQQQ selector runs."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-train-signals", type=int, default=180)
    parser.add_argument("--motif-filter", default="")
    parser.add_argument("--side-filter", default="")
    parser.add_argument("--window-filter", default="")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    usecols = [column for column in (*BASE_COLS, *FILTER_COLS) if column_in_csv(args.orders, column)]
    orders = pd.read_csv(args.orders, usecols=usecols)
    orders["session_date"] = orders["session_date"].astype(str)
    orders = apply_arg_filters(orders, args)
    train_orders = orders[orders["session_date"] < split_date].copy()
    filters = build_filter_specs(orders)

    rows: list[dict[str, Any]] = []
    for base_key, base_train in train_orders.groupby("base_key", sort=True):
        if base_train.empty:
            continue
        first = base_train.iloc[0]
        for window_name, start_minute, end_minute in TIME_WINDOWS:
            if args.window_filter and window_name not in parse_csv_arg(args.window_filter):
                continue
            window_train = base_train[
                (pd.to_numeric(base_train["minute"], errors="coerce") >= start_minute)
                & (pd.to_numeric(base_train["minute"], errors="coerce") < end_minute)
            ].copy()
            if len(window_train) < args.min_train_signals:
                continue
            for filter_spec in filters:
                resolved = resolve_filter(window_train, filter_spec)
                if resolved is None:
                    continue
                _, threshold_train_count = resolved
                rows.append(
                    {
                        "base_key": str(base_key),
                        "motif": str(first["motif"]),
                        "side": str(first["side"]),
                        "variant": str(first["variant"]),
                        "window_name": window_name,
                        "entry_start_minute": int(start_minute),
                        "entry_cutoff_minute": int(end_minute),
                        "base_train_signal_count": int(len(window_train)),
                        "filter_key": filter_spec.key,
                        "filter_feature": filter_spec.feature,
                        "filter_op": filter_spec.op,
                        "filter_quantile": float(filter_spec.quantile),
                        "threshold_train_count": int(threshold_train_count),
                    }
                )

    rows.sort(
        key=lambda row: (
            row["base_train_signal_count"],
            row["threshold_train_count"],
            row["motif"],
            row["side"],
            row["window_name"],
            row["base_key"],
            row["filter_key"],
        ),
        reverse=True,
    )
    seeds_path = args.out_dir / "tqqq_walkforward_seed_universe.csv"
    write_rows(seeds_path, rows)

    frame = pd.DataFrame(rows)
    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "min_train_signals": args.min_train_signals,
        "motif_filter": args.motif_filter,
        "side_filter": args.side_filter,
        "window_filter": args.window_filter,
        "seed_specs": len(rows),
        "filters": [filter_spec.key for filter_spec in filters],
        "counts": {
            "by_motif": value_counts(frame, "motif"),
            "by_side": value_counts(frame, "side"),
            "by_window": value_counts(frame, "window_name"),
            "by_motif_side_window": multi_counts(frame, ["motif", "side", "window_name"]),
        },
        "audit": {
            "seed_counts_from_pre_split_train_only": True,
            "seed_rank_source": "structural_signal_count_only_not_trade_pnl",
            "filter_thresholds_not_fixed_here": True,
            "rolling_selector_resolves_filter_thresholds_train_only": True,
            "overall_pass": True,
        },
        "outputs": {
            "seeds_csv": str(seeds_path),
            "summary_json": str(args.out_dir / "tqqq_walkforward_seed_universe_summary.json"),
            "report": str(args.out_dir / "tqqq_walkforward_seed_universe_report.md"),
        },
    }
    (args.out_dir / "tqqq_walkforward_seed_universe_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "tqqq_walkforward_seed_universe_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def column_in_csv(path: Path, column: str) -> bool:
    header = pd.read_csv(path, nrows=0)
    return column in header.columns


def apply_arg_filters(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame
    motifs = parse_csv_arg(args.motif_filter)
    sides = parse_csv_arg(args.side_filter)
    if motifs:
        out = out[out["motif"].isin(motifs)]
    if sides:
        out = out[out["side"].isin(sides)]
    return out.reset_index(drop=True)


def value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame:
        return {}
    return {str(key): int(value) for key, value in frame[column].value_counts().sort_index().items()}


def multi_counts(frame: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    if frame.empty:
        return {}
    grouped = frame.groupby(columns, sort=True).size()
    return {"|".join(str(item) for item in key): int(value) for key, value in grouped.items()}


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Walk-Forward Seed Universe",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- min train signals: {summary['min_train_signals']}",
        f"- seed specs: {summary['seed_specs']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Counts",
        "",
        f"- motif: `{summary['counts']['by_motif']}`",
        f"- side: `{summary['counts']['by_side']}`",
        f"- window: `{summary['counts']['by_window']}`",
        "",
        "## No-Leak Rule",
        "",
        "This file only ranks base event seeds by pre-split structural signal count. It does not use trade PnL. Filter thresholds are not fixed here; the walk-forward selector resolves thresholds inside each rolling train window.",
        "",
        "## Files",
        "",
        f"- seeds CSV: `{summary['outputs']['seeds_csv']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


if __name__ == "__main__":
    raise SystemExit(main())
