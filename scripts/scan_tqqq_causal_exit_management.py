from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_limit_placement import apply_policy, build_policies  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
    / "low_scale_0p005_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_causal_exit_management_low005_polygon_refresh_v1"

EXIT_COLUMNS = [
    "wf_target_per_share",
    "wf_stop_per_share",
    "wf_max_hold_minutes",
    "wf_failure_exit_minutes",
    "wf_failure_min_favorable",
    "wf_lock_trigger",
    "wf_lock_profit",
    "wf_trail_start",
    "wf_trail_distance",
]


@dataclass(frozen=True)
class ExitVariant:
    name: str
    note: str
    max_hold_cap: int | None = None
    failure_minutes: int | None = None
    failure_min_favorable: float | None = None
    lock_trigger: float | None = None
    lock_profit: float | None = None
    trail_start: float | None = None
    trail_distance: float | None = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan causal exit-management variants on the current TQQQ main strategy orders."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit-policy", default="original_patient_1c")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--fill-through-cents", type=float, default=2.0)
    parser.add_argument("--entry-participation-pct", type=float, default=100.0)
    parser.add_argument("--min-fill-fraction", type=float, default=1.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--write-top-trade-files", type=int, default=20)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_orders = load_orders(args.orders)
    variants = build_variants()
    scenario = FillScenario(
        float(args.fill_through_cents),
        float(args.entry_participation_pct),
        float(args.min_fill_fraction),
        float(args.exit_adverse_cents),
    )
    policy = find_policy(args.limit_policy)

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    for variant in variants:
        adjusted = apply_variant(source_orders, variant)
        placed, policy_audit = apply_policy(adjusted, sessions, policy)
        trades, fill_audit = replay_orders(placed, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        changed_mask = changed_exit_mask(source_orders, adjusted)
        row = {
            "variant_name": variant.name,
            "variant_note": variant.note,
            "scenario_key": scenario.key,
            "limit_policy": policy["name"],
            "source_orders": int(len(source_orders)),
            "exit_changed_orders": int(changed_mask.sum()),
            "exit_changed_order_pct": round(float(changed_mask.mean()), 6) if len(changed_mask) else 0.0,
            "max_hold_cap": variant.max_hold_cap if variant.max_hold_cap is not None else "",
            "failure_minutes": variant.failure_minutes if variant.failure_minutes is not None else "",
            "failure_min_favorable": (
                variant.failure_min_favorable if variant.failure_min_favorable is not None else ""
            ),
            "lock_trigger": variant.lock_trigger if variant.lock_trigger is not None else "",
            "lock_profit": variant.lock_profit if variant.lock_profit is not None else "",
            "trail_start": variant.trail_start if variant.trail_start is not None else "",
            "trail_distance": variant.trail_distance if variant.trail_distance is not None else "",
            **policy_audit,
            **fill_audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        row["validation_net_to_dd"] = round(
            float(row["validation_total_net_pnl"]) / max(abs(float(row["validation_max_drawdown"])), 1.0),
            6,
        )
        row["recent_net_to_dd"] = round(
            float(row["recent_total_net_pnl"]) / max(abs(float(row["recent_max_drawdown"])), 1.0),
            6,
        )
        key = row_key(row)
        rows.append(row)
        trades_by_key[key] = trades
        orders_by_key[key] = placed

    baseline = next(row for row in rows if row["variant_name"] == "baseline_current_exit")
    for row in rows:
        add_deltas(row, baseline)
        row["beats_baseline_primary"] = bool(
            float(row["validation_total_net_pnl"]) > float(baseline["validation_total_net_pnl"])
            and float(row["recent_total_net_pnl"]) > float(baseline["recent_total_net_pnl"])
            and float(row["validation_max_drawdown"]) >= float(baseline["validation_max_drawdown"])
            and float(row["validation_win_rate"]) >= float(baseline["validation_win_rate"])
        )
        row["watchlist_candidate"] = bool(
            row["manufacturing_pass"]
            and float(row["validation_total_net_pnl"]) > float(baseline["validation_total_net_pnl"]) - 100.0
            and float(row["recent_total_net_pnl"]) > 0.0
            and float(row["validation_max_drawdown"]) > float(baseline["validation_max_drawdown"]) + 20.0
        )

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "causal_exit_management_summary.csv"
    summary_json = args.out_dir / "causal_exit_management_summary.json"
    report_path = args.out_dir / "causal_exit_management_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for key in list(dict.fromkeys(row_key(row) for row in rows[: max(1, int(args.write_top_trade_files))])):
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        trades_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_by_key[key].to_csv(orders_path, index=False)
        write_rows(trades_path, trades_by_key[key])
        order_files[key] = str(orders_path)
        trade_files[key] = str(trades_path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "scenario": scenario.key,
        "limit_policy": policy["name"],
        "variants": len(variants),
        "audit": {
            "uses_current_main_strategy_orders": True,
            "entry_signal_selection_unchanged": True,
            "entry_limit_policy": policy["name"],
            "position_sizing_unchanged_except_daily_risk_recomputed_from_same_initial_stop": True,
            "exit_management_uses_only_post_fill_path": True,
            "fill_search_starts_signal_index_plus_one": True,
            "hard_stress": (
                f"{policy['name']}, fill-through {float(args.fill_through_cents):g}c, "
                f"entry participation {float(args.entry_participation_pct):g}%, "
                f"min fill fraction {float(args.min_fill_fraction):g}, "
                f"exit adverse {float(args.exit_adverse_cents):g}c"
            ),
            "overall_no_future_function_pass_for_trade_execution": True,
        },
        "baseline": baseline,
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "order_files": order_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    missing = [column for column in EXIT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Orders file is missing exit columns: {missing}")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def build_variants() -> list[ExitVariant]:
    variants: list[ExitVariant] = [
        ExitVariant("baseline_current_exit", "Current main-strategy exit parameters."),
        ExitVariant("disable_lock", "Disable lock-profit stop movement.", lock_trigger=0.0, lock_profit=0.0),
        ExitVariant("disable_trail", "Disable trailing stop movement.", trail_start=0.0, trail_distance=0.0),
        ExitVariant(
            "disable_lock_and_trail",
            "Disable both lock-profit and trailing stop movement.",
            lock_trigger=0.0,
            lock_profit=0.0,
            trail_start=0.0,
            trail_distance=0.0,
        ),
    ]
    for hold in (5, 8, 10, 11, 12):
        variants.append(
            ExitVariant(
                f"cap_hold_{hold}m",
                f"Cap maximum hold to {hold} minutes while leaving earlier exits unchanged.",
                max_hold_cap=hold,
            )
        )
    for minutes in (2, 3, 4, 5):
        for favorable in (0.03, 0.05, 0.08, 0.10):
            variants.append(
                ExitVariant(
                    f"failure_{minutes}m_mfe{favorable:.2f}".replace(".", "p"),
                    f"Exit at close after {minutes} minutes if MFE is below ${favorable:.2f}/share.",
                    failure_minutes=minutes,
                    failure_min_favorable=favorable,
                )
            )
    for trigger in (0.18, 0.22, 0.26, 0.30, 0.35):
        for lock in (0.00, 0.03, 0.05, 0.08):
            if lock < trigger:
                variants.append(
                    ExitVariant(
                        f"lock_t{trigger:.2f}_l{lock:.2f}".replace(".", "p"),
                        f"Move stop to entry plus/minus ${lock:.2f} after ${trigger:.2f} favorable MFE.",
                        lock_trigger=trigger,
                        lock_profit=lock,
                    )
                )
    for start in (0.25, 0.30, 0.35, 0.40, 0.45):
        for distance in (0.12, 0.16, 0.20, 0.24, 0.30):
            if distance < start:
                variants.append(
                    ExitVariant(
                        f"trail_s{start:.2f}_d{distance:.2f}".replace(".", "p"),
                        f"Trail stop by ${distance:.2f}/share once MFE reaches ${start:.2f}.",
                        trail_start=start,
                        trail_distance=distance,
                    )
                )
    for start in (0.25, 0.30, 0.35, 0.40):
        for distance in (0.12, 0.16, 0.20):
            if distance < start:
                variants.append(
                    ExitVariant(
                        f"lock005_trail_s{start:.2f}_d{distance:.2f}".replace(".", "p"),
                        f"Lock $0.05 after ${start:.2f} MFE and trail by ${distance:.2f}.",
                        lock_trigger=start,
                        lock_profit=0.05,
                        trail_start=start,
                        trail_distance=distance,
                    )
                )
    unique: dict[str, ExitVariant] = {}
    for variant in variants:
        unique[variant.name] = variant
    return list(unique.values())


def find_policy(name: str) -> dict[str, Any]:
    for policy in build_policies():
        if policy["name"] == name:
            return policy
    raise ValueError(f"Limit policy not found: {name}")


def apply_variant(source: pd.DataFrame, variant: ExitVariant) -> pd.DataFrame:
    frame = source.copy()
    if variant.max_hold_cap is not None:
        current = pd.to_numeric(frame["wf_max_hold_minutes"], errors="coerce").fillna(variant.max_hold_cap)
        frame["wf_max_hold_minutes"] = current.clip(upper=int(variant.max_hold_cap)).astype(int)
    if variant.failure_minutes is not None:
        frame["wf_failure_exit_minutes"] = int(variant.failure_minutes)
    if variant.failure_min_favorable is not None:
        frame["wf_failure_min_favorable"] = float(variant.failure_min_favorable)
    if variant.lock_trigger is not None:
        frame["wf_lock_trigger"] = float(variant.lock_trigger)
    if variant.lock_profit is not None:
        frame["wf_lock_profit"] = float(variant.lock_profit)
    if variant.trail_start is not None:
        frame["wf_trail_start"] = float(variant.trail_start)
    if variant.trail_distance is not None:
        frame["wf_trail_distance"] = float(variant.trail_distance)
    frame["wf_exit_management_variant"] = variant.name
    frame["wf_exit_management_note"] = variant.note
    return frame


def changed_exit_mask(before: pd.DataFrame, after: pd.DataFrame) -> pd.Series:
    masks = []
    for column in EXIT_COLUMNS:
        left = pd.to_numeric(before[column], errors="coerce")
        right = pd.to_numeric(after[column], errors="coerce")
        masks.append((left - right).abs() > 1e-12)
    out = masks[0]
    for mask in masks[1:]:
        out = out | mask
    return out.fillna(False)


def add_deltas(row: dict[str, Any], baseline: dict[str, Any]) -> None:
    for key in (
        "validation_total_net_pnl",
        "validation_max_drawdown",
        "validation_win_rate",
        "recent_total_net_pnl",
        "recent_max_drawdown",
        "recent_win_rate",
        "all_total_net_pnl",
        "all_max_drawdown",
    ):
        row[f"delta_{key}"] = round(float(row.get(key, 0.0)) - float(baseline.get(key, 0.0)), 6)


def row_key(row: dict[str, Any]) -> str:
    return str(row["variant_name"])


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    return (
        bool(row.get("manufacturing_pass", False)),
        bool(row.get("beats_baseline_primary", False)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(validation_dd, 1.0),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    baseline = summary["baseline"]
    lines = [
        "# TQQQ Causal Exit Management Scan",
        "",
        "## Conclusion",
        "",
        "- This scan keeps entries, limit placement, fill model, commission, and daily stop unchanged.",
        "- It changes only causal post-fill exit-management fields, then replays the same hard-stress scenario.",
        "- Parameter selection is still research-stage; trade execution is no-future, but any promoted variant needs forward evidence.",
        "",
        "## Baseline",
        "",
        f"- validation: {int(baseline['validation_trades'])} trades, "
        f"{float(baseline['validation_win_rate']):.1%} win, "
        f"${float(baseline['validation_total_net_pnl']):,.2f} net, "
        f"${float(baseline['validation_max_drawdown']):,.2f} DD",
        f"- recent: {int(baseline['recent_trades'])} trades, "
        f"{float(baseline['recent_win_rate']):.1%} win, "
        f"${float(baseline['recent_total_net_pnl']):,.2f} net, "
        f"${float(baseline['recent_max_drawdown']):,.2f} DD",
        "",
        "## Top Rows",
        "",
        "| variant | validation trades | validation win | validation net | validation DD | recent net | recent DD | changed orders | beats baseline | watch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in summary["top_rows"][:30]:
        lines.append(
            f"| `{row['variant_name']}` | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['recent_max_drawdown']):,.2f} | "
            f"{int(row['exit_changed_orders'])} | "
            f"{bool(row.get('beats_baseline_primary', False))} | "
            f"{bool(row.get('watchlist_candidate', False))} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- uses current main strategy orders: `{summary['audit']['uses_current_main_strategy_orders']}`",
            f"- entry signal selection unchanged: `{summary['audit']['entry_signal_selection_unchanged']}`",
            f"- limit policy: `{summary['limit_policy']}`",
            f"- exit management uses only post-fill path: `{summary['audit']['exit_management_uses_only_post_fill_path']}`",
            f"- hard stress: `{summary['audit']['hard_stress']}`",
            "",
            "## Files",
            "",
            f"- Summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- Summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
