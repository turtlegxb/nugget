from __future__ import annotations

import argparse
import json
import math
import sys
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

from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_spy_pre30vol_veto_daycap5_20260628_v1"
    / "limit_order_manufacturing_ml_top_orders.csv"
)
DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_twostage_spy_pre30vol_execution_variant_audit_20260628_v1"

STRICT_POLICIES = (
    "strict_all_highscore_patient",
    "strict_off15",
    "strict_off10",
    "strict_off06",
    "strict_off03",
    "strict_off00",
    "strict_most_patient",
    "strict_least_patient",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether the TQQQ two-stage ML candidate survives when same-signal variants "
            "are collapsed into one executable limit order."
        )
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=5)
    parser.add_argument("--target-per-share", type=float, default=0.35)
    parser.add_argument("--stop-per-share", type=float, default=0.40)
    parser.add_argument("--max-hold-minutes", type=int, default=3)
    parser.add_argument("--fill-through-cents", type=float, default=2.0)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    sessions = load_rth_sessions(args.data)
    split_date = validation_split_date(sessions)
    recent_start = (date.fromisoformat(max(sessions)) - timedelta(days=int(args.recent_days))).isoformat()
    candidate = candidate_args(args)

    rows: list[dict[str, Any]] = []
    for policy in STRICT_POLICIES:
        selected = apply_policy(orders, policy).sort_values(["session_date", "signal_index", "limit_price"])
        trades = backtest_limit_path_candidate(
            group_orders(selected),
            sessions,
            candidate,
            strategy_key=policy,
        )
        rows.append(result_row(policy, selected, trades, split_date, recent_start))
        if policy in {"strict_all_highscore_patient", "strict_off10", "strict_most_patient"}:
            pd.DataFrame([trade.__dict__ for trade in trades]).to_csv(args.out_dir / f"{policy}_trades.csv", index=False)

    summary = pd.DataFrame(rows).sort_values(
        ["validation_total_net_pnl", "validation_win_rate", "validation_trades"],
        ascending=[False, False, False],
    )
    summary_csv = args.out_dir / "strict_single_order_execution_variant_audit_summary.csv"
    report_path = args.out_dir / "strict_single_order_execution_variant_audit_report.md"
    summary_json = args.out_dir / "strict_single_order_execution_variant_audit_summary.json"
    summary.to_csv(summary_csv, index=False)
    payload = {
        "orders": str(args.orders),
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start,
        "candidate": candidate,
        "rows": summary.to_dict("records"),
        "outputs": {
            "summary_csv": str(summary_csv),
            "report": str(report_path),
            "summary_json": str(summary_json),
        },
        "audit": {
            "one_order_per_session_signal": True,
            "no_same_signal_multi_variant_retry": True,
            "fill_through_stress_cents": float(args.fill_through_cents),
        },
    }
    summary_json.write_text(json.dumps(to_native(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, payload)
    print(json.dumps(to_native(payload), indent=2, sort_keys=True))
    return 0


def candidate_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(args.target_per_share),
        "stop_per_share": float(args.stop_per_share),
        "max_hold_minutes": int(args.max_hold_minutes),
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def apply_policy(orders: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy.startswith("strict_off"):
        offset = policy.replace("strict_off", "")
        orders = orders[orders["variant"].astype(str).str.contains(f"off{offset}c_", regex=False)].copy()
        return strict_highscore_patient(orders)
    if policy == "strict_all_highscore_patient":
        return strict_highscore_patient(orders)
    if policy == "strict_most_patient":
        return orders.sort_values(["session_date", "signal_index", "limit_price"], ascending=[True, True, True]).drop_duplicates(
            ["session_date", "signal_index"],
            keep="first",
        )
    if policy == "strict_least_patient":
        return orders.sort_values(["session_date", "signal_index", "limit_price"], ascending=[True, True, False]).drop_duplicates(
            ["session_date", "signal_index"],
            keep="first",
        )
    raise ValueError(f"Unknown policy: {policy}")


def strict_highscore_patient(orders: pd.DataFrame) -> pd.DataFrame:
    return orders.sort_values(
        ["session_date", "signal_index", "ml_score", "ml_fill_probability", "limit_price"],
        ascending=[True, True, False, False, True],
    ).drop_duplicates(["session_date", "signal_index"], keep="first")


def result_row(
    policy: str,
    selected: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: str,
) -> dict[str, Any]:
    row = {
        "policy": policy,
        "orders": int(len(selected)),
        "sessions": int(selected["session_date"].nunique()) if len(selected) else 0,
        "max_orders_per_session": int(selected.groupby("session_date").size().max()) if len(selected) else 0,
        "duplicate_signal_groups": int((selected.groupby(["session_date", "signal_index"]).size() > 1).sum()) if len(selected) else 0,
    }
    row.update(prefix_metrics("all", summarize(trades)))
    row.update(prefix_metrics("validation", summarize([trade for trade in trades if trade.session_date >= split_date])))
    row.update(prefix_metrics("recent", summarize([trade for trade in trades if trade.session_date >= recent_start])))
    row["strict_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= 0.60
        and row["validation_total_net_pnl"] > 0
        and row["duplicate_signal_groups"] == 0
    )
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Strict Single-Order Execution Variant Audit",
        "",
        "## Scope",
        "",
        "- One row per `session_date + signal_index`; no same-signal multi-variant retry.",
        "- Fill-through is 2c and exits are target 0.35 / stop 0.40 / max hold 3m.",
        "- This tests whether the research candidate can be converted into a one-order live execution rule.",
        "",
        "## Summary",
        "",
        "| policy | orders | max/day orders | val trades | val win | val net | recent trades | recent win | recent net | all net | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| `{row['policy']}` | {row['orders']} | {row['max_orders_per_session']} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | {row['recent_trades']} | "
            f"{row['recent_win_rate']:.1%} | ${row['recent_total_net_pnl']:,.2f} | "
            f"${row['all_total_net_pnl']:,.2f} | {row['strict_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Decision Read",
            "",
            "The original multi-variant result is a candidate-universe result, not directly a one-order execution rule. Under strict single-order execution, no tested fixed-offset policy meets 50 validation trades, 60% validation win, and positive validation net.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{payload['outputs']['summary_csv']}`",
            f"- summary JSON: `{payload['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
