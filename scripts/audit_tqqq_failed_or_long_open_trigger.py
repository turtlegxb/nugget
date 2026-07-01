from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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
from scan_tqqq_extended_open_triggers import (  # noqa: E402
    build_context_flags,
    build_context_specs,
    build_signal_specs,
    load_extended_features,
    precompute_signals,
)
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    parse_float_csv,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_PRIOR_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_trigger_scan_failed_or_long_focus_priorafter_fill3_polygon_refresh_20260627_v1"
    / "failed_or_long_priorafter_q65_fill3_enriched_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_failed_or_long_open_trigger_audit_20260627_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit the failed-opening-range long trigger with unified fill/participation stress."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--prior-trades", type=Path, default=DEFAULT_PRIOR_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--signal-name", default="failed_or_long_or30_buf0_cp0.55")
    parser.add_argument("--context-name", default="tqqq_path_prior_after_range_pct_high_pastq0.65")
    parser.add_argument("--target", type=float, default=0.45)
    parser.add_argument("--stop", type=float, default=0.60)
    parser.add_argument("--max-hold", type=int, default=20)
    parser.add_argument("--patient-offset-cents", type=float, default=3.0)
    parser.add_argument("--entry-timeout-bars", type=int, default=3)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", default="1,2,3,5")
    parser.add_argument("--exit-adverse-cents", default="3,5")
    parser.add_argument("--participation-scenarios", default="full,part010")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extended = load_extended_features(args.extended_features)
    signal_spec = find_named(build_signal_specs(), args.signal_name, "signal")
    context_spec = find_named(build_context_specs(extended), args.context_name, "context")
    signals = precompute_signals(sessions, [signal_spec])[args.signal_name]
    context_flags, context_audit = build_context_flags(
        extended,
        [context_spec],
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )
    gated_signals = [
        signal for signal in signals if context_flags[args.context_name].get(str(signal["session_date"]), False)
    ]
    orders = build_orders(gated_signals, args, signal_spec, context_spec)
    orders_path = args.out_dir / "failed_or_long_priorafter_q65_unified_orders.csv"
    orders.to_csv(orders_path, index=False)
    write_rows(args.out_dir / "failed_or_long_priorafter_q65_context_audit.csv", context_audit)

    scenarios = build_scenarios(args)
    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    for label, scenario in scenarios:
        trades, audit = replay_orders(orders, sessions, args, scenario)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = {
            "scenario_label": label,
            "scenario_key": scenario.key,
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
            "signal_name": args.signal_name,
            "context_name": args.context_name,
            "raw_signals": len(signals),
            "gated_signals": len(gated_signals),
            "orders": len(orders),
            **audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        rows.append(row)
        trades_by_key[f"{label}|{scenario.key}"] = trades

    paired_rows = paired(rows)
    monthly_rows = stability_rows(trades_by_key, split_date, "month")
    quarterly_rows = stability_rows(trades_by_key, split_date, "quarter")
    prior_compare = compare_prior_scan(args.prior_trades, rows)

    rows.sort(key=sort_row, reverse=True)
    paired_rows.sort(key=sort_paired, reverse=True)
    summary_csv = args.out_dir / "failed_or_long_open_trigger_unified_summary.csv"
    paired_csv = args.out_dir / "failed_or_long_open_trigger_unified_paired.csv"
    monthly_csv = args.out_dir / "failed_or_long_open_trigger_monthly_stability.csv"
    quarterly_csv = args.out_dir / "failed_or_long_open_trigger_quarterly_stability.csv"
    summary_json = args.out_dir / "failed_or_long_open_trigger_unified_summary.json"
    report_path = args.out_dir / "failed_or_long_open_trigger_unified_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)
    write_rows(monthly_csv, monthly_rows)
    write_rows(quarterly_csv, quarterly_rows)

    trade_files: dict[str, str] = {}
    for key, trades in trades_by_key.items():
        label, scenario_key = key.split("|", 1)
        if label == "full" and ("fill3c" in scenario_key or "fill5c" in scenario_key):
            path = args.out_dir / f"failed_or_long_priorafter_q65_{safe_name(label + '_' + scenario_key)}_trades.csv"
            write_rows(path, trades)
            trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "signal_name": args.signal_name,
        "context_name": args.context_name,
        "raw_signals": len(signals),
        "gated_signals": len(gated_signals),
        "orders": len(orders),
        "scenarios": len(scenarios),
        "prior_scan_compare": prior_compare,
        "audit": {
            "uses_existing_signal_family_without_retraining": True,
            "extended_context_threshold_uses_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "limit_order_starts_at_signal_index_plus_one": True,
            "unified_replay_supports_participation_caps": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "top_paired_rows": paired_rows[:20],
        "trade_files": trade_files,
        "outputs": {
            "orders": str(orders_path),
            "summary_csv": str(summary_csv),
            "paired_csv": str(paired_csv),
            "monthly_csv": str(monthly_csv),
            "quarterly_csv": str(quarterly_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def find_named(items: list[dict[str, Any]], name: str, kind: str) -> dict[str, Any]:
    for item in items:
        if str(item["name"]) == name:
            return item
    raise ValueError(f"{kind} not found: {name}")


def build_orders(
    signals: list[dict[str, Any]],
    args: argparse.Namespace,
    signal_spec: dict[str, Any],
    context_spec: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for signal in signals:
        side = str(signal["side"])
        offset = float(args.patient_offset_cents) / 100.0
        signal_close = float(signal["signal_close"])
        if side == "long":
            limit_price = round_cent(signal_close - offset)
        else:
            limit_price = round_cent(signal_close + offset)
        rows.append(
            {
                "strategy_key": "failed_or_long_priorafter_q65_unified",
                "session_date": str(signal["session_date"]),
                "motif": str(signal_spec["family"]),
                "signal_name": str(signal_spec["name"]),
                "context_name": str(context_spec["name"]),
                "side": side,
                "signal_index": int(signal["signal_index"]),
                "signal_time": signal["signal_time"],
                "signal_close": signal_close,
                "limit_price": limit_price,
                "entry_timeout_bars": int(args.entry_timeout_bars),
                "wf_target_per_share": float(args.target),
                "wf_stop_per_share": float(args.stop),
                "wf_max_hold_minutes": int(args.max_hold),
                "wf_failure_exit_minutes": 0,
                "wf_failure_min_favorable": 0.0,
                "wf_lock_trigger": 0.0,
                "wf_lock_profit": 0.0,
                "wf_trail_start": 0.0,
                "wf_trail_distance": 0.0,
                "wf_position_scale": 1.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def build_scenarios(args: argparse.Namespace) -> list[tuple[str, FillScenario]]:
    selected = {item.strip().lower() for item in str(args.participation_scenarios).split(",") if item.strip()}
    out: list[tuple[str, FillScenario]] = []
    for fill in parse_float_csv(args.fill_through_cents):
        for exit_adv in parse_float_csv(args.exit_adverse_cents):
            if "full" in selected:
                out.append(("full", FillScenario(fill, 100.0, 1.0, exit_adv)))
            if "part010" in selected:
                out.append(("part010", FillScenario(fill, 0.10, 0.25, exit_adv)))
    return out


def paired(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[float, float], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_key.setdefault((float(row["fill_through_cents"]), float(row["exit_adverse_cents"])), {})[
            str(row["scenario_label"])
        ] = row
    out: list[dict[str, Any]] = []
    for (fill, exit_adv), scenarios in by_key.items():
        full = scenarios.get("full")
        part = scenarios.get("part010")
        if not full or not part:
            continue
        min_net = min(float(full["validation_total_net_pnl"]), float(part["validation_total_net_pnl"]))
        min_recent = min(float(full["recent_total_net_pnl"]), float(part["recent_total_net_pnl"]))
        min_trades = min(int(full["validation_trades"]), int(part["validation_trades"]))
        min_win = min(float(full["validation_win_rate"]), float(part["validation_win_rate"]))
        worst_dd = min(float(full["validation_max_drawdown"]), float(part["validation_max_drawdown"]))
        out.append(
            {
                "fill_through_cents": fill,
                "exit_adverse_cents": exit_adv,
                "full_validation_trades": int(full["validation_trades"]),
                "full_validation_win_rate": float(full["validation_win_rate"]),
                "full_validation_net_pnl": float(full["validation_total_net_pnl"]),
                "full_validation_max_drawdown": float(full["validation_max_drawdown"]),
                "full_recent_net_pnl": float(full["recent_total_net_pnl"]),
                "part010_validation_trades": int(part["validation_trades"]),
                "part010_validation_win_rate": float(part["validation_win_rate"]),
                "part010_validation_net_pnl": float(part["validation_total_net_pnl"]),
                "part010_validation_max_drawdown": float(part["validation_max_drawdown"]),
                "part010_recent_net_pnl": float(part["recent_total_net_pnl"]),
                "min_validation_trades": min_trades,
                "min_validation_win_rate": min_win,
                "min_validation_net_pnl": min_net,
                "worst_validation_drawdown": worst_dd,
                "min_recent_net_pnl": min_recent,
                "both_manufacturing_pass": bool(full["manufacturing_pass"]) and bool(part["manufacturing_pass"]),
                "paired_score": paired_score(min_net, min_recent, worst_dd, min_trades),
            }
        )
    return out


def paired_score(min_net: float, min_recent: float, worst_dd: float, min_trades: int) -> float:
    sample_penalty = max(0, 50 - int(min_trades)) * 50.0
    return round((float(min_net) + 0.5 * float(min_recent) - sample_penalty) / max(abs(float(worst_dd)), 1.0), 6)


def stability_rows(trades_by_key: dict[str, list[dict[str, Any]]], split_date: str, bucket: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, trades in trades_by_key.items():
        if not key.startswith("full|"):
            continue
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for trade in trades:
            if str(trade["session_date"]) < split_date:
                continue
            session_date = str(trade["session_date"])
            if bucket == "month":
                bucket_key = session_date[:7]
            else:
                month = int(session_date[5:7])
                bucket_key = f"{session_date[:4]}-Q{((month - 1) // 3) + 1}"
            buckets[bucket_key].append(trade)
        for bucket_key, items in sorted(buckets.items()):
            net = sum(float(item["net_pnl"]) for item in items)
            wins = sum(1 for item in items if float(item["net_pnl"]) > 0)
            rows.append(
                {
                    "scenario": key,
                    "bucket_type": bucket,
                    "bucket": bucket_key,
                    "trades": len(items),
                    "win_rate": wins / len(items) if items else 0.0,
                    "net_pnl": net,
                    "worst_trade": min((float(item["net_pnl"]) for item in items), default=0.0),
                }
            )
    return rows


def compare_prior_scan(prior_path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    full = next(
        (
            row
            for row in rows
            if str(row["scenario_label"]) == "full"
            and float(row["fill_through_cents"]) == 3.0
            and float(row["exit_adverse_cents"]) == 3.0
        ),
        None,
    )
    if not full or not prior_path.exists():
        return {"available": False}
    prior = pd.read_csv(prior_path)
    prior_all_net = float(prior["net_pnl"].sum())
    prior_all_trades = int(len(prior))
    prior_all_win = float((prior["net_pnl"] > 0).sum() / len(prior)) if len(prior) else 0.0
    return {
        "available": True,
        "prior_trades": prior_all_trades,
        "unified_trades": int(full["all_trades"]),
        "prior_all_win_rate": round(prior_all_win, 6),
        "unified_all_win_rate": round(float(full["all_win_rate"]), 6),
        "prior_all_net_pnl": round(prior_all_net, 6),
        "unified_all_net_pnl": round(float(full["all_total_net_pnl"]), 6),
        "trade_count_match": prior_all_trades == int(full["all_trades"]),
        "net_pnl_abs_diff": round(abs(prior_all_net - float(full["all_total_net_pnl"])), 6),
    }


def sort_row(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("manufacturing_pass", False)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def sort_paired(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("both_manufacturing_pass", False)),
        float(row.get("paired_score", 0.0)),
        float(row.get("min_validation_net_pnl", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Failed-Opening-Range Trigger Unified Audit",
        "",
        "## Summary",
        "",
        f"- signal: `{summary['signal_name']}`",
        f"- context: `{summary['context_name']}`",
        f"- raw signals: {summary['raw_signals']}; gated signals/orders: {summary['gated_signals']}",
        f"- prior scan compare: `{summary['prior_scan_compare']}`",
        "",
        "## Paired Stress Rows",
        "",
        "| fill | exit adv | pass | min trades | min win | min net | worst DD | min recent | score |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["top_paired_rows"]:
        lines.append(
            f"| {float(row['fill_through_cents']):.0f}c | {float(row['exit_adverse_cents']):.0f}c | "
            f"{bool(row['both_manufacturing_pass'])} | {int(row['min_validation_trades'])} | "
            f"{float(row['min_validation_win_rate']):.1%} | ${float(row['min_validation_net_pnl']):,.2f} | "
            f"${float(row['worst_validation_drawdown']):,.2f} | ${float(row['min_recent_net_pnl']):,.2f} | "
            f"{float(row['paired_score']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- uses existing signal family without retraining: `{summary['audit']['uses_existing_signal_family_without_retraining']}`",
            f"- prior-after features shifted to next decision day: `{summary['audit']['prior_after_features_shifted_to_next_decision_day']}`",
            f"- unified replay supports participation caps: `{summary['audit']['unified_replay_supports_participation_caps']}`",
            f"- no future function added: `{summary['audit']['no_future_function_added']}`",
            "",
            "## Outputs",
            "",
            f"- orders: `{summary['outputs']['orders']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- paired CSV: `{summary['outputs']['paired_csv']}`",
            f"- monthly CSV: `{summary['outputs']['monthly_csv']}`",
            f"- quarterly CSV: `{summary['outputs']['quarterly_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
