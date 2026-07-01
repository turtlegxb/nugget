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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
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
DEFAULT_SIGNALS = (
    ROOT_DIR
    / "data/research/tqqq_time_exit_reduction/fast_resolution_ml_long_hold_v1"
    / "selected_signals.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fast_resolution_limit_entry_stress_20260628_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay fast-resolution ML signals as causal limit-entry TQQQ orders."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bracket", default="t1.00_s0.30_h55")
    parser.add_argument("--selections", default="top1_floor0.55,top1_floor0.60,top1_floor0.70")
    parser.add_argument("--limit-offset-cents", default="-5,-2,0,2,5")
    parser.add_argument("--entry-timeout-bars", default="1,2,3,5,10")
    parser.add_argument("--limit-anchor", choices=("signal_close", "next_open"), default="signal_close")
    parser.add_argument(
        "--feature-gates",
        default="",
        help="Optional semicolon-separated causal gates, e.g. 'prev_15_move_pct<=0.0047;minute<=895'.",
    )
    parser.add_argument("--fill-through-cents", default="2,3,5")
    parser.add_argument("--exit-adverse-cents", default="3,5")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feature_gates = parse_feature_gates(args.feature_gates)
    signals = load_signals(args.signals, args.bracket, parse_str_csv(args.selections), sessions, feature_gates)
    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    config_rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    configs = [
        {
            "selection": selection,
            "limit_offset_cents": offset,
            "entry_timeout_bars": timeout,
        }
        for selection in parse_str_csv(args.selections)
        for offset in parse_float_csv(args.limit_offset_cents)
        for timeout in parse_int_csv(args.entry_timeout_bars)
    ]

    for config in configs:
        source = signals[signals["selection"].eq(config["selection"])].copy()
        if source.empty:
            continue
        orders = build_orders(source, sessions, config, args)
        if orders.empty:
            continue
        for scenario in scenarios:
            trades, fill_audit = replay_orders(orders, sessions, args, scenario)
            row = build_row(
                config=config,
                orders=orders,
                scenario=scenario,
                trades=trades,
                fill_audit=fill_audit,
                split_date=split_date,
                recent_start=recent_start,
                args=args,
            )
            rows.append(row)
            key = row_key(row)
            trades_by_key[key] = trades
            orders_by_key[key] = orders

    config_rows = aggregate_configs(rows, scenario_count=len(scenarios), min_validation_trades=args.min_validation_trades)
    rows.sort(key=scenario_sort_key, reverse=True)
    config_rows.sort(key=config_sort_key, reverse=True)

    summary_csv = args.out_dir / "fast_resolution_limit_entry_scenario_summary.csv"
    config_csv = args.out_dir / "fast_resolution_limit_entry_config_summary.csv"
    summary_json = args.out_dir / "fast_resolution_limit_entry_summary.json"
    report_path = args.out_dir / "fast_resolution_limit_entry_report.md"
    write_rows(summary_csv, rows)
    write_rows(config_csv, config_rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = row_key(row)
        trades_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        write_rows(trades_path, trades_by_key[key])
        orders_by_key[key].to_csv(orders_path, index=False)
        trade_files[key] = str(trades_path)
        order_files[key] = str(orders_path)

    summary = {
        "data": str(args.data),
        "signals": str(args.signals),
        "out_dir": str(args.out_dir),
        "bracket": args.bracket,
        "limit_anchor": args.limit_anchor,
        "feature_gates": [gate_to_string(gate) for gate in feature_gates],
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "source_signal_rows": int(len(signals)),
        "configs": len(config_rows),
        "scenario_rows": len(rows),
        "scenarios": [scenario.key for scenario in scenarios],
        "passing_rows": int(sum(bool(row.get("manufacturing_pass", False)) for row in rows)),
        "passing_configs_all_stress": int(sum(bool(row.get("all_stress_manufacturing_pass", False)) for row in config_rows)),
        "audit": {
            "uses_existing_walkforward_selected_signals": True,
            "feature_gate_thresholds_are_explicit_inputs": True,
            "limit_price_known_at_signal_time": args.limit_anchor == "signal_close",
            "fill_search_starts_signal_index_plus_one": True,
            "all_entries_are_limit_orders": True,
            "no_daily_best_score_reselection": True,
            "no_future_function_added": True,
        },
        "top_config_rows": config_rows[:40],
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "order_files": order_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "config_csv": str(config_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_signals(
    path: Path,
    bracket: str,
    selections: list[str],
    sessions: dict[str, Any],
    feature_gates: list[tuple[str, str, float]],
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[frame["bracket"].astype(str).eq(bracket) & frame["selection"].astype(str).isin(selections)].copy()
    frame = frame[frame["session_date"].isin(sessions.keys())].copy()
    for feature, op, threshold in feature_gates:
        if feature not in frame.columns:
            raise RuntimeError(f"Feature gate column not found: {feature}")
        values = pd.to_numeric(frame[feature], errors="coerce")
        if op == "<=":
            frame = frame[values <= threshold].copy()
        elif op == ">=":
            frame = frame[values >= threshold].copy()
        elif op == "<":
            frame = frame[values < threshold].copy()
        elif op == ">":
            frame = frame[values > threshold].copy()
        else:
            raise ValueError(f"Unsupported feature gate operator: {op}")
    return frame.sort_values(["session_date", "signal_index", "selection"]).reset_index(drop=True)


def build_orders(
    signals: pd.DataFrame,
    sessions: dict[str, Any],
    config: dict[str, Any],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    target, stop, hold = parse_bracket(args.bracket)
    offset = float(config["limit_offset_cents"]) / 100.0
    for row in signals.to_dict("records"):
        session = sessions.get(str(row["session_date"]))
        if session is None:
            continue
        signal_index = int(row["signal_index"])
        if signal_index >= len(session) - 1:
            continue
        side = str(row["side"])
        if args.limit_anchor == "signal_close":
            anchor = float(row["close"])
        elif args.limit_anchor == "next_open":
            anchor = float(row["entry"])
        else:
            raise ValueError(f"Unsupported limit anchor: {args.limit_anchor}")
        side_sign = 1.0 if side == "long" else -1.0
        limit_price = round_cent(anchor + side_sign * offset)
        rows.append(
            {
                "session_date": str(row["session_date"]),
                "signal_time": row["signal_time"],
                "signal_index": signal_index,
                "minute": int(row["minute"]),
                "motif": "fast_resolution_limit_entry",
                "variant": f"{config['selection']}_{args.limit_anchor}_off{config['limit_offset_cents']:g}c_to{config['entry_timeout_bars']}",
                "side": side,
                "limit_price": limit_price,
                "entry_timeout_bars": int(config["entry_timeout_bars"]),
                "wf_target_per_share": target,
                "wf_stop_per_share": stop,
                "wf_max_hold_minutes": hold,
                "wf_failure_exit_minutes": 0,
                "wf_failure_min_favorable": 0.0,
                "wf_lock_trigger": 0.0,
                "wf_lock_profit": 0.0,
                "wf_trail_start": 0.0,
                "wf_trail_distance": 0.0,
                "wf_position_scale": 1.0,
                "source_selection": str(row["selection"]),
                "source_bracket": str(row["bracket"]),
                "source_wf_prob": float(row.get("wf_prob", math.nan)),
                "source_market_entry": float(row["entry"]),
                "source_signal_close": float(row["close"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def build_row(
    *,
    config: dict[str, Any],
    orders: pd.DataFrame,
    scenario: FillScenario,
    trades: list[dict[str, Any]],
    fill_audit: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    row: dict[str, Any] = {
        "config_key": config_key(config, args.limit_anchor),
        "selection": config["selection"],
        "limit_anchor": args.limit_anchor,
        "limit_offset_cents": float(config["limit_offset_cents"]),
        "entry_timeout_bars": int(config["entry_timeout_bars"]),
        "source_orders": int(len(orders)),
        "scenario_key": scenario.key,
        "fill_through_cents": scenario.fill_through_cents,
        "exit_adverse_cents": scenario.exit_adverse_cents,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row


def aggregate_configs(rows: list[dict[str, Any]], *, scenario_count: int, min_validation_trades: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["config_key"]), []).append(row)
    out: list[dict[str, Any]] = []
    for key, group in grouped.items():
        first = group[0]
        scenario_keys = {str(row["scenario_key"]) for row in group}
        row = {
            "config_key": key,
            "selection": first["selection"],
            "limit_anchor": first["limit_anchor"],
            "limit_offset_cents": first["limit_offset_cents"],
            "entry_timeout_bars": first["entry_timeout_bars"],
            "source_orders": first["source_orders"],
            "scenarios": len(scenario_keys),
            "all_scenarios_present": len(scenario_keys) == scenario_count,
            "min_validation_trades": min(int(row["validation_trades"]) for row in group),
            "max_validation_trades": max(int(row["validation_trades"]) for row in group),
            "min_validation_win_rate": min(float(row["validation_win_rate"]) for row in group),
            "min_validation_net": min(float(row["validation_total_net_pnl"]) for row in group),
            "min_recent_net": min(float(row["recent_total_net_pnl"]) for row in group),
            "min_all_net": min(float(row["all_total_net_pnl"]) for row in group),
            "min_all_worst_day": min(float(row["all_worst_day"]) for row in group),
            "manufacturing_pass_scenarios": int(sum(bool(row["manufacturing_pass"]) for row in group)),
        }
        row["all_stress_val_sample_ok"] = bool(row["min_validation_trades"] >= int(min_validation_trades))
        row["all_stress_win_ok"] = bool(row["min_validation_win_rate"] >= 0.60)
        row["all_stress_net_ok"] = bool(row["min_validation_net"] > 0.0 and row["min_all_net"] > 0.0)
        row["all_stress_recent_positive"] = bool(row["min_recent_net"] > 0.0)
        row["all_stress_manufacturing_pass"] = bool(
            row["all_scenarios_present"]
            and row["all_stress_val_sample_ok"]
            and row["all_stress_win_ok"]
            and row["all_stress_net_ok"]
            and row["all_stress_recent_positive"]
        )
        out.append(row)
    return out


def config_key(config: dict[str, Any], anchor: str) -> str:
    return (
        f"{config['selection']}|{anchor}|off{float(config['limit_offset_cents']):+g}c|"
        f"timeout{int(config['entry_timeout_bars'])}"
    )


def row_key(row: dict[str, Any]) -> str:
    return f"{row['config_key']}|{row['scenario_key']}"


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("manufacturing_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        -int(row.get("missed_no_touch_orders", 0)),
    )


def config_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("all_stress_manufacturing_pass", False)),
        bool(row.get("all_stress_val_sample_ok", False)),
        bool(row.get("all_stress_win_ok", False)),
        float(row.get("min_validation_net", 0.0)),
        float(row.get("min_recent_net", 0.0)),
        int(row.get("min_validation_trades", 0)),
    )


def parse_bracket(value: str) -> tuple[float, float, int]:
    parts = {}
    for item in value.split("_"):
        if item.startswith("t"):
            parts["target"] = float(item[1:])
        elif item.startswith("s"):
            parts["stop"] = float(item[1:])
        elif item.startswith("h"):
            parts["hold"] = int(float(item[1:]))
    return float(parts["target"]), float(parts["stop"]), int(parts["hold"])


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(item.strip())) for item in raw.split(",") if item.strip()]


def parse_str_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_feature_gates(raw: str) -> list[tuple[str, str, float]]:
    gates: list[tuple[str, str, float]] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        for op in ("<=", ">=", "<", ">"):
            if op in item:
                left, right = item.split(op, 1)
                feature = left.strip()
                if not feature:
                    raise ValueError(f"Invalid feature gate: {item!r}")
                gates.append((feature, op, float(right.strip())))
                break
        else:
            raise ValueError(f"Invalid feature gate: {item!r}")
    return gates


def gate_to_string(gate: tuple[str, str, float]) -> str:
    feature, op, threshold = gate
    return f"{feature}{op}{threshold:g}"


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Fast-Resolution Limit-Entry Stress",
        "",
        "## Summary",
        "",
        f"- source signals: `{summary['signals']}`",
        f"- data: `{summary['data']}`",
        f"- bracket: `{summary['bracket']}`",
        f"- limit anchor: `{summary['limit_anchor']}`",
        f"- feature gates: `{', '.join(summary['feature_gates']) or 'none'}`",
        f"- configs: {summary['configs']}; scenario rows: {summary['scenario_rows']}",
        f"- passing scenario rows: {summary['passing_rows']}",
        f"- passing configs across all stress: {summary['passing_configs_all_stress']}",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        "",
        "## Top Config Rows",
        "",
        "| rank | config | source | min val trades | min val win | min val net | min recent | min all net | all-stress pass |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, row in enumerate(summary["top_config_rows"], start=1):
        lines.append(
            f"| {idx} | `{row['config_key']}` | {row['source_orders']} | "
            f"{row['min_validation_trades']} | {row['min_validation_win_rate']:.1%} | "
            f"${row['min_validation_net']:,.2f} | ${row['min_recent_net']:,.2f} | "
            f"${row['min_all_net']:,.2f} | `{row['all_stress_manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Scenario Rows",
            "",
            "| rank | config | scenario | filled | missed | validation trades | validation win | validation net | recent net | pass |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_rows"], start=1):
        missed = int(row.get("missed_no_touch_orders", 0)) + int(row.get("missed_after_touch_orders", 0))
        lines.append(
            f"| {idx} | `{row['config_key']}` | `{row['scenario_key']}` | "
            f"{row['filled_orders']} | {missed} | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- The signal universe is the existing walk-forward selected fast-resolution ML output.",
            "- Limit price is anchored to the signal bar close and fill search begins at the next bar.",
            "- No same-day best-score reselection is performed in this script.",
            "- The replay uses the same deterministic fill-through and adverse-exit stress harness as the current paper-primary audits.",
            "",
            "## Files",
            "",
            f"- scenario summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- config summary CSV: `{summary['outputs']['config_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
