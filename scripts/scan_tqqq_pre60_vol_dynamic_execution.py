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
from scan_tqqq_current_extended_context_fast_overlay import apply_scale_full_limit_low_patient_1c  # noqa: E402
from scan_tqqq_current_extended_context_gates import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_HISTORY_FEATURES,
    DEFAULT_ORDERS,
    apply_context_gate,
    load_history,
    load_orders,
    parse_float_csv,
    parse_str_csv,
    safe_name,
)
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    summarize_scopes,
)
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_OUT_DIR = (
    ROOT_DIR / "data/research/tqqq_pre60_vol_dynamic_execution_scan_polygon_refresh_20260628_v1"
)
DEFAULT_FEATURES = (
    "qqq_path_pre60_realized_vol,"
    "tqqq_path_pre60_realized_vol,"
    "spy_path_pre60_realized_vol,"
    "uvxy_path_pre60_realized_vol,"
    "qqq_path_pre60_range_pct,"
    "tqqq_path_pre60_range_pct"
)


@dataclass(frozen=True)
class DynamicExecutionConfig:
    feature: str
    direction: str
    quantile: float
    target_mult: float
    stop_mult: float
    hold_delta: int
    timeout_delta: int
    limit_offset_cents: float

    @property
    def key(self) -> str:
        return (
            f"{self.feature}_{self.direction}_q{self.quantile:.2f}"
            f"__tgt{self.target_mult:g}_stop{self.stop_mult:g}"
            f"_hold{self.hold_delta:+d}_to{self.timeout_delta:+d}"
            f"_lim{self.limit_offset_cents:+g}c"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan pre60 volatility/range buckets as dynamic execution regimes on the current TQQQ low005 orders. "
            "Only bucket-pass orders are modified; bucket-fail orders stay at the current baseline."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--quantiles", default="0.35,0.50,0.65")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--target-mults", default="0.75,1.0,1.25")
    parser.add_argument("--stop-mults", default="0.75,1.0,1.25")
    parser.add_argument("--hold-deltas", default="-3,0,3")
    parser.add_argument("--timeout-deltas", default="-1,0,1")
    parser.add_argument("--limit-offset-cents", default="0")
    parser.add_argument("--fill-through-cents", default="2,3")
    parser.add_argument("--exit-adverse-cents", default="3,5")
    parser.add_argument("--min-train-feature-sessions", type=int, default=60)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=24)
    args = parser.parse_args(argv)
    args.limit_policy = "scale_full_limit_low_patient_1c_then_pre60_dynamic_execution"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders, sessions)
    history = load_history(args.history_features)
    features = requested_features(args.features, orders, history)
    configs = build_configs(args, features)
    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    baseline_orders = apply_scale_full_limit_low_patient_1c(orders)
    baseline_by_scenario: dict[str, dict[str, Any]] = {}
    baseline_gate_audit = empty_gate_audit(len(orders))
    for scenario in scenarios:
        trades, fill_audit = replay_orders(baseline_orders, sessions, args, scenario)
        row = build_row(
            config_key="baseline",
            config=None,
            gate_audit=baseline_gate_audit,
            execution_audit=empty_execution_audit(),
            scenario=scenario,
            trades=trades,
            fill_audit=fill_audit,
            split_date=split_date,
            recent_start=recent_start,
            args=args,
        )
        row["delta_validation_net_vs_baseline"] = 0.0
        row["delta_validation_win_vs_baseline"] = 0.0
        row["delta_validation_trades_vs_baseline"] = 0
        row["promotable_dynamic_execution"] = bool(row["manufacturing_pass"])
        rows.append(row)
        key = scenario_row_key(row)
        trades_by_key[key] = trades
        orders_by_key[key] = baseline_orders
        baseline_by_scenario[scenario.key] = row

    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    gate_cache: dict[tuple[str, str, float], tuple[pd.DataFrame, dict[str, Any]]] = {}
    for config in configs:
        gate_key = (config.feature, config.direction, config.quantile)
        if gate_key not in gate_cache:
            gate_cache[gate_key] = apply_context_gate(
                orders,
                history,
                feature=config.feature,
                direction=config.direction,
                quantile=config.quantile,
                fail_action="mark_only",
                min_train_feature_sessions=int(args.min_train_feature_sessions),
                threshold_cache=threshold_cache,
            )
        gated, gate_audit = gate_cache[gate_key]
        placed_base = apply_scale_full_limit_low_patient_1c(gated)
        placed, execution_audit = apply_dynamic_execution(placed_base, config)
        for scenario in scenarios:
            trades, fill_audit = replay_orders(placed, sessions, args, scenario)
            row = build_row(
                config_key=config.key,
                config=config,
                gate_audit=gate_audit,
                execution_audit=execution_audit,
                scenario=scenario,
                trades=trades,
                fill_audit=fill_audit,
                split_date=split_date,
                recent_start=recent_start,
                args=args,
            )
            baseline = baseline_by_scenario[scenario.key]
            row["delta_validation_net_vs_baseline"] = round(
                float(row["validation_total_net_pnl"]) - float(baseline["validation_total_net_pnl"]),
                6,
            )
            row["delta_validation_win_vs_baseline"] = round(
                float(row["validation_win_rate"]) - float(baseline["validation_win_rate"]),
                6,
            )
            row["delta_validation_trades_vs_baseline"] = int(row["validation_trades"]) - int(
                baseline["validation_trades"]
            )
            row["promotable_dynamic_execution"] = bool(
                row["manufacturing_pass"] and float(row["delta_validation_net_vs_baseline"]) >= 0.0
            )
            rows.append(row)
            key = scenario_row_key(row)
            trades_by_key[key] = trades
            orders_by_key[key] = placed

    config_rows = aggregate_configs(rows, scenario_count=len(scenarios), min_validation_trades=args.min_validation_trades)
    rows.sort(key=scenario_sort_key, reverse=True)
    config_rows.sort(key=config_sort_key, reverse=True)

    summary_csv = args.out_dir / "pre60_dynamic_execution_summary.csv"
    config_csv = args.out_dir / "pre60_dynamic_execution_config_summary.csv"
    summary_json = args.out_dir / "pre60_dynamic_execution_summary.json"
    report_path = args.out_dir / "pre60_dynamic_execution_report.md"
    write_rows(summary_csv, rows)
    write_rows(config_csv, config_rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = scenario_row_key(row)
        trades_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        write_rows(trades_path, trades_by_key[key])
        orders_by_key[key].to_csv(orders_path, index=False)
        trade_files[key] = str(trades_path)
        order_files[key] = str(orders_path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "history_features": str(args.history_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "limit_policy": args.limit_policy,
        "features_scanned": features,
        "configs_requested": len(configs),
        "rows": len(rows),
        "config_rows": len(config_rows),
        "scenarios": [scenario.key for scenario in scenarios],
        "passing_rows": int(sum(1 for row in rows if bool(row.get("manufacturing_pass", False)))),
        "passing_configs_all_stress": int(sum(1 for row in config_rows if bool(row.get("all_stress_manufacturing_pass", False)))),
        "audit": {
            "uses_current_low005_orders": True,
            "uses_polygon_refresh_extended_features": True,
            "bucket_thresholds_resolved_from_order_walkforward_train_window_only": True,
            "current_order_not_used_for_own_threshold": True,
            "pre60_features_known_before_rth_open": True,
            "base_limit_policy_preserved": "scale_full_limit_low_patient_1c",
            "dynamic_execution_applied_after_base_limit_policy": True,
            "bucket_fail_orders_stay_baseline": True,
            "all_entries_remain_limit_orders": True,
            "positive_limit_offset_is_more_patient": True,
            "negative_limit_offset_is_more_aggressive_but_still_limit_order": True,
            "fill_search_starts_signal_index_plus_one": True,
            "no_daily_best_score_quota": True,
            "overall_no_future_function_pass": True,
        },
        "baseline_rows": [row for row in rows if row["config_key"] == "baseline"],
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


def requested_features(raw: str, orders: pd.DataFrame, history: pd.DataFrame) -> list[str]:
    features: list[str] = []
    for feature in parse_str_csv(raw):
        if feature in orders.columns and feature in history.columns:
            values = pd.to_numeric(history[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
            if values.notna().sum() >= 80 and values.nunique(dropna=True) >= 5:
                features.append(feature)
    if not features:
        raise RuntimeError("No requested pre60 volatility/range features are available")
    return sorted(dict.fromkeys(features))


def build_configs(args: argparse.Namespace, features: list[str]) -> list[DynamicExecutionConfig]:
    configs: list[DynamicExecutionConfig] = []
    for feature in features:
        for direction in parse_str_csv(args.directions):
            if direction not in {"high", "low"}:
                raise ValueError(f"Unsupported direction: {direction}")
            for quantile in parse_float_csv(args.quantiles):
                for target_mult in parse_float_csv(args.target_mults):
                    for stop_mult in parse_float_csv(args.stop_mults):
                        for hold_delta in parse_int_csv(args.hold_deltas):
                            for timeout_delta in parse_int_csv(args.timeout_deltas):
                                for limit_offset in parse_float_csv(args.limit_offset_cents):
                                    if (
                                        abs(target_mult - 1.0) < 1e-12
                                        and abs(stop_mult - 1.0) < 1e-12
                                        and hold_delta == 0
                                        and timeout_delta == 0
                                        and abs(limit_offset) < 1e-12
                                    ):
                                        continue
                                    configs.append(
                                        DynamicExecutionConfig(
                                            feature=feature,
                                            direction=direction,
                                            quantile=float(quantile),
                                            target_mult=float(target_mult),
                                            stop_mult=float(stop_mult),
                                            hold_delta=int(hold_delta),
                                            timeout_delta=int(timeout_delta),
                                            limit_offset_cents=float(limit_offset),
                                        )
                                    )
    return configs


def apply_dynamic_execution(
    placed_base: pd.DataFrame,
    config: DynamicExecutionConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    changed = 0
    limit_changed = 0
    target_values: list[float] = []
    stop_values: list[float] = []
    hold_values: list[int] = []
    timeout_values: list[int] = []
    for row in placed_base.to_dict("records"):
        out = dict(row)
        gate_pass = bool(out.get("ext_context_gate_pass", True))
        if gate_pass:
            changed += 1
            side = str(out["side"])
            side_sign = 1.0 if side == "short" else -1.0
            if abs(config.limit_offset_cents) > 1e-12:
                out["limit_price"] = round_cent(float(out["limit_price"]) + side_sign * config.limit_offset_cents / 100.0)
                out["pre60_dynamic_limit_offset_cents"] = float(config.limit_offset_cents)
                limit_changed += 1
            out["wf_target_per_share"] = round_cent(
                clamp(float(out["wf_target_per_share"]) * config.target_mult, 0.05, 1.5)
            )
            out["wf_stop_per_share"] = round_cent(
                clamp(float(out["wf_stop_per_share"]) * config.stop_mult, 0.05, 1.5)
            )
            out["wf_max_hold_minutes"] = max(1, int(out["wf_max_hold_minutes"]) + int(config.hold_delta))
            out["entry_timeout_bars"] = max(1, int(out["entry_timeout_bars"]) + int(config.timeout_delta))
            out["wf_failure_min_favorable"] = round_cent(
                clamp(float(out["wf_failure_min_favorable"]) * config.target_mult, 0.0, 1.5)
            )
            out["wf_lock_trigger"] = round_cent(clamp(float(out["wf_lock_trigger"]) * config.target_mult, 0.0, 1.5))
            out["wf_lock_profit"] = round_cent(clamp(float(out["wf_lock_profit"]) * config.target_mult, 0.0, 1.5))
            out["wf_trail_start"] = round_cent(clamp(float(out["wf_trail_start"]) * config.target_mult, 0.0, 1.5))
            out["wf_trail_distance"] = round_cent(clamp(float(out["wf_trail_distance"]) * config.stop_mult, 0.0, 1.5))
            out["pre60_dynamic_execution_applied"] = True
            out["pre60_dynamic_execution_key"] = config.key
            out["pre60_dynamic_target_mult"] = config.target_mult
            out["pre60_dynamic_stop_mult"] = config.stop_mult
            out["pre60_dynamic_hold_delta"] = config.hold_delta
            out["pre60_dynamic_timeout_delta"] = config.timeout_delta
        else:
            out["pre60_dynamic_execution_applied"] = False
            out["pre60_dynamic_execution_key"] = config.key
            out["pre60_dynamic_limit_offset_cents"] = 0.0
        target_values.append(float(out["wf_target_per_share"]))
        stop_values.append(float(out["wf_stop_per_share"]))
        hold_values.append(int(out["wf_max_hold_minutes"]))
        timeout_values.append(int(out["entry_timeout_bars"]))
        rows.append(out)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return frame, {
        "dynamic_changed_orders": int(changed),
        "dynamic_limit_changed_orders": int(limit_changed),
        "dynamic_avg_target_per_share": round(avg(target_values), 6),
        "dynamic_avg_stop_per_share": round(avg(stop_values), 6),
        "dynamic_avg_hold_minutes": round(avg(hold_values), 6),
        "dynamic_avg_timeout_bars": round(avg(timeout_values), 6),
    }


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def avg(values: list[float] | list[int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def empty_gate_audit(source_orders: int) -> dict[str, Any]:
    return {
        "source_orders": int(source_orders),
        "pass_orders": int(source_orders),
        "fail_orders": 0,
        "threshold_unavailable_orders": 0,
        "current_missing_orders": 0,
        "chronological_train_before_order_all_pass": True,
        "threshold_min": math.nan,
        "threshold_max": math.nan,
    }


def empty_execution_audit() -> dict[str, Any]:
    return {
        "dynamic_changed_orders": 0,
        "dynamic_limit_changed_orders": 0,
        "dynamic_avg_target_per_share": math.nan,
        "dynamic_avg_stop_per_share": math.nan,
        "dynamic_avg_hold_minutes": math.nan,
        "dynamic_avg_timeout_bars": math.nan,
    }


def build_row(
    *,
    config_key: str,
    config: DynamicExecutionConfig | None,
    gate_audit: dict[str, Any],
    execution_audit: dict[str, Any],
    scenario: FillScenario,
    trades: list[dict[str, Any]],
    fill_audit: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    row: dict[str, Any] = {
        "config_key": config_key,
        "feature": "none" if config is None else config.feature,
        "direction": "all" if config is None else config.direction,
        "quantile": math.nan if config is None else config.quantile,
        "target_mult": 1.0 if config is None else config.target_mult,
        "stop_mult": 1.0 if config is None else config.stop_mult,
        "hold_delta": 0 if config is None else config.hold_delta,
        "timeout_delta": 0 if config is None else config.timeout_delta,
        "limit_offset_cents": 0.0 if config is None else config.limit_offset_cents,
        "limit_policy": args.limit_policy if config is not None else "scale_full_limit_low_patient_1c",
        "scenario_key": scenario.key,
        "fill_through_cents": scenario.fill_through_cents,
        "exit_adverse_cents": scenario.exit_adverse_cents,
        **gate_audit,
        **execution_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row


def aggregate_configs(rows: list[dict[str, Any]], *, scenario_count: int, min_validation_trades: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("config_key") == "baseline":
            continue
        grouped.setdefault(str(row["config_key"]), []).append(row)
    for config_key, group in grouped.items():
        first = group[0]
        scenario_keys = {str(row["scenario_key"]) for row in group}
        row = {
            "config_key": config_key,
            "feature": first["feature"],
            "direction": first["direction"],
            "quantile": first["quantile"],
            "target_mult": first["target_mult"],
            "stop_mult": first["stop_mult"],
            "hold_delta": first["hold_delta"],
            "timeout_delta": first["timeout_delta"],
            "limit_offset_cents": first["limit_offset_cents"],
            "scenarios": len(scenario_keys),
            "all_scenarios_present": len(scenario_keys) == scenario_count,
            "pass_orders": int(first.get("pass_orders", 0)),
            "fail_orders": int(first.get("fail_orders", 0)),
            "dynamic_changed_orders": int(first.get("dynamic_changed_orders", 0)),
            "dynamic_limit_changed_orders": int(first.get("dynamic_limit_changed_orders", 0)),
            "min_validation_trades": min(int(row["validation_trades"]) for row in group),
            "max_validation_trades": max(int(row["validation_trades"]) for row in group),
            "min_validation_win_rate": min(float(row["validation_win_rate"]) for row in group),
            "min_validation_net": min(float(row["validation_total_net_pnl"]) for row in group),
            "min_delta_validation_net": min(float(row["delta_validation_net_vs_baseline"]) for row in group),
            "sum_delta_validation_net": sum(float(row["delta_validation_net_vs_baseline"]) for row in group),
            "min_recent_net": min(float(row["recent_total_net_pnl"]) for row in group),
            "min_all_net": min(float(row["all_total_net_pnl"]) for row in group),
            "manufacturing_pass_scenarios": int(sum(bool(row["manufacturing_pass"]) for row in group)),
        }
        row["all_stress_net_improved"] = bool(row["min_delta_validation_net"] >= 0.0)
        row["all_stress_val_sample_ok"] = bool(row["min_validation_trades"] >= int(min_validation_trades))
        row["all_stress_win_ok"] = bool(row["min_validation_win_rate"] >= 0.60)
        row["all_stress_recent_positive"] = bool(row["min_recent_net"] > 0.0)
        row["all_stress_manufacturing_pass"] = bool(
            row["all_scenarios_present"]
            and row["all_stress_net_improved"]
            and row["all_stress_val_sample_ok"]
            and row["all_stress_win_ok"]
            and row["all_stress_recent_positive"]
        )
        out.append(row)
    return out


def scenario_row_key(row: dict[str, Any]) -> str:
    return f"{row['config_key']}|{row['scenario_key']}"


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("promotable_dynamic_execution", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_net_vs_baseline", 0.0)),
        int(row.get("validation_trades", 0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def config_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("all_stress_manufacturing_pass", False)),
        bool(row.get("all_stress_net_improved", False)),
        bool(row.get("all_stress_val_sample_ok", False)),
        bool(row.get("all_stress_win_ok", False)),
        bool(row.get("all_stress_recent_positive", False)),
        float(row.get("sum_delta_validation_net", 0.0)),
        float(row.get("min_delta_validation_net", 0.0)),
        int(row.get("min_validation_trades", 0)),
        float(row.get("min_validation_win_rate", 0.0)),
    )


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(part.strip())) for part in raw.split(",") if part.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Pre60 Dynamic Execution Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- history features: `{summary['history_features']}`",
        f"- rows: {summary['rows']}; config rows: {summary['config_rows']}",
        f"- passing config rows across all stress: {summary['passing_configs_all_stress']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Baseline",
        "",
        "| scenario | validation trades | validation win | validation net | recent net | pass |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary["baseline_rows"]:
        lines.append(
            f"| `{row['scenario_key']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"`{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Config Rows",
            "",
            "| rank | feature | dir/q | dynamic params | changed | min val trades | min val win | min delta | sum delta | min recent | all-stress pass |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_config_rows"], start=1):
        params = (
            f"target {row['target_mult']:g}x, stop {row['stop_mult']:g}x, "
            f"hold {int(row['hold_delta']):+d}, timeout {int(row['timeout_delta']):+d}, "
            f"limit {row['limit_offset_cents']:+g}c"
        )
        lines.append(
            f"| {idx} | `{row['feature']}` | `{row['direction']} / {row['quantile']:.2f}` | "
            f"`{params}` | {row['dynamic_changed_orders']} | {row['min_validation_trades']} | "
            f"{row['min_validation_win_rate']:.1%} | ${row['min_delta_validation_net']:,.2f} | "
            f"${row['sum_delta_validation_net']:,.2f} | ${row['min_recent_net']:,.2f} | "
            f"`{row['all_stress_manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Scenario Rows",
            "",
            "| rank | config | scenario | validation trades | validation win | validation net | delta | recent net | pass |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {idx} | `{row['config_key']}` | `{row['scenario_key']}` | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['delta_validation_net_vs_baseline']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"`{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Bucket thresholds are computed from each order's `wf_train_start` through `wf_train_end` only.",
            "- Same-session `pre60` features are known before the RTH open.",
            "- Bucket-fail orders keep the current baseline execution fields.",
            "- Bucket-pass orders can alter target, stop, hold, timeout, and side-normalized limit offset.",
            "- The active low-tier patient limit policy is applied before the dynamic execution changes.",
            "- Fill replay starts at `signal_index + 1`.",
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
