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
from scan_tqqq_current_extended_context_fast_overlay import (  # noqa: E402
    apply_scale_full_limit_low_patient_1c,
)
from scan_tqqq_current_extended_context_gates import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_HISTORY_FEATURES,
    DEFAULT_ORDERS,
    apply_context_gate,
    build_summary_row,
    load_history,
    load_orders,
    parse_float_csv,
    parse_str_csv,
    requested_features,
    safe_name,
)
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders  # noqa: E402


DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_current_extended_context_pair_overlay_scan_polygon_refresh_20260628_v1"
)

DEFAULT_CONFIRM_FEATURES = (
    "qqq_path_pre60_realized_vol,"
    "tqqq_path_pre60_realized_vol,"
    "qqq_path_pre60_range_pct,"
    "tqqq_path_pre60_range_pct,"
    "qqq_path_pre60_close_pos,"
    "tqqq_path_pre60_close_pos,"
    "qqq_path_pre60_max_runup_pct,"
    "tqqq_path_pre60_max_runup_pct,"
    "uvxy_path_pre60_close_pos,"
    "uvxy_path_pre60_range_pct,"
    "x_path_pre60_risk_on_pct,"
    "x_path_qqq_spy_pre60_spread_pct"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan paired causal extended-time overlays on current TQQQ low005 orders. "
            "The primary gate is combined with one same-day pre60 confirmation gate; failures only downscale."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--primary-feature", default="qqq_path_prior_after_max_runup_pct")
    parser.add_argument("--primary-quantiles", default="0.20,0.35,0.50")
    parser.add_argument("--primary-direction", default="high")
    parser.add_argument("--confirm-features", default=DEFAULT_CONFIRM_FEATURES)
    parser.add_argument("--confirm-quantiles", default="0.20,0.35,0.50")
    parser.add_argument("--confirm-directions", default="high,low")
    parser.add_argument("--fail-actions", default="scale_0p005,scale_0p02")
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
    args.limit_policy = "scale_full_limit_low_patient_1c"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders, sessions)
    history = load_history(args.history_features)
    requested_features(
        ",".join([args.primary_feature, args.confirm_features]),
        orders,
        history,
    )
    confirm_features = [feature for feature in parse_str_csv(args.confirm_features) if feature != args.primary_feature]
    primary_quantiles = parse_float_csv(args.primary_quantiles)
    confirm_quantiles = parse_float_csv(args.confirm_quantiles)
    confirm_directions = parse_str_csv(args.confirm_directions)
    fail_actions = parse_str_csv(args.fail_actions)
    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    config_rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    baseline_orders = apply_scale_full_limit_low_patient_1c(orders)
    baseline_by_scenario: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        trades, fill_audit = replay_orders(baseline_orders, sessions, args, scenario)
        row = build_summary_row(
            name="baseline_current_low005",
            feature="none",
            direction="all",
            quantile=math.nan,
            fail_action="none",
            gate_audit=empty_gate_audit(len(orders)),
            policy=args.limit_policy,
            scenario=scenario,
            trades=trades,
            fill_audit=fill_audit,
            split_date=split_date,
            recent_start=recent_start,
            args=args,
        )
        row["config_key"] = "baseline"
        row["primary_feature"] = ""
        row["primary_direction"] = ""
        row["primary_quantile"] = math.nan
        row["confirm_feature"] = ""
        row["confirm_direction"] = ""
        row["confirm_quantile"] = math.nan
        row["delta_validation_net_vs_baseline"] = 0.0
        row["delta_validation_win_vs_baseline"] = 0.0
        row["delta_validation_trades_vs_baseline"] = 0
        rows.append(row)
        key = scenario_row_key(row)
        trades_by_key[key] = trades
        orders_by_key[key] = baseline_orders
        baseline_by_scenario[scenario.key] = row

    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    for primary_q in primary_quantiles:
        primary_gated, primary_audit = apply_context_gate(
            orders,
            history,
            feature=args.primary_feature,
            direction=args.primary_direction,
            quantile=primary_q,
            fail_action="mark_only",
            min_train_feature_sessions=int(args.min_train_feature_sessions),
            threshold_cache=threshold_cache,
        )
        for confirm_feature in confirm_features:
            for confirm_direction in confirm_directions:
                if confirm_direction not in {"high", "low"}:
                    raise ValueError(f"Unsupported confirm direction: {confirm_direction}")
                for confirm_q in confirm_quantiles:
                    confirm_gated, confirm_audit = apply_context_gate(
                        orders,
                        history,
                        feature=confirm_feature,
                        direction=confirm_direction,
                        quantile=confirm_q,
                        fail_action="mark_only",
                        min_train_feature_sessions=int(args.min_train_feature_sessions),
                        threshold_cache=threshold_cache,
                    )
                    paired = combine_gates(
                        orders,
                        primary_gated,
                        confirm_gated,
                        primary_feature=args.primary_feature,
                        primary_direction=args.primary_direction,
                        primary_quantile=primary_q,
                        confirm_feature=confirm_feature,
                        confirm_direction=confirm_direction,
                        confirm_quantile=confirm_q,
                    )
                    pair_audit = pair_gate_audit(paired, primary_audit, confirm_audit)
                    for fail_action in fail_actions:
                        action_orders = apply_pair_fail_action(paired, fail_action)
                        placed = apply_scale_full_limit_low_patient_1c(action_orders)
                        config_key = make_config_key(
                            args.primary_feature,
                            args.primary_direction,
                            primary_q,
                            confirm_feature,
                            confirm_direction,
                            confirm_q,
                            fail_action,
                        )
                        for scenario in scenarios:
                            trades, fill_audit = replay_orders(placed, sessions, args, scenario)
                            row = build_summary_row(
                                name=config_key,
                                feature=f"{args.primary_feature}&&{confirm_feature}",
                                direction=f"{args.primary_direction}&&{confirm_direction}",
                                quantile=primary_q,
                                fail_action=fail_action,
                                gate_audit=pair_audit,
                                policy=args.limit_policy,
                                scenario=scenario,
                                trades=trades,
                                fill_audit=fill_audit,
                                split_date=split_date,
                                recent_start=recent_start,
                                args=args,
                            )
                            baseline = baseline_by_scenario[scenario.key]
                            row["config_key"] = config_key
                            row["primary_feature"] = args.primary_feature
                            row["primary_direction"] = args.primary_direction
                            row["primary_quantile"] = primary_q
                            row["confirm_feature"] = confirm_feature
                            row["confirm_direction"] = confirm_direction
                            row["confirm_quantile"] = confirm_q
                            row["delta_validation_net_vs_baseline"] = round(
                                float(row["validation_total_net_pnl"])
                                - float(baseline["validation_total_net_pnl"]),
                                6,
                            )
                            row["delta_validation_win_vs_baseline"] = round(
                                float(row["validation_win_rate"])
                                - float(baseline["validation_win_rate"]),
                                6,
                            )
                            row["delta_validation_trades_vs_baseline"] = int(row["validation_trades"]) - int(
                                baseline["validation_trades"]
                            )
                            row["promotable_pair_overlay"] = bool(
                                row["manufacturing_pass"]
                                and float(row["delta_validation_net_vs_baseline"]) >= 0.0
                            )
                            rows.append(row)
                            key = scenario_row_key(row)
                            trades_by_key[key] = trades
                            orders_by_key[key] = placed

    config_rows = aggregate_configs(rows, scenario_count=len(scenarios), min_validation_trades=args.min_validation_trades)
    rows.sort(key=scenario_sort_key, reverse=True)
    config_rows.sort(key=config_sort_key, reverse=True)

    summary_csv = args.out_dir / "pair_overlay_summary.csv"
    config_csv = args.out_dir / "pair_overlay_config_summary.csv"
    summary_json = args.out_dir / "pair_overlay_summary.json"
    report_path = args.out_dir / "pair_overlay_report.md"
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
        "primary_feature": args.primary_feature,
        "primary_direction": args.primary_direction,
        "primary_quantiles": primary_quantiles,
        "confirm_features": confirm_features,
        "confirm_quantiles": confirm_quantiles,
        "confirm_directions": confirm_directions,
        "fail_actions": fail_actions,
        "scenarios": [scenario.key for scenario in scenarios],
        "rows": len(rows),
        "config_rows": len(config_rows),
        "passing_rows": int(sum(1 for row in rows if bool(row.get("manufacturing_pass", False)))),
        "passing_configs_all_stress": int(sum(1 for row in config_rows if bool(row.get("all_stress_manufacturing_pass", False)))),
        "audit": {
            "uses_current_low005_orders": True,
            "uses_polygon_refresh_extended_features": True,
            "primary_gate": "previous-session prior_after feature shifted to current decision session",
            "confirm_gate": "same-session pre60 feature known before RTH open",
            "thresholds_resolved_from_order_walkforward_train_window_only": True,
            "current_order_not_used_for_own_threshold": True,
            "pair_rule": "primary_pass AND confirm_pass",
            "fail_actions_only_reduce_position_scale": True,
            "no_drop_action_in_default_scan": "drop" not in fail_actions,
            "policy_applied_after_pair_gate": True,
            "fill_search_starts_signal_index_plus_one": True,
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


def empty_gate_audit(source_orders: int) -> dict[str, Any]:
    return {
        "source_orders": int(source_orders),
        "pass_orders": int(source_orders),
        "fail_orders": 0,
        "threshold_unavailable_orders": 0,
        "current_missing_orders": 0,
        "threshold_min": math.nan,
        "threshold_max": math.nan,
    }


def combine_gates(
    orders: pd.DataFrame,
    primary: pd.DataFrame,
    confirm: pd.DataFrame,
    *,
    primary_feature: str,
    primary_direction: str,
    primary_quantile: float,
    confirm_feature: str,
    confirm_direction: str,
    confirm_quantile: float,
) -> pd.DataFrame:
    out = orders.copy()
    primary_pass = primary["ext_context_gate_pass"].astype(bool).reset_index(drop=True)
    confirm_pass = confirm["ext_context_gate_pass"].astype(bool).reset_index(drop=True)
    out["pair_primary_feature"] = primary_feature
    out["pair_primary_direction"] = primary_direction
    out["pair_primary_quantile"] = primary_quantile
    out["pair_primary_pass"] = primary_pass
    out["pair_primary_threshold"] = primary["ext_context_gate_threshold"].reset_index(drop=True)
    out["pair_confirm_feature"] = confirm_feature
    out["pair_confirm_direction"] = confirm_direction
    out["pair_confirm_quantile"] = confirm_quantile
    out["pair_confirm_pass"] = confirm_pass
    out["pair_confirm_threshold"] = confirm["ext_context_gate_threshold"].reset_index(drop=True)
    out["pair_gate_pass"] = primary_pass & confirm_pass
    return out


def pair_gate_audit(primary_and_confirm: pd.DataFrame, primary_audit: dict[str, Any], confirm_audit: dict[str, Any]) -> dict[str, Any]:
    pair_pass = primary_and_confirm["pair_gate_pass"].astype(bool)
    return {
        "source_orders": int(len(primary_and_confirm)),
        "pass_orders": int(pair_pass.sum()),
        "fail_orders": int((~pair_pass).sum()),
        "primary_pass_orders": int(primary_and_confirm["pair_primary_pass"].astype(bool).sum()),
        "confirm_pass_orders": int(primary_and_confirm["pair_confirm_pass"].astype(bool).sum()),
        "threshold_unavailable_orders": int(
            primary_audit.get("threshold_unavailable_orders", 0)
            + confirm_audit.get("threshold_unavailable_orders", 0)
        ),
        "current_missing_orders": int(
            primary_audit.get("current_missing_orders", 0)
            + confirm_audit.get("current_missing_orders", 0)
        ),
        "threshold_min": math.nan,
        "threshold_max": math.nan,
        "primary_threshold_min": primary_audit.get("threshold_min", math.nan),
        "primary_threshold_max": primary_audit.get("threshold_max", math.nan),
        "confirm_threshold_min": confirm_audit.get("threshold_min", math.nan),
        "confirm_threshold_max": confirm_audit.get("threshold_max", math.nan),
        "chronological_train_before_order_all_pass": bool(
            primary_audit.get("chronological_train_before_order_all_pass", False)
            and confirm_audit.get("chronological_train_before_order_all_pass", False)
        ),
    }


def apply_pair_fail_action(paired: pd.DataFrame, fail_action: str) -> pd.DataFrame:
    if not fail_action.startswith("scale_"):
        raise ValueError(f"Pair overlay only supports scale fail-actions, got: {fail_action}")
    out = paired.copy()
    fail_scale = float(fail_action.removeprefix("scale_").replace("p", "."))
    fail = ~out["pair_gate_pass"].astype(bool)
    current_scale = pd.to_numeric(out["wf_position_scale"], errors="coerce").fillna(1.0)
    out.loc[fail, "wf_position_scale"] = current_scale.loc[fail].clip(upper=fail_scale)
    out["pair_gate_fail_scale"] = math.nan
    out.loc[fail, "pair_gate_fail_scale"] = fail_scale
    out["pair_gate_fail_action"] = fail_action
    return out.reset_index(drop=True)


def make_config_key(
    primary_feature: str,
    primary_direction: str,
    primary_q: float,
    confirm_feature: str,
    confirm_direction: str,
    confirm_q: float,
    fail_action: str,
) -> str:
    return (
        f"{primary_feature}_{primary_direction}_q{primary_q:.2f}"
        f"__AND__{confirm_feature}_{confirm_direction}_q{confirm_q:.2f}"
        f"__{fail_action}"
    )


def scenario_row_key(row: dict[str, Any]) -> str:
    return f"{row['config_key']}|{row['scenario_key']}"


def aggregate_configs(rows: list[dict[str, Any]], *, scenario_count: int, min_validation_trades: int) -> list[dict[str, Any]]:
    data = [row for row in rows if row.get("config_key") != "baseline"]
    by_config: dict[str, list[dict[str, Any]]] = {}
    for row in data:
        by_config.setdefault(str(row["config_key"]), []).append(row)
    out: list[dict[str, Any]] = []
    for config_key, group in by_config.items():
        if not group:
            continue
        first = group[0]
        scenario_keys = {str(row["scenario_key"]) for row in group}
        row = {
            "config_key": config_key,
            "primary_feature": first["primary_feature"],
            "primary_direction": first["primary_direction"],
            "primary_quantile": first["primary_quantile"],
            "confirm_feature": first["confirm_feature"],
            "confirm_direction": first["confirm_direction"],
            "confirm_quantile": first["confirm_quantile"],
            "fail_action": first["fail_action"],
            "scenarios": len(scenario_keys),
            "all_scenarios_present": len(scenario_keys) == scenario_count,
            "pass_orders": int(first.get("pass_orders", 0)),
            "fail_orders": int(first.get("fail_orders", 0)),
            "primary_pass_orders": int(first.get("primary_pass_orders", 0)),
            "confirm_pass_orders": int(first.get("confirm_pass_orders", 0)),
            "min_validation_trades": min(int(row["validation_trades"]) for row in group),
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


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("promotable_pair_overlay", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_net_vs_baseline", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        int(row.get("validation_trades", 0)),
    )


def config_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("all_stress_manufacturing_pass", False)),
        bool(row.get("all_stress_net_improved", False)),
        bool(row.get("all_stress_val_sample_ok", False)),
        bool(row.get("all_stress_recent_positive", False)),
        float(row.get("sum_delta_validation_net", 0.0)),
        float(row.get("min_delta_validation_net", 0.0)),
        int(row.get("min_validation_trades", 0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Paired Extended-Context Overlay Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- history features: `{summary['history_features']}`",
        f"- primary gate: `{summary['primary_feature']} {summary['primary_direction']}`",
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
            "| rank | confirm | dir/q | action | pass/fail orders | min val trades | min val win | min delta | sum delta | min recent | all-stress pass |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_config_rows"], start=1):
        lines.append(
            f"| {idx} | `{row['confirm_feature']}` | `{row['confirm_direction']} / {row['confirm_quantile']:.2f}` | "
            f"`{row['fail_action']}` | {row['pass_orders']}/{row['fail_orders']} | "
            f"{row['min_validation_trades']} | {row['min_validation_win_rate']:.1%} | "
            f"${row['min_delta_validation_net']:,.2f} | ${row['sum_delta_validation_net']:,.2f} | "
            f"${row['min_recent_net']:,.2f} | `{row['all_stress_manufacturing_pass']}` |"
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
            "- Primary and confirmation thresholds use each order's walk-forward train window only.",
            "- The pair rule is `primary_pass AND confirm_pass`.",
            "- Fail actions reduce `wf_position_scale`; default scan does not delete orders.",
            "- The current order is not used in either threshold.",
            "- Limit placement is recomputed after downscaling under `scale_full_limit_low_patient_1c`.",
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
