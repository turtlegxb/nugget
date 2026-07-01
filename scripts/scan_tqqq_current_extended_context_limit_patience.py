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
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_current_extended_context_limit_patience_scan_polygon_refresh_20260628_v1"
)

DEFAULT_FEATURES = (
    "qqq_path_prior_after_max_runup_pct,"
    "qqq_path_pre60_realized_vol,"
    "tqqq_path_pre60_realized_vol,"
    "qqq_path_pre60_range_pct,"
    "tqqq_path_pre60_range_pct,"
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
            "Scan causal extended-time rules that change limit patience, not the post-open trigger. "
            "Offsets are side-normalized: positive is more patient, negative is more aggressive."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--quantiles", default="0.20,0.35,0.50")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument(
        "--pass-offset-cents",
        default="-1,0,1",
        help="Additional side-normalized cents added when the context gate passes.",
    )
    parser.add_argument(
        "--fail-offset-cents",
        default="0,1,2,3",
        help="Additional side-normalized cents added when the context gate fails.",
    )
    parser.add_argument(
        "--fail-scales",
        default="none",
        help="Optional fail-state scale caps such as none,scale_0p005,scale_0p02.",
    )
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
    args.limit_policy = "context_limit_on_scale_full_limit_low_patient_1c"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders, sessions)
    history = load_history(args.history_features)
    features = requested_features(args.features, orders, history)
    quantiles = parse_float_csv(args.quantiles)
    directions = parse_str_csv(args.directions)
    pass_offsets = parse_float_csv(args.pass_offset_cents)
    fail_offsets = parse_float_csv(args.fail_offset_cents)
    fail_scales = parse_str_csv(args.fail_scales)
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
    for scenario in scenarios:
        trades, fill_audit = replay_orders(baseline_orders, sessions, args, scenario)
        row = build_summary_row(
            name="baseline_current_low005",
            feature="none",
            direction="all",
            quantile=math.nan,
            fail_action="none",
            gate_audit=empty_gate_audit(len(orders)),
            policy="scale_full_limit_low_patient_1c",
            scenario=scenario,
            trades=trades,
            fill_audit=fill_audit,
            split_date=split_date,
            recent_start=recent_start,
            args=args,
        )
        row.update(
            {
                "config_key": "baseline",
                "pass_offset_cents": 0.0,
                "fail_offset_cents": 0.0,
                "fail_scale": "none",
                "avg_total_patient_cents": 0.0,
                "changed_limit_orders": 0,
                "delta_validation_net_vs_baseline": 0.0,
                "delta_validation_win_vs_baseline": 0.0,
                "delta_validation_trades_vs_baseline": 0,
                "promotable_context_limit": bool(row["manufacturing_pass"]),
            }
        )
        rows.append(row)
        key = scenario_row_key(row)
        trades_by_key[key] = trades
        orders_by_key[key] = baseline_orders
        baseline_by_scenario[scenario.key] = row

    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    for feature in features:
        for direction in directions:
            if direction not in {"high", "low"}:
                raise ValueError(f"Unsupported direction: {direction}")
            for quantile in quantiles:
                gated, gate_audit = apply_context_gate(
                    orders,
                    history,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    fail_action="mark_only",
                    min_train_feature_sessions=int(args.min_train_feature_sessions),
                    threshold_cache=threshold_cache,
                )
                for fail_scale in fail_scales:
                    for pass_offset in pass_offsets:
                        for fail_offset in fail_offsets:
                            placed, placement_audit = apply_context_limit_patience(
                                gated,
                                pass_offset_cents=pass_offset,
                                fail_offset_cents=fail_offset,
                                fail_scale=fail_scale,
                            )
                            config_key = make_config_key(
                                feature,
                                direction,
                                quantile,
                                pass_offset,
                                fail_offset,
                                fail_scale,
                            )
                            for scenario in scenarios:
                                trades, fill_audit = replay_orders(placed, sessions, args, scenario)
                                row = build_summary_row(
                                    name=config_key,
                                    feature=feature,
                                    direction=direction,
                                    quantile=quantile,
                                    fail_action=f"fail_scale={fail_scale}",
                                    gate_audit=gate_audit,
                                    policy=args.limit_policy,
                                    scenario=scenario,
                                    trades=trades,
                                    fill_audit=fill_audit,
                                    split_date=split_date,
                                    recent_start=recent_start,
                                    args=args,
                                )
                                baseline = baseline_by_scenario[scenario.key]
                                row.update(placement_audit)
                                row["config_key"] = config_key
                                row["pass_offset_cents"] = pass_offset
                                row["fail_offset_cents"] = fail_offset
                                row["fail_scale"] = fail_scale
                                row["delta_validation_net_vs_baseline"] = round(
                                    float(row["validation_total_net_pnl"])
                                    - float(baseline["validation_total_net_pnl"]),
                                    6,
                                )
                                row["delta_validation_win_vs_baseline"] = round(
                                    float(row["validation_win_rate"]) - float(baseline["validation_win_rate"]),
                                    6,
                                )
                                row["delta_validation_trades_vs_baseline"] = int(row["validation_trades"]) - int(
                                    baseline["validation_trades"]
                                )
                                row["promotable_context_limit"] = bool(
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

    summary_csv = args.out_dir / "context_limit_patience_summary.csv"
    config_csv = args.out_dir / "context_limit_patience_config_summary.csv"
    summary_json = args.out_dir / "context_limit_patience_summary.json"
    report_path = args.out_dir / "context_limit_patience_report.md"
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
        "quantiles": quantiles,
        "directions": directions,
        "pass_offsets": pass_offsets,
        "fail_offsets": fail_offsets,
        "fail_scales": fail_scales,
        "scenarios": [scenario.key for scenario in scenarios],
        "rows": len(rows),
        "config_rows": len(config_rows),
        "passing_rows": int(sum(1 for row in rows if bool(row.get("manufacturing_pass", False)))),
        "passing_configs_all_stress": int(sum(1 for row in config_rows if bool(row.get("all_stress_manufacturing_pass", False)))),
        "audit": {
            "uses_current_low005_orders": True,
            "uses_polygon_refresh_extended_features": True,
            "thresholds_resolved_from_order_walkforward_train_window_only": True,
            "current_order_not_used_for_own_threshold": True,
            "base_policy_preserved": "scale_full_limit_low_patient_1c",
            "context_offset_applied_after_base_policy": True,
            "positive_offset_is_more_patient": True,
            "negative_offset_is_more_aggressive_but_still_limit_order": True,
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


def apply_context_limit_patience(
    gated: pd.DataFrame,
    *,
    pass_offset_cents: float,
    fail_offset_cents: float,
    fail_scale: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    total_patient: list[float] = []
    context_patient: list[float] = []
    changed = 0
    pass_orders = 0
    fail_orders = 0
    fail_scale_orders = 0
    for row in gated.to_dict("records"):
        out = dict(row)
        original = finite_float(out.get("original_limit_price"))
        if original is None:
            original = float(out["limit_price"])
        scale = finite_float(out.get("wf_position_scale", out.get("position_scale", 1.0)))
        if scale is None:
            scale = 1.0
        gate_pass = bool(out.get("ext_context_gate_pass", True))
        if gate_pass:
            pass_orders += 1
        else:
            fail_orders += 1
            if fail_scale != "none":
                scale_cap = parse_scale_cap(fail_scale)
                if scale > scale_cap:
                    fail_scale_orders += 1
                scale = min(scale, scale_cap)
                out["wf_position_scale"] = scale
                out["context_limit_fail_scale"] = scale_cap

        side = str(out["side"])
        side_sign = 1.0 if side == "short" else -1.0
        base_offset = 0.0 if scale >= 0.5 else 1.0
        context_offset = float(pass_offset_cents if gate_pass else fail_offset_cents)
        total_offset = base_offset + context_offset
        limit_price = original + side_sign * total_offset / 100.0
        if abs(total_offset - base_offset) > 1e-12:
            changed += 1
        total_patient.append(total_offset)
        context_patient.append(context_offset)
        out["original_limit_price"] = round(original, 6)
        out["limit_price"] = round_cent(limit_price)
        out["limit_placement_policy"] = "context_limit_on_scale_full_limit_low_patient_1c"
        out["limit_base_patient_delta_cents"] = round(base_offset, 6)
        out["limit_context_patient_delta_cents"] = round(context_offset, 6)
        out["limit_patient_delta_cents"] = round(total_offset, 6)
        out["context_limit_gate_pass"] = gate_pass
        out["context_limit_pass_offset_cents"] = float(pass_offset_cents)
        out["context_limit_fail_offset_cents"] = float(fail_offset_cents)
        out["context_limit_fail_scale"] = fail_scale
        rows.append(out)
    placed = pd.DataFrame(rows)
    if not placed.empty:
        placed = placed.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return placed, {
        "context_pass_orders": pass_orders,
        "context_fail_orders": fail_orders,
        "context_fail_scale_orders": fail_scale_orders,
        "avg_total_patient_cents": round(sum(total_patient) / len(total_patient), 6) if total_patient else 0.0,
        "avg_context_patient_cents": round(sum(context_patient) / len(context_patient), 6) if context_patient else 0.0,
        "changed_limit_orders": changed,
    }


def parse_scale_cap(raw: str) -> float:
    if not raw.startswith("scale_"):
        raise ValueError(f"Unsupported fail scale: {raw}")
    return float(raw.removeprefix("scale_").replace("p", "."))


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def make_config_key(
    feature: str,
    direction: str,
    quantile: float,
    pass_offset: float,
    fail_offset: float,
    fail_scale: str,
) -> str:
    return (
        f"{feature}_{direction}_q{quantile:.2f}"
        f"__pass{pass_offset:+g}c_fail{fail_offset:+g}c"
        f"__{fail_scale}"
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
        first = group[0]
        scenario_keys = {str(row["scenario_key"]) for row in group}
        row = {
            "config_key": config_key,
            "feature": first["feature"],
            "direction": first["direction"],
            "quantile": first["quantile"],
            "pass_offset_cents": first["pass_offset_cents"],
            "fail_offset_cents": first["fail_offset_cents"],
            "fail_scale": first["fail_scale"],
            "scenarios": len(scenario_keys),
            "all_scenarios_present": len(scenario_keys) == scenario_count,
            "pass_orders": int(first.get("pass_orders", 0)),
            "fail_orders": int(first.get("fail_orders", 0)),
            "changed_limit_orders": int(first.get("changed_limit_orders", 0)),
            "context_fail_scale_orders": int(first.get("context_fail_scale_orders", 0)),
            "avg_total_patient_cents": float(first.get("avg_total_patient_cents", 0.0)),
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


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("promotable_context_limit", False)),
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


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Context Limit-Patience Scan",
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
            "| rank | feature | dir/q | offsets | scale | changed | min val trades | min val win | min delta | sum delta | min recent | all-stress pass |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_config_rows"], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | `{row['direction']} / {row['quantile']:.2f}` | "
            f"`pass {row['pass_offset_cents']:+g}c / fail {row['fail_offset_cents']:+g}c` | "
            f"`{row['fail_scale']}` | {row['changed_limit_orders']} | "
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
            "- The selected post-open orders are not retrained or reselected.",
            "- Context thresholds use each order's walk-forward train window only.",
            "- `prior_after` and `pre60` features are known before the RTH trigger can fire.",
            "- The active `scale_full_limit_low_patient_1c` base policy is preserved before context offsets.",
            "- Positive offsets are more patient; negative offsets are more aggressive but still limit orders.",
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
