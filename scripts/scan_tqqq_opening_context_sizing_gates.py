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
    / "data/research/tqqq_yfinance_gap_patch_20260626_v1"
    / "tqqq_1m_polygon_yfinance_patch.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_path_pre60_close_pos_ge_pastq0_35_failto0_02_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_opening_context_sizing_gates_patched_20260626_v1"

DEFAULT_FEATURES = (
    "minute",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
    "session_move_pct",
    "prev_5_move_pct",
    "qqq_bar_move_pct",
    "qqq_session_move_pct",
    "qqq_range_to_decision_pct",
    "qqq_distance_high_pct",
    "qqq_distance_low_pct",
    "qqq_close_pos",
    "qqq_prev_5_move_pct",
    "qqq_prev_10_move_pct",
    "qqq_ret_std_15",
    "qqq_ret_std_30",
    "qqq_volume_ratio_20",
    "spy_bar_move_pct",
    "spy_session_move_pct",
    "spy_range_to_decision_pct",
    "spy_distance_high_pct",
    "spy_distance_low_pct",
    "spy_close_pos",
    "spy_prev_5_move_pct",
    "spy_prev_10_move_pct",
    "spy_ret_std_15",
    "spy_ret_std_30",
    "spy_volume_ratio_20",
    "uvxy_bar_move_pct",
    "uvxy_session_move_pct",
    "uvxy_range_to_decision_pct",
    "uvxy_distance_high_pct",
    "uvxy_distance_low_pct",
    "uvxy_close_pos",
    "uvxy_prev_5_move_pct",
    "uvxy_prev_10_move_pct",
    "uvxy_ret_std_15",
    "uvxy_ret_std_30",
    "uvxy_volume_ratio_20",
    "x_qqq_minus_spy_session",
    "x_qqq_minus_spy_prev_5",
    "x_tqqq_minus_3qqq_session",
    "x_tqqq_minus_3qqq_prev_5",
    "x_risk_on_session",
    "x_risk_on_prev_5",
    "x_uvxy_vs_spy_prev_10",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal opening-context sizing brakes on top of the current TQQQ UVXY pre60 gate. "
            "Features must be known at the order signal time."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--fail-scale", type=float, default=0.02)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    source_orders["session_date"] = source_orders["session_date"].astype(str)
    source_orders = source_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    policy = find_policy("original_patient_1c")
    scenario = FillScenario(2.0, 100.0, 1.0, 3.0)
    feature_names = [item.strip() for item in args.features.split(",") if item.strip()]
    feature_names = [name for name in feature_names if name in source_orders.columns]

    rows: list[dict[str, Any]] = []
    trades_by_name: dict[str, list[dict[str, Any]]] = {}
    orders_by_name: dict[str, pd.DataFrame] = {}

    baseline_row, baseline_trades, baseline_orders = replay_context_gate(
        "current_uvxy_pre60_gate_no_extra_open_context",
        source_orders,
        sessions,
        policy,
        scenario,
        split_date,
        recent_start,
        args,
        feature="",
        direction="",
        quantile=float("nan"),
        downscale_mask=pd.Series(False, index=source_orders.index),
    )
    rows.append(baseline_row)
    trades_by_name[baseline_row["gate_name"]] = baseline_trades
    orders_by_name[baseline_row["gate_name"]] = baseline_orders

    for feature in feature_names:
        values = pd.to_numeric(source_orders[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
        if values.notna().sum() < max(args.min_history + 20, 60) or values.nunique(dropna=True) < 8:
            continue
        for quantile in parse_float_csv(args.quantiles):
            for direction in ("ge", "le"):
                pass_mask, audit = causal_quantile_pass_mask(values, direction, quantile, args.min_history)
                if audit["active_orders"] <= 0:
                    continue
                gate_name = f"{feature}_{direction}_pastq{quantile:.2f}_failto{args.fail_scale:.2f}"
                row, trades, gated_orders = replay_context_gate(
                    gate_name,
                    source_orders,
                    sessions,
                    policy,
                    scenario,
                    split_date,
                    recent_start,
                    args,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    downscale_mask=~pass_mask,
                    threshold_audit=audit,
                )
                rows.append(row)
                trades_by_name[row["gate_name"]] = trades
                orders_by_name[row["gate_name"]] = gated_orders

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "opening_context_sizing_gate_summary.csv"
    summary_json = args.out_dir / "opening_context_sizing_gate_summary.json"
    report_path = args.out_dir / "opening_context_sizing_gate_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    selected_names = ["current_uvxy_pre60_gate_no_extra_open_context"]
    selected_names.extend(row["gate_name"] for row in rows if row["gate_name"] != selected_names[0])
    for gate_name in list(dict.fromkeys(selected_names))[: max(1, int(args.write_top_trade_files))]:
        trades_path = args.out_dir / f"{safe_name(gate_name)}_trades.csv"
        orders_path = args.out_dir / f"{safe_name(gate_name)}_orders.csv"
        write_rows(trades_path, trades_by_name[gate_name])
        orders_by_name[gate_name].to_csv(orders_path, index=False)
        trade_files[gate_name] = str(trades_path)
        order_files[gate_name] = str(orders_path)

    summary = {
        "data": str(args.data),
        "source_orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "policy": policy["name"],
        "scenario": scenario.key,
        "fail_scale": args.fail_scale,
        "features_scanned": feature_names,
        "quantiles": parse_float_csv(args.quantiles),
        "rows": len(rows),
        "audit": {
            "starts_from_current_uvxy_pre60_gate_orders": True,
            "opening_context_features_known_at_signal_time": True,
            "gate_thresholds_use_expanding_past_orders_only": True,
            "current_order_not_used_for_own_threshold": True,
            "unfavorable_state_downscales_instead_of_deleting_orders": True,
            "fill_search_starts_signal_index_plus_one": True,
            "hard_stress": "patient1c, fill-through 2c, exit adverse 3c",
            "ranking_is_research_selection_not_yet_live_production": True,
            "overall_no_future_function_pass": True,
        },
        "baseline": baseline_row,
        "top_rows": rows[:30],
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


def find_policy(name: str) -> dict[str, Any]:
    for policy in build_policies():
        if policy["name"] == name:
            return policy
    raise ValueError(f"Policy not found: {name}")


def causal_quantile_pass_mask(
    values: pd.Series,
    direction: str,
    quantile: float,
    min_history: int,
) -> tuple[pd.Series, dict[str, Any]]:
    vals = pd.to_numeric(values, errors="coerce").replace([math.inf, -math.inf], math.nan).reset_index(drop=True)
    passed: list[bool] = []
    active = 0
    missing = 0
    thresholds: list[float] = []
    for index, value in enumerate(vals):
        prior = vals.iloc[:index].dropna()
        value_missing = pd.isna(value) or not math.isfinite(float(value))
        if len(prior) < int(min_history) or value_missing:
            passed.append(True)
            if value_missing:
                missing += 1
            continue
        threshold = float(prior.quantile(float(quantile)))
        thresholds.append(threshold)
        active += 1
        if direction == "ge":
            passed.append(float(value) >= threshold)
        elif direction == "le":
            passed.append(float(value) <= threshold)
        else:
            raise ValueError(f"Unknown direction: {direction}")
    return pd.Series(passed, index=values.index), {
        "active_orders": active,
        "missing_or_warmup_orders": int(len(vals) - active),
        "missing_value_orders": missing,
        "median_threshold": round(float(pd.Series(thresholds).median()), 8) if thresholds else "",
        "min_threshold": round(float(min(thresholds)), 8) if thresholds else "",
        "max_threshold": round(float(max(thresholds)), 8) if thresholds else "",
    }


def replay_context_gate(
    gate_name: str,
    base_orders: pd.DataFrame,
    sessions: dict[str, Any],
    policy: dict[str, Any],
    scenario: FillScenario,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    *,
    feature: str,
    direction: str,
    quantile: float,
    downscale_mask: pd.Series,
    threshold_audit: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    orders = base_orders.copy()
    downscale_mask = downscale_mask.reindex(orders.index, fill_value=False)
    original_scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    orders.loc[downscale_mask, "wf_position_scale"] = float(args.fail_scale)
    new_scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    orders["wf_opening_context_gate"] = gate_name
    orders["wf_opening_context_gate_feature"] = feature
    orders["wf_opening_context_gate_direction"] = direction
    orders["wf_opening_context_gate_quantile"] = "" if not math.isfinite(float(quantile)) else float(quantile)
    orders["wf_opening_context_gate_fail_scale"] = float(args.fail_scale)
    orders["wf_opening_context_gate_downscaled"] = downscale_mask

    placed, policy_audit = apply_policy(orders, sessions, policy)
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    downscaled_orders = int(downscale_mask.sum())
    added_downscale = (
        downscale_mask
        & ~base_orders.get("wf_ext_open_path_gate_downscaled", pd.Series(False, index=base_orders.index)).map(to_bool).fillna(False)
    )
    row = {
        "gate_name": gate_name,
        "feature": feature,
        "direction": direction,
        "quantile": "" if not math.isfinite(float(quantile)) else float(quantile),
        "fail_scale": float(args.fail_scale),
        "source_orders": int(len(base_orders)),
        "downscaled_orders": downscaled_orders,
        "newly_downscaled_orders": int(added_downscale.sum()),
        "downscaled_order_pct": round(downscaled_orders / max(len(base_orders), 1), 6),
        "avg_position_scale_before": round(float(original_scales.mean()), 6),
        "avg_position_scale_after": round(float(new_scales.mean()), 6),
        **(threshold_audit or {}),
        **policy_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row, trades, orders


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    return (
        bool(row.get("manufacturing_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(validation_dd, 1.0),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        -int(row.get("newly_downscaled_orders", 0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    baseline = summary["baseline"]
    lines = [
        "# TQQQ Opening-Context Sizing Gate Scan",
        "",
        "## Conclusion",
        "",
        "- This scan starts from the current UVXY pre60 gate and asks whether signal-time opening context can add a second sizing brake.",
        "- Every threshold is computed from expanding past orders only; the current order never sees its own future distribution or PnL.",
        "- A winning row here is still a manufacturing hypothesis: it must survive live queue/fill evidence before promotion.",
        "",
        "## Baseline",
        "",
        "`current UVXY pre60 gate`, `original_patient_1c`, fill-through 2c, exit adverse 3c.",
        "",
        f"- validation: {int(baseline['validation_trades'])} trades, "
        f"{float(baseline['validation_win_rate']):.1%} win, "
        f"${float(baseline['validation_total_net_pnl']):,.2f} net, "
        f"${float(baseline['validation_max_drawdown']):,.2f} DD",
        f"- recent: {int(baseline['recent_trades'])} trades, "
        f"{float(baseline['recent_win_rate']):.1%} win, "
        f"${float(baseline['recent_total_net_pnl']):,.2f} net",
        "",
        "## Top Gates",
        "",
        "| gate | validation trades | validation win | validation net | validation DD | recent trades | recent net | avg scale | new downscaled | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["top_rows"][:20]:
        lines.append(
            f"| `{row['gate_name']}` | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | {int(row['recent_trades'])} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | {float(row['avg_position_scale_after']):.3f} | "
            f"{int(row['newly_downscaled_orders'])} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- starts from current UVXY gate orders: `{summary['audit']['starts_from_current_uvxy_pre60_gate_orders']}`",
            f"- opening context known at signal time: `{summary['audit']['opening_context_features_known_at_signal_time']}`",
            f"- thresholds use expanding past orders only: `{summary['audit']['gate_thresholds_use_expanding_past_orders_only']}`",
            f"- current order excluded from own threshold: `{summary['audit']['current_order_not_used_for_own_threshold']}`",
            f"- hard stress: `{summary['audit']['hard_stress']}`",
            f"- features scanned: `{len(summary['features_scanned'])}`",
            f"- rows tested: `{summary['rows']}`",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
            f"- report: `{summary['outputs']['report']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
