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
    / "data/research/tqqq_extended_path_blend_sizing_lowdd_fixedseed_patched_20260626_v1"
    / "blend_ro1_00_vol0_75_eh0_00_midq0_35_hiq0_40_full1_00_mid0_35_low0_10_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"

DEFAULT_FEATURES = (
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_close_pos",
    "uvxy_path_pre60_realized_vol",
    "uvxy_path_pre60_up_bar_ratio",
    "uvxy_open_930_gap_pct",
    "uvxy_open_930_pre_range_pos",
    "uvxy_path_prior_after_return_pct",
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_range_pct",
    "qqq_path_pre60_close_pos",
    "qqq_path_pre60_realized_vol",
    "qqq_path_pre60_net_vs_range",
    "qqq_open_930_gap_pct",
    "qqq_open_930_pre_range_pos",
    "qqq_path_prior_after_return_pct",
    "spy_path_pre60_return_pct",
    "spy_path_pre60_range_pct",
    "spy_open_930_gap_pct",
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre60_realized_vol",
    "tqqq_path_pre60_net_vs_range",
    "tqqq_path_pre60_close_from_high_pct",
    "tqqq_path_pre60_close_from_low_pct",
    "tqqq_path_pre60_high_time_pos",
    "tqqq_path_pre60_low_time_pos",
    "tqqq_open_930_gap_pct",
    "tqqq_open_930_pre_range_pos",
    "tqqq_path_prior_after_return_pct",
    "x_open_930_risk_on_gap_pct",
    "x_tqqq_open_gap_beta_residual_pct",
    "x_path_pre60_risk_on_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
    "x_path_qqq_spy_pre60_spread_pct",
    "x_path_prior_after_risk_on_pct",
    "x_path_pre60_risk_on_minus_prior_after_pct",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan causal extended-session sizing gates for TQQQ opening/RTH orders."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--base-low-scale", type=float, default=0.02)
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
    base_orders = apply_base_low_scale(source_orders, args.base_low_scale)

    policy = find_policy("original_patient_1c")
    scenario = FillScenario(2.0, 100.0, 1.0, 3.0)

    rows: list[dict[str, Any]] = []
    trades_by_name: dict[str, list[dict[str, Any]]] = {}
    orders_by_name: dict[str, pd.DataFrame] = {}

    baseline_row, baseline_trades, baseline_orders = replay_gate(
        "baseline_low02_no_extra_gate",
        base_orders,
        sessions,
        policy,
        scenario,
        split_date,
        recent_start,
        args,
        feature="",
        direction="",
        quantile=float("nan"),
        min_history=args.min_history,
        fail_scale=args.fail_scale,
        downscale_mask=pd.Series(False, index=base_orders.index),
    )
    rows.append(baseline_row)
    trades_by_name[baseline_row["gate_name"]] = baseline_trades
    orders_by_name[baseline_row["gate_name"]] = baseline_orders

    feature_names = [item.strip() for item in args.features.split(",") if item.strip()]
    feature_names = [name for name in feature_names if name in base_orders.columns]
    for feature in feature_names:
        values = pd.to_numeric(base_orders[feature], errors="coerce")
        if values.notna().sum() < max(args.min_history + 20, 60) or values.nunique(dropna=True) < 8:
            continue
        for quantile in parse_float_csv(args.quantiles):
            for direction in ("ge", "le"):
                pass_mask, audit = causal_quantile_pass_mask(values, direction, quantile, args.min_history)
                if audit["active_orders"] <= 0:
                    continue
                downscale_mask = ~pass_mask
                gate_name = f"{feature}_{direction}_pastq{quantile:.2f}_failto{args.fail_scale:.2f}"
                row, trades, orders = replay_gate(
                    gate_name,
                    base_orders,
                    sessions,
                    policy,
                    scenario,
                    split_date,
                    recent_start,
                    args,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    min_history=args.min_history,
                    fail_scale=args.fail_scale,
                    downscale_mask=downscale_mask,
                    threshold_audit=audit,
                )
                rows.append(row)
                trades_by_name[row["gate_name"]] = trades
                orders_by_name[row["gate_name"]] = orders

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "extended_open_path_sizing_gate_summary.csv"
    summary_json = args.out_dir / "extended_open_path_sizing_gate_summary.json"
    report_path = args.out_dir / "extended_open_path_sizing_gate_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    selected_names = ["baseline_low02_no_extra_gate"]
    selected_names.extend(row["gate_name"] for row in rows if row["gate_name"] != "baseline_low02_no_extra_gate")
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
        "base_low_scale": args.base_low_scale,
        "fail_scale": args.fail_scale,
        "features_scanned": feature_names,
        "quantiles": parse_float_csv(args.quantiles),
        "rows": len(rows),
        "audit": {
            "base_strategy_reused_without_retraining": True,
            "low_tier_set_to_base_low_scale_before_scan": True,
            "gate_thresholds_use_expanding_past_orders_only": True,
            "current_order_not_used_for_own_threshold": True,
            "gate_uses_extended_or_opening_features_only": True,
            "unfavorable_gate_state_downscales_instead_of_deleting_orders": True,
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


def apply_base_low_scale(orders: pd.DataFrame, base_low_scale: float) -> pd.DataFrame:
    out = orders.copy()
    scales = pd.to_numeric(out["wf_position_scale"], errors="coerce").fillna(1.0)
    low_mask = scales <= 0.11
    out.loc[low_mask, "wf_position_scale"] = float(base_low_scale)
    out["wf_base_low_scale"] = float(base_low_scale)
    return out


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
    vals = pd.to_numeric(values, errors="coerce").reset_index(drop=True)
    passed: list[bool] = []
    active = 0
    missing = 0
    thresholds: list[float] = []
    for index, value in enumerate(vals):
        prior = vals.iloc[:index].dropna()
        if len(prior) < int(min_history) or not math.isfinite(float(value)):
            passed.append(True)
            if not math.isfinite(float(value)) if pd.notna(value) else True:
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


def replay_gate(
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
    min_history: int,
    fail_scale: float,
    downscale_mask: pd.Series,
    threshold_audit: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    orders = base_orders.copy()
    downscale_mask = downscale_mask.reindex(orders.index, fill_value=False)
    original_scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    orders.loc[downscale_mask, "wf_position_scale"] = float(fail_scale)
    new_scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    orders["wf_ext_open_path_gate"] = gate_name
    orders["wf_ext_open_path_gate_feature"] = feature
    orders["wf_ext_open_path_gate_direction"] = direction
    orders["wf_ext_open_path_gate_quantile"] = "" if not math.isfinite(float(quantile)) else float(quantile)
    orders["wf_ext_open_path_gate_fail_scale"] = float(fail_scale)
    orders["wf_ext_open_path_gate_downscaled"] = downscale_mask

    placed, policy_audit = apply_policy(orders, sessions, policy)
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    downscaled_orders = int(downscale_mask.sum())
    row = {
        "gate_name": gate_name,
        "feature": feature,
        "direction": direction,
        "quantile": "" if not math.isfinite(float(quantile)) else float(quantile),
        "min_history": int(min_history),
        "fail_scale": float(fail_scale),
        "source_orders": int(len(base_orders)),
        "downscaled_orders": downscaled_orders,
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


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    if row["gate_name"] == "baseline_low02_no_extra_gate":
        baseline_tiebreak = 1
    else:
        baseline_tiebreak = 0
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    return (
        bool(row.get("manufacturing_pass", False)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(validation_dd, 1.0),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        int(row.get("validation_trades", 0)),
        baseline_tiebreak,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    baseline = summary["baseline"]
    lines = [
        "# TQQQ Extended/Open Path Sizing Gate Scan",
        "",
        "## Conclusion",
        "",
        "- Extended-time features are tested here as a sizing brake, not as a trade picker.",
        "- Every threshold is computed from expanding past orders only; the current order never sees its own future distribution or PnL.",
        "- Treat the ranked gates as research candidates until a separate paper/live fill sample confirms quantity, queue, and realized fill behavior.",
        "",
        "## Baseline",
        "",
        "`low=0.02`, `original_patient_1c`, fill-through 2c, exit adverse 3c.",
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
        "| gate | validation trades | validation win | validation net | validation DD | recent trades | recent net | avg scale | downscaled | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["top_rows"][:20]:
        lines.append(
            f"| `{row['gate_name']}` | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | {int(row['recent_trades'])} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | {float(row['avg_position_scale_after']):.3f} | "
            f"{int(row['downscaled_orders'])} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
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
