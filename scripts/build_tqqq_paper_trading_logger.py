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
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, simulate_order  # noqa: E402
from walkforward_limit_path_selector import round_cent  # noqa: E402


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
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_paper_logger_polygon_refresh_low005_20260627_v1"

LIVE_LOG_COLUMNS = (
    "live_broker_order_id",
    "live_submitted_at",
    "live_intended_qty",
    "live_submitted_qty",
    "live_submitted_limit_price",
    "live_status",
    "live_touched_observed",
    "live_filled_qty",
    "live_avg_fill_price",
    "live_first_fill_at",
    "live_last_fill_at",
    "live_cancel_at",
    "live_cancel_reason",
    "live_notes",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build paper-trading order and fill logger templates for the selected TQQQ limit strategy."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--strategy-label", default="tqqq_lowdd_patient1c_uvxy_pre60_gate")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument(
        "--policies",
        default="original_limit,original_patient_1c,scale_full_limit_low_patient_1c",
    )
    parser.add_argument("--fill-assumption-cents", default="0,1,2,3")
    parser.add_argument("--shadow-full-tier-quality-feature", default="uvxy_path_pre60_close_pos")
    parser.add_argument("--shadow-full-tier-quality-quantile", type=float, default=0.20)
    parser.add_argument("--shadow-full-tier-quality-direction", choices=("ge", "le"), default="ge")
    parser.add_argument("--shadow-full-tier-quality-action", default="zero_full_tier_if_fail")
    parser.add_argument("--shadow-full-tier-scale-threshold", type=float, default=0.999)
    parser.add_argument("--min-shadow-train-feature-sessions", type=int, default=60)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=int(args.recent_days))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    orders["session_date"] = orders["session_date"].astype(str)
    orders = orders[orders["session_date"].isin(sessions)].copy()
    orders = orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    orders, shadow_gate_summary = add_shadow_full_tier_quality_gate(orders, args)

    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    fill_assumptions = [float(item.strip()) for item in args.fill_assumption_cents.split(",") if item.strip()]

    probe_rows: list[dict[str, Any]] = []
    for policy in policies:
        for order in apply_policy(orders, policy).to_dict("records"):
            session = sessions[str(order["session_date"])]
            probe_rows.append(probe_row(order, session, args, policy))

    sequence_rows: list[dict[str, Any]] = []
    for policy in policies:
        policy_orders = apply_policy(orders, policy)
        for fill_cents in fill_assumptions:
            sequence_rows.extend(sequence_blotter(policy_orders, sessions, args, policy, fill_cents))

    probe_csv = args.out_dir / "paper_order_probe.csv"
    sequence_csv = args.out_dir / "paper_sequence_blotter.csv"
    summary_csv = args.out_dir / "paper_logger_summary.csv"
    report_path = args.out_dir / "paper_logger_report.md"
    summary_json = args.out_dir / "paper_logger_summary.json"
    write_rows(probe_csv, probe_rows)
    write_rows(sequence_csv, sequence_rows)
    summary_rows = summarize_sequence(sequence_rows, split_date, recent_start)
    write_rows(summary_csv, summary_rows)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "strategy_label": args.strategy_label,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "source_orders": int(len(orders)),
        "policies": policies,
        "fill_assumption_cents": fill_assumptions,
        "audit": {
            "no_retraining_or_reselection": True,
            "uses_selected_orders_only": True,
            "touch_and_through_metrics_use_post_signal_bars_only": True,
            "sequence_blotter_preserves_overlap_and_daily_stop": True,
            "live_columns_are_blank_for_manual_or_broker_fill_logs": True,
            "shadow_full_tier_quality_gate_is_monitoring_only": True,
            "shadow_full_tier_quality_thresholds_use_fold_train_features": True,
            "no_future_function_added": True,
        },
        "shadow_full_tier_quality_gate": shadow_gate_summary,
        "outputs": {
            "probe_csv": str(probe_csv),
            "sequence_csv": str(sequence_csv),
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
        "top_summary_rows": summary_rows[:30],
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def apply_policy(orders: pd.DataFrame, policy: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for order in orders.to_dict("records"):
        out = dict(order)
        original = float(order["limit_price"])
        if policy == "original_limit":
            limit_price = original
        elif policy == "original_patient_1c":
            limit_price = original + patient_sign(str(order["side"])) * 0.01
        elif policy == "original_patient_2c":
            limit_price = original + patient_sign(str(order["side"])) * 0.02
        elif policy == "scale_full_limit_low_patient_1c":
            scale = finite_float(order.get("wf_position_scale", order.get("position_scale", 1.0)), default=1.0)
            offset_cents = 0.0 if scale >= 0.5 else 1.0
            limit_price = original + patient_sign(str(order["side"])) * offset_cents / 100.0
        elif policy == "gatepass_patient_0c_gatefail_patient_1c":
            offset_cents = 1.0 if truthy(order.get("wf_ext_open_path_gate_downscaled", False)) else 0.0
            limit_price = original + patient_sign(str(order["side"])) * offset_cents / 100.0
        else:
            raise ValueError(f"Unknown paper policy: {policy}")
        out["paper_policy"] = policy
        out["original_limit_price"] = round(original, 6)
        out["paper_limit_price"] = round_cent(limit_price)
        out["limit_price"] = round_cent(limit_price)
        out["paper_patient_delta_cents"] = round((limit_price - original) * patient_sign(str(order["side"])) * 100.0, 6)
        rows.append(out)
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def add_shadow_full_tier_quality_gate(
    orders: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    feature = str(args.shadow_full_tier_quality_feature).strip()
    modified = orders.copy()
    if not feature:
        return modified, {"enabled": False}

    gate_name = (
        f"{feature}_{args.shadow_full_tier_quality_direction}"
        f"_q{float(args.shadow_full_tier_quality_quantile):.2f}_shadow_full_tier"
    )
    default_columns = {
        "wf_shadow_full_tier_quality_gate": gate_name,
        "wf_shadow_full_tier_quality_feature": feature,
        "wf_shadow_full_tier_quality_direction": args.shadow_full_tier_quality_direction,
        "wf_shadow_full_tier_quality_quantile": float(args.shadow_full_tier_quality_quantile),
        "wf_shadow_full_tier_quality_action": args.shadow_full_tier_quality_action,
        "wf_shadow_full_tier_quality_threshold": math.nan,
        "wf_shadow_full_tier_quality_value": math.nan,
        "wf_shadow_full_tier_quality_train_sessions": 0,
        "wf_shadow_full_tier_quality_threshold_available": False,
        "wf_shadow_full_tier_quality_missing": True,
        "wf_shadow_full_tier_quality_pass": False,
        "wf_shadow_full_tier_quality_full_tier": False,
        "wf_shadow_full_tier_quality_would_block": False,
    }
    for column, value in default_columns.items():
        modified[column] = value

    required_order_columns = {"wf_fold", "wf_train_start", "wf_train_end", "wf_position_scale"}
    if feature not in modified.columns or not required_order_columns.issubset(modified.columns):
        summary = {
            "enabled": True,
            "gate_name": gate_name,
            "feature": feature,
            "status": "missing_required_order_columns",
            "required_order_columns": sorted(required_order_columns | {feature}),
            "available_order_columns": sorted(set(modified.columns)),
        }
        return modified, summary

    extended = pd.read_csv(args.extended_features)
    extended["session_date"] = extended["session_date"].astype(str)
    if feature not in extended.columns:
        summary = shadow_summary(modified, args, gate_name, feature, status="missing_extended_feature")
        return modified, summary

    threshold_by_fold: dict[int, tuple[float, int]] = {}
    for fold, group in modified.groupby("wf_fold", sort=True):
        fold_int = int(fold)
        sample = group.iloc[0]
        train_start = str(sample["wf_train_start"])
        train_end = str(sample["wf_train_end"])
        train = extended[
            (extended["session_date"] >= train_start)
            & (extended["session_date"] <= train_end)
        ]
        values = pd.to_numeric(train[feature], errors="coerce").replace([math.inf, -math.inf], math.nan).dropna()
        threshold = math.nan
        if len(values) >= int(args.min_shadow_train_feature_sessions):
            threshold = float(values.quantile(float(args.shadow_full_tier_quality_quantile)))
        threshold_by_fold[fold_int] = (threshold, int(len(values)))

    thresholds: list[float] = []
    train_counts: list[int] = []
    threshold_available: list[bool] = []
    values: list[float] = []
    missing: list[bool] = []
    passes: list[bool] = []
    full_tier: list[bool] = []
    would_block: list[bool] = []
    for row in modified.to_dict("records"):
        threshold, count = threshold_by_fold.get(int(row["wf_fold"]), (math.nan, 0))
        value = finite_or_nan(row.get(feature))
        available = math.isfinite(threshold)
        is_missing = not math.isfinite(value)
        if not available or is_missing:
            passed = False
        elif args.shadow_full_tier_quality_direction == "ge":
            passed = value >= threshold
        else:
            passed = value <= threshold
        is_full = finite_float(
            row.get("wf_position_scale", row.get("position_scale", 1.0)),
            default=1.0,
        ) >= float(args.shadow_full_tier_scale_threshold)
        block = bool(is_full and not passed)
        thresholds.append(threshold)
        train_counts.append(count)
        threshold_available.append(available)
        values.append(value)
        missing.append(is_missing)
        passes.append(bool(passed))
        full_tier.append(bool(is_full))
        would_block.append(block)

    modified["wf_shadow_full_tier_quality_threshold"] = thresholds
    modified["wf_shadow_full_tier_quality_value"] = values
    modified["wf_shadow_full_tier_quality_train_sessions"] = train_counts
    modified["wf_shadow_full_tier_quality_threshold_available"] = threshold_available
    modified["wf_shadow_full_tier_quality_missing"] = missing
    modified["wf_shadow_full_tier_quality_pass"] = passes
    modified["wf_shadow_full_tier_quality_full_tier"] = full_tier
    modified["wf_shadow_full_tier_quality_would_block"] = would_block
    return modified, shadow_summary(modified, args, gate_name, feature, status="enabled")


def shadow_summary(
    orders: pd.DataFrame,
    args: argparse.Namespace,
    gate_name: str,
    feature: str,
    *,
    status: str,
) -> dict[str, Any]:
    full = orders[orders["wf_shadow_full_tier_quality_full_tier"].astype(bool)]
    block = orders[orders["wf_shadow_full_tier_quality_would_block"].astype(bool)]
    low = orders[~orders["wf_shadow_full_tier_quality_full_tier"].astype(bool)]
    return {
        "enabled": True,
        "status": status,
        "gate_name": gate_name,
        "feature": feature,
        "direction": args.shadow_full_tier_quality_direction,
        "quantile": float(args.shadow_full_tier_quality_quantile),
        "action": args.shadow_full_tier_quality_action,
        "extended_features": str(args.extended_features),
        "source_orders": int(len(orders)),
        "full_tier_orders": int(len(full)),
        "low_tier_orders": int(len(low)),
        "would_block_full_tier_orders": int(len(block)),
        "would_block_full_tier_rate": safe_div(len(block), len(full)),
        "missing_value_orders": int(orders["wf_shadow_full_tier_quality_missing"].astype(bool).sum()),
        "threshold_missing_orders": int((~orders["wf_shadow_full_tier_quality_threshold_available"].astype(bool)).sum()),
    }


def probe_row(order: dict[str, Any], session: Any, args: argparse.Namespace, policy: str) -> dict[str, Any]:
    scan = scan_limit_path(order, session)
    estimated_base_qty = estimate_desired_shares(
        order,
        float(order["limit_price"]),
        args.initial_capital,
        0.0,
        args,
        position_scale_override=1.0,
    )
    estimated_shares = estimate_desired_shares(order, float(order["limit_price"]), args.initial_capital, 0.0, args)
    row = {
        "strategy_label": args.strategy_label,
        "paper_policy": policy,
        "session_date": str(order["session_date"]),
        "signal_time": order.get("signal_time", ""),
        "signal_index": int(order["signal_index"]),
        "minute": int(order["minute"]),
        "side": str(order["side"]),
        "paper_limit_price": round(float(order["limit_price"]), 6),
        "original_limit_price": round(float(order.get("original_limit_price", order["limit_price"])), 6),
        "paper_patient_delta_cents": float(order.get("paper_patient_delta_cents", 0.0)),
        "entry_timeout_bars": int(order["entry_timeout_bars"]),
        "estimated_full_qty": estimated_shares,
        "estimated_base_qty": estimated_base_qty,
        "estimated_intended_qty": estimated_shares,
        "wf_position_scale": float(order.get("wf_position_scale", order.get("position_scale", 1.0))),
        **order_tracking_fields(order),
        **scan,
    }
    add_live_columns(row)
    return row


def sequence_blotter(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    policy: str,
    fill_cents: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    scenario = FillScenario(fill_cents, 100.0, 1.0, 0.0)
    for session_date, day_orders in orders.groupby("session_date", sort=True):
        session = sessions[str(session_date)]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in day_orders.sort_values(["signal_index", "limit_price"]).to_dict("records"):
            scan = scan_limit_path(order, session)
            desired = estimate_desired_shares(order, float(order["limit_price"]), equity, daily_net, args)
            row = base_sequence_row(order, args, policy, fill_cents, equity, daily_net, desired, scan)
            signal_index = int(order["signal_index"])
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                row["sequence_status"] = "blocked_daily_limit"
                rows.append(row)
                continue
            if signal_index <= last_exit:
                row["sequence_status"] = "blocked_overlap"
                rows.append(row)
                continue
            result = simulate_order(session, order, args, scenario, equity, daily_net, rng=None)
            if result["status"] == "missed_no_touch":
                row["sequence_status"] = "missed_unfilled"
                rows.append(row)
                continue
            if result["status"] == "skipped_liquidity":
                row["sequence_status"] = "skipped_no_qty"
                row["sim_desired_shares"] = int(result.get("desired_shares", desired))
                row["sim_filled_shares"] = int(result.get("filled_shares", 0))
                rows.append(row)
                continue
            trade = result["trade"]
            row.update(
                {
                    "sequence_status": "filled",
                    "sim_entry_time": trade["entry_time"],
                    "sim_entry_index": trade["entry_index"],
                    "sim_fill_delay_bars": int(trade["entry_index"]) - signal_index,
                    "sim_entry_price": trade["entry"],
                    "sim_exit_time": trade["exit_time"],
                    "sim_exit_index": trade["exit_index"],
                    "sim_exit_price": trade["exit"],
                    "sim_outcome": trade["outcome"],
                    "sim_desired_shares": int(trade["desired_shares"]),
                    "sim_filled_shares": int(trade["shares"]),
                    "sim_fill_fraction": float(trade["fill_fraction"]),
                    "sim_notional": float(trade["notional"]),
                    "sim_net_pnl": float(trade["net_pnl"]),
                    "sim_equity_after": float(trade["equity_after"]),
                }
            )
            rows.append(row)
            equity = float(trade["equity_after"])
            daily_net += float(trade["net_pnl"])
            daily_count += 1
            last_exit = int(trade["exit_index"])
    return rows


def base_sequence_row(
    order: dict[str, Any],
    args: argparse.Namespace,
    policy: str,
    fill_cents: float,
    equity: float,
    daily_net: float,
    desired: int,
    scan: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "strategy_label": args.strategy_label,
        "paper_policy": policy,
        "fill_assumption": fill_assumption_label(fill_cents),
        "fill_assumption_cents": fill_cents,
        "session_date": str(order["session_date"]),
        "signal_time": order.get("signal_time", ""),
        "signal_index": int(order["signal_index"]),
        "minute": int(order["minute"]),
        "side": str(order["side"]),
        "paper_limit_price": round(float(order["limit_price"]), 6),
        "original_limit_price": round(float(order.get("original_limit_price", order["limit_price"])), 6),
        "paper_patient_delta_cents": float(order.get("paper_patient_delta_cents", 0.0)),
        "entry_timeout_bars": int(order["entry_timeout_bars"]),
        "sequence_status": "",
        "equity_before_order": round(equity, 6),
        "daily_net_before_order": round(daily_net, 6),
        "estimated_desired_shares": desired,
        "estimated_base_qty": estimate_desired_shares(
            order,
            float(order["limit_price"]),
            equity,
            daily_net,
            args,
            position_scale_override=1.0,
        ),
        "estimated_intended_qty": desired,
        "wf_position_scale": float(order.get("wf_position_scale", order.get("position_scale", 1.0))),
        **order_tracking_fields(order),
        "sim_entry_time": "",
        "sim_entry_index": "",
        "sim_fill_delay_bars": "",
        "sim_entry_price": "",
        "sim_exit_time": "",
        "sim_exit_index": "",
        "sim_exit_price": "",
        "sim_outcome": "",
        "sim_desired_shares": "",
        "sim_filled_shares": "",
        "sim_fill_fraction": "",
        "sim_notional": "",
        "sim_net_pnl": "",
        "sim_equity_after": "",
        **scan,
    }
    add_live_columns(row)
    return row


def scan_limit_path(order: dict[str, Any], session: Any) -> dict[str, Any]:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    end_index = min(len(session), signal_index + timeout + 1)
    output: dict[str, Any] = {}
    for cents in (0.0, 1.0, 2.0, 3.0):
        key = "touch" if cents == 0.0 else f"through_{int(cents)}c"
        hit_index = first_hit_index(session, side, limit_price, signal_index + 1, end_index, cents / 100.0)
        output[f"{key}_hit"] = hit_index is not None
        output[f"{key}_time"] = session.timestamp[hit_index] if hit_index is not None else ""
        output[f"{key}_index"] = hit_index if hit_index is not None else ""
        output[f"{key}_delay_bars"] = hit_index - signal_index if hit_index is not None else ""
        output[f"{key}_bar_volume"] = float(session.volume[hit_index]) if hit_index is not None else ""
    touch_volume = output.get("touch_bar_volume", "")
    if isinstance(touch_volume, float):
        output["max_touch_qty_0p10pct_volume"] = math.floor(touch_volume * 0.001)
        output["max_touch_qty_0p25pct_volume"] = math.floor(touch_volume * 0.0025)
        output["max_touch_qty_1p00pct_volume"] = math.floor(touch_volume * 0.01)
    else:
        output["max_touch_qty_0p10pct_volume"] = ""
        output["max_touch_qty_0p25pct_volume"] = ""
        output["max_touch_qty_1p00pct_volume"] = ""
    output["touched_but_not_through_1c"] = bool(output["touch_hit"]) and not bool(output["through_1c_hit"])
    output["touched_but_not_through_2c"] = bool(output["touch_hit"]) and not bool(output["through_2c_hit"])
    output["touched_but_not_through_3c"] = bool(output["touch_hit"]) and not bool(output["through_3c_hit"])
    return output


def first_hit_index(
    session: Any,
    side: str,
    limit_price: float,
    start_index: int,
    end_index: int,
    through_per_share: float,
) -> int | None:
    for index in range(start_index, end_index):
        if side == "long" and float(session.low[index]) <= limit_price - through_per_share:
            return index
        if side == "short" and float(session.high[index]) >= limit_price + through_per_share:
            return index
    return None


def estimate_desired_shares(
    order: dict[str, Any],
    limit_price: float,
    equity_before: float,
    daily_net: float,
    args: argparse.Namespace,
    *,
    position_scale_override: float | None = None,
) -> int:
    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2.0 * commission_side
    stop_distance = float(order["wf_stop_per_share"])
    remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + commission_side, 1e-9))
    position_scale = (
        float(position_scale_override)
        if position_scale_override is not None
        else float(order.get("wf_position_scale", order.get("position_scale", 1.0)))
    )
    if not math.isfinite(position_scale):
        position_scale = 1.0
    return math.floor(max(0, min(max_risk_shares, max_capital_shares)) * max(0.0, position_scale))


def order_tracking_fields(order: dict[str, Any]) -> dict[str, Any]:
    return {
        "wf_ext_meta_gate": order.get("wf_ext_meta_gate", ""),
        "wf_ext_meta_score": order.get("wf_ext_meta_score", ""),
        "wf_ext_size_policy": order.get("wf_ext_size_policy", ""),
        "wf_base_low_scale": order.get("wf_base_low_scale", ""),
        "wf_ext_open_path_gate": order.get("wf_ext_open_path_gate", ""),
        "wf_ext_open_path_gate_feature": order.get("wf_ext_open_path_gate_feature", ""),
        "wf_ext_open_path_gate_direction": order.get("wf_ext_open_path_gate_direction", ""),
        "wf_ext_open_path_gate_quantile": order.get("wf_ext_open_path_gate_quantile", ""),
        "wf_ext_open_path_gate_fail_scale": order.get("wf_ext_open_path_gate_fail_scale", ""),
        "wf_ext_open_path_gate_downscaled": order.get("wf_ext_open_path_gate_downscaled", ""),
        "wf_shadow_full_tier_quality_gate": order.get("wf_shadow_full_tier_quality_gate", ""),
        "wf_shadow_full_tier_quality_feature": order.get("wf_shadow_full_tier_quality_feature", ""),
        "wf_shadow_full_tier_quality_direction": order.get("wf_shadow_full_tier_quality_direction", ""),
        "wf_shadow_full_tier_quality_quantile": order.get("wf_shadow_full_tier_quality_quantile", ""),
        "wf_shadow_full_tier_quality_action": order.get("wf_shadow_full_tier_quality_action", ""),
        "wf_shadow_full_tier_quality_value": order.get("wf_shadow_full_tier_quality_value", ""),
        "wf_shadow_full_tier_quality_threshold": order.get("wf_shadow_full_tier_quality_threshold", ""),
        "wf_shadow_full_tier_quality_train_sessions": order.get("wf_shadow_full_tier_quality_train_sessions", ""),
        "wf_shadow_full_tier_quality_threshold_available": order.get(
            "wf_shadow_full_tier_quality_threshold_available",
            "",
        ),
        "wf_shadow_full_tier_quality_missing": order.get("wf_shadow_full_tier_quality_missing", ""),
        "wf_shadow_full_tier_quality_pass": order.get("wf_shadow_full_tier_quality_pass", ""),
        "wf_shadow_full_tier_quality_full_tier": order.get("wf_shadow_full_tier_quality_full_tier", ""),
        "wf_shadow_full_tier_quality_would_block": order.get("wf_shadow_full_tier_quality_would_block", ""),
    }


def summarize_sequence(rows: list[dict[str, Any]], split_date: str, recent_start: date) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scope_name, predicate in (
        ("all", lambda row: True),
        ("validation", lambda row: str(row["session_date"]) >= split_date),
        ("recent", lambda row: date.fromisoformat(str(row["session_date"])) >= recent_start),
    ):
        scoped = [row for row in rows if predicate(row)]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in scoped:
            groups.setdefault((str(row["paper_policy"]), str(row["fill_assumption"])), []).append(row)
        for (policy, fill_assumption), group in sorted(groups.items()):
            filled = [row for row in group if row["sequence_status"] == "filled"]
            touched = [row for row in group if bool(row.get("touch_hit"))]
            through_1c = [row for row in group if bool(row.get("through_1c_hit"))]
            touched_not_1c = [row for row in group if bool(row.get("touched_but_not_through_1c"))]
            pnl = [float(row["sim_net_pnl"]) for row in filled if row.get("sim_net_pnl") != ""]
            wins = [value for value in pnl if value > 0]
            output.append(
                {
                    "scope": scope_name,
                    "paper_policy": policy,
                    "fill_assumption": fill_assumption,
                    "orders": len(group),
                    "filled_orders": len(filled),
                    "missed_orders": sum(1 for row in group if row["sequence_status"] == "missed_unfilled"),
                    "blocked_overlap_orders": sum(1 for row in group if row["sequence_status"] == "blocked_overlap"),
                    "daily_limit_blocks": sum(1 for row in group if row["sequence_status"] == "blocked_daily_limit"),
                    "touch_rate": safe_div(len(touched), len(group)),
                    "through_1c_rate": safe_div(len(through_1c), len(group)),
                    "touched_not_through_1c_rate": safe_div(len(touched_not_1c), len(group)),
                    "fill_rate": safe_div(len(filled), len(group)),
                    "avg_fill_delay_bars": avg_number(row.get("sim_fill_delay_bars") for row in filled),
                    "avg_touch_delay_bars": avg_number(row.get("touch_delay_bars") for row in touched),
                    "win_rate": safe_div(len(wins), len(filled)),
                    "total_net_pnl": sum(pnl),
                }
            )
    return output


def write_report(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["top_summary_rows"]
    lines = [
        "# TQQQ Paper-Trading Logger",
        "",
        "## Summary",
        "",
        f"- strategy label: `{summary['strategy_label']}`",
        f"- source orders: {summary['source_orders']}",
        f"- policies: {', '.join(summary['policies'])}",
        f"- fill assumptions: {', '.join(fill_assumption_label(value) for value in summary['fill_assumption_cents'])}",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        f"- shadow full-tier quality gate: `{summary['shadow_full_tier_quality_gate'].get('gate_name', '')}`",
        f"- shadow would-block full-tier orders: {summary['shadow_full_tier_quality_gate'].get('would_block_full_tier_orders', 0)}",
        "",
        "## Sequence Baseline",
        "",
        "| scope | policy | fill | orders | filled | missed | blocked | touch | through1c | touched-not-1c | avg fill delay | win | net PnL |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scope']} | `{row['paper_policy']}` | `{row['fill_assumption']}` | "
            f"{row['orders']} | {row['filled_orders']} | {row['missed_orders']} | "
            f"{row['blocked_overlap_orders']} | {row['touch_rate']:.1%} | "
            f"{row['through_1c_rate']:.1%} | {row['touched_not_through_1c_rate']:.1%} | "
            f"{row['avg_fill_delay_bars']:.2f} | {row['win_rate']:.1%} | ${row['total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Shadow Full-Tier Quality Gate",
            "",
            "| gate | feature | direction | quantile | full-tier orders | would-block full-tier | block rate | missing values |",
            "|---|---|---|---:|---:|---:|---:|---:|",
            (
                f"| `{summary['shadow_full_tier_quality_gate'].get('gate_name', '')}` | "
                f"`{summary['shadow_full_tier_quality_gate'].get('feature', '')}` | "
                f"`{summary['shadow_full_tier_quality_gate'].get('direction', '')}` | "
                f"{float(summary['shadow_full_tier_quality_gate'].get('quantile', 0.0)):.2f} | "
                f"{summary['shadow_full_tier_quality_gate'].get('full_tier_orders', 0)} | "
                f"{summary['shadow_full_tier_quality_gate'].get('would_block_full_tier_orders', 0)} | "
                f"{float(summary['shadow_full_tier_quality_gate'].get('would_block_full_tier_rate', 0.0)):.1%} | "
                f"{summary['shadow_full_tier_quality_gate'].get('missing_value_orders', 0)} |"
            ),
            "",
            "## How To Use",
            "",
            "- `paper_order_probe.csv` is the order-level diagnostic: one row per selected order and policy, with touch/through timestamps and blank live-fill columns.",
            "- `paper_sequence_blotter.csv` is the sequence-aware blotter: overlap and daily stop are preserved for each fill assumption.",
            "- During paper trading, fill `live_*` columns from broker/order logs, then compare live touch-fill behavior against `touch_hit`, `through_1c_hit`, `through_2c_hit`, and `through_3c_hit`.",
            "- Shadow full-tier quality fields are monitoring-only; do not block orders from these fields until a fresh paper/live sample confirms the gate.",
            "- Record `live_intended_qty`, `live_submitted_qty`, and `live_submitted_limit_price`; the UVXY gate can downscale full-size looking orders, so submitted quantity is part of the strategy evidence.",
            "- The key metric is `touched_limit_but_unfilled / touched_limit_orders`; if it is high, prefer the +1c patient defense or lower size.",
            "",
            "## Files",
            "",
            f"- probe CSV: `{summary['outputs']['probe_csv']}`",
            f"- sequence blotter CSV: `{summary['outputs']['sequence_csv']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def patient_sign(side: str) -> float:
    return 1.0 if side == "short" else -1.0


def finite_float(value: Any, *, default: float) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def finite_or_nan(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return math.nan
    return out if math.isfinite(out) else math.nan


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    try:
        return bool(int(value))
    except Exception:
        return bool(value)


def fill_assumption_label(cents: float) -> str:
    return "touch" if float(cents) == 0.0 else f"through_{cents:g}c"


def add_live_columns(row: dict[str, Any]) -> None:
    for column in LIVE_LOG_COLUMNS:
        row[column] = ""


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def avg_number(values: Any) -> float:
    nums: list[float] = []
    for value in values:
        if value == "" or value is None:
            continue
        try:
            number = float(value)
        except Exception:
            continue
        if math.isfinite(number):
            nums.append(number)
    return sum(nums) / len(nums) if nums else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
