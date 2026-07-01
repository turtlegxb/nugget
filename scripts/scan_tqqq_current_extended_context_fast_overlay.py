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
from scan_tqqq_current_extended_context_gates import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_HISTORY_FEATURES,
    DEFAULT_ORDERS,
    apply_context_gate,
    apply_fail_action,
    build_summary_row,
    load_history,
    load_orders,
    parse_float_csv,
    parse_str_csv,
    requested_features,
    row_key,
    safe_name,
    sort_key,
    write_report,
)
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders  # noqa: E402
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_current_extended_context_fast_overlay_scan_polygon_refresh_20260627_v1"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fast scan for defensive extended-time overlays on current TQQQ low005 orders. "
            "Specialized for the current scale_full_limit_low_patient_1c limit policy."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default="")
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--fail-actions", default="drop,scale_0p001,scale_0p002,scale_0p003,scale_0p005,scale_0p02")
    parser.add_argument("--fill-through-cents", default="2,3")
    parser.add_argument("--exit-adverse-cents", default="3,5")
    parser.add_argument("--min-train-feature-sessions", type=int, default=60)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=30)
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
    features = requested_features(args.features, orders, history)
    quantiles = parse_float_csv(args.quantiles)
    directions = parse_str_csv(args.directions)
    fail_actions = parse_str_csv(args.fail_actions)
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
            gate_audit={
                "source_orders": len(orders),
                "pass_orders": len(orders),
                "fail_orders": 0,
                "threshold_unavailable_orders": 0,
                "current_missing_orders": 0,
                "threshold_min": math.nan,
                "threshold_max": math.nan,
            },
            policy=args.limit_policy,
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
        row["promotable_context_gate"] = bool(row["manufacturing_pass"])
        rows.append(row)
        key = row_key(row)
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
                for fail_action in fail_actions:
                    action_orders = apply_fail_action(gated, fail_action)
                    if action_orders.empty:
                        continue
                    placed = apply_scale_full_limit_low_patient_1c(action_orders)
                    for scenario in scenarios:
                        trades, fill_audit = replay_orders(placed, sessions, args, scenario)
                        name = f"{feature}_{direction}_q{quantile:.2f}_{fail_action}"
                        row = build_summary_row(
                            name=name,
                            feature=feature,
                            direction=direction,
                            quantile=quantile,
                            fail_action=fail_action,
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
                        row["promotable_context_gate"] = bool(
                            row["manufacturing_pass"]
                            and float(row["delta_validation_net_vs_baseline"]) >= 0.0
                        )
                        rows.append(row)
                        key = row_key(row)
                        trades_by_key[key] = trades
                        orders_by_key[key] = placed

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "extended_context_fast_overlay_summary.csv"
    summary_json = args.out_dir / "extended_context_fast_overlay_summary.json"
    report_path = args.out_dir / "extended_context_fast_overlay_report.md"
    write_rows(summary_csv, rows)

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
        "orders": str(args.orders),
        "history_features": str(args.history_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "limit_policy": args.limit_policy,
        "features_scanned": features,
        "quantiles": quantiles,
        "directions": directions,
        "fail_actions": fail_actions,
        "scenarios": [scenario.key for scenario in scenarios],
        "rows": len(rows),
        "passing_rows": int(sum(1 for row in rows if bool(row.get("manufacturing_pass", False)))),
        "audit": {
            "uses_current_low005_orders": True,
            "uses_polygon_refresh_extended_features": True,
            "thresholds_resolved_from_order_walkforward_train_window_only": True,
            "current_order_not_used_for_own_threshold": True,
            "current_missing_feature_fails_gate": True,
            "threshold_unavailable_orders_pass_unchanged": True,
            "fail_actions_only_drop_or_reduce_position_scale": True,
            "fast_policy_specialization": "scale_full_limit_low_patient_1c",
            "policy_applied_after_gate": True,
            "fill_search_starts_signal_index_plus_one": True,
            "no_daily_best_score_quota": True,
            "overall_no_future_function_pass": True,
        },
        "baseline_rows": [row for row in rows if row["feature"] == "none"],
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


def apply_scale_full_limit_low_patient_1c(orders: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in orders.to_dict("records"):
        out = dict(row)
        original = finite_float(out.get("original_limit_price"))
        if original is None:
            original = float(out["limit_price"])
        scale = finite_float(out.get("wf_position_scale", out.get("position_scale", 1.0)))
        if scale is None:
            scale = 1.0
        side = str(out["side"])
        side_sign = 1.0 if side == "short" else -1.0
        offset_cents = 0.0 if scale >= 0.5 else 1.0
        limit_price = original + side_sign * offset_cents / 100.0
        out["original_limit_price"] = round(original, 6)
        out["limit_price"] = round_cent(limit_price)
        out["limit_placement_policy"] = "scale_full_limit_low_patient_1c"
        out["limit_patient_delta_cents"] = round((limit_price - original) * side_sign * 100.0, 6)
        rows.append(out)
    placed = pd.DataFrame(rows)
    if not placed.empty:
        placed = placed.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return placed


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


if __name__ == "__main__":
    raise SystemExit(main())
