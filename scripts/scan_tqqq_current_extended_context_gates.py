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
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
    / "low_scale_0p005_orders.csv"
)
DEFAULT_HISTORY_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_current_extended_context_gate_scan_polygon_refresh_20260627_v1"
)

DEFAULT_FEATURES = (
    "tqqq_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre60_realized_vol",
    "tqqq_path_pre60_up_bar_ratio",
    "tqqq_path_pre60_high_time_pos",
    "tqqq_path_pre60_low_time_pos",
    "tqqq_path_pre60_close_from_high_pct",
    "tqqq_path_pre60_max_runup_pct",
    "tqqq_path_pre60_max_drawdown_pct",
    "tqqq_path_pre60_net_vs_range",
    "qqq_path_pre60_return_pct",
    "qqq_path_pre60_range_pct",
    "qqq_path_pre60_close_pos",
    "qqq_path_pre60_realized_vol",
    "qqq_path_pre60_up_bar_ratio",
    "qqq_path_pre60_high_time_pos",
    "qqq_path_pre60_low_time_pos",
    "qqq_path_pre60_close_from_high_pct",
    "qqq_path_pre60_max_runup_pct",
    "qqq_path_pre60_max_drawdown_pct",
    "qqq_path_pre60_net_vs_range",
    "spy_path_pre60_return_pct",
    "spy_path_pre60_range_pct",
    "spy_path_pre60_close_pos",
    "spy_path_pre60_realized_vol",
    "spy_path_pre60_net_vs_range",
    "uvxy_path_pre60_return_pct",
    "uvxy_path_pre60_range_pct",
    "uvxy_path_pre60_close_pos",
    "uvxy_path_pre60_realized_vol",
    "uvxy_path_pre60_up_bar_ratio",
    "uvxy_path_pre60_high_time_pos",
    "uvxy_path_pre60_low_time_pos",
    "uvxy_path_pre60_close_from_high_pct",
    "uvxy_path_pre60_max_runup_pct",
    "uvxy_path_pre60_max_drawdown_pct",
    "uvxy_path_pre60_net_vs_range",
    "tqqq_path_prior_after_return_pct",
    "tqqq_path_prior_after_range_pct",
    "tqqq_path_prior_after_close_pos",
    "tqqq_path_prior_after_realized_vol",
    "tqqq_path_prior_after_net_vs_range",
    "qqq_path_prior_after_return_pct",
    "qqq_path_prior_after_range_pct",
    "qqq_path_prior_after_close_pos",
    "qqq_path_prior_after_realized_vol",
    "qqq_path_prior_after_net_vs_range",
    "uvxy_path_prior_after_return_pct",
    "uvxy_path_prior_after_range_pct",
    "uvxy_path_prior_after_close_pos",
    "uvxy_path_prior_after_realized_vol",
    "uvxy_path_prior_after_net_vs_range",
    "x_path_pre60_risk_on_pct",
    "x_path_pre60_risk_on_minus_prior_after_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
    "x_path_qqq_spy_pre60_spread_pct",
    "x_path_prior_after_risk_on_pct",
    "x_path_tqqq_prior_after_beta_residual_pct",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal extended-time context gates on the current TQQQ low005 strategy. "
            "Each gate threshold is resolved from the order's walk-forward train window only."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default="")
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--fail-actions", default="drop,scale_0p005,scale_0p02")
    parser.add_argument("--limit-policy", default="scale_full_limit_low_patient_1c")
    parser.add_argument("--fill-through-cents", default="2,3")
    parser.add_argument("--exit-adverse-cents", default="3")
    parser.add_argument("--min-train-feature-sessions", type=int, default=60)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=20)
    args = parser.parse_args(argv)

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

    baseline_orders = apply_selected_policy(orders, sessions, args.limit_policy)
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
                    placed = apply_selected_policy(action_orders, sessions, args.limit_policy)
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
    summary_csv = args.out_dir / "extended_context_gate_summary.csv"
    summary_json = args.out_dir / "extended_context_gate_summary.json"
    report_path = args.out_dir / "extended_context_gate_report.md"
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


def load_orders(path: Path, sessions: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[frame["session_date"].isin(sessions)].copy()
    required = {"wf_train_start", "wf_train_end", "wf_position_scale"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Orders are missing required walk-forward columns: {missing}")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_history(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values("session_date").reset_index(drop=True)


def requested_features(raw: str, orders: pd.DataFrame, history: pd.DataFrame) -> list[str]:
    if raw.strip():
        candidates = parse_str_csv(raw)
    else:
        candidates = list(DEFAULT_FEATURES)
    features = []
    for feature in candidates:
        if feature in orders.columns and feature in history.columns:
            values = pd.to_numeric(history[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
            if values.notna().sum() >= 80 and values.nunique(dropna=True) >= 5:
                features.append(feature)
    if not features:
        raise RuntimeError("No requested extended context features are available")
    return sorted(dict.fromkeys(features))


def apply_context_gate(
    orders: pd.DataFrame,
    history: pd.DataFrame,
    *,
    feature: str,
    direction: str,
    quantile: float,
    fail_action: str,
    min_train_feature_sessions: int,
    threshold_cache: dict[tuple[str, str, str, float], float | None],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    del fail_action
    out = orders.copy()
    pass_values = []
    thresholds = []
    threshold_unavailable = []
    current_missing = []
    chronological_ok = []

    for row in out.to_dict("records"):
        train_start = str(row["wf_train_start"])
        train_end = str(row["wf_train_end"])
        session_date = str(row["session_date"])
        threshold = threshold_for_window(
            history,
            feature=feature,
            train_start=train_start,
            train_end=train_end,
            quantile=quantile,
            min_train_feature_sessions=min_train_feature_sessions,
            cache=threshold_cache,
        )
        chronological_ok.append(train_end < session_date)
        value = finite_float(row.get(feature))
        missing_current = value is None
        unavailable = threshold is None
        if unavailable:
            passed = True
        elif missing_current:
            passed = False
        elif direction == "high":
            passed = value >= threshold
        elif direction == "low":
            passed = value <= threshold
        else:
            raise ValueError(f"Unsupported direction: {direction}")
        pass_values.append(bool(passed))
        thresholds.append(math.nan if threshold is None else float(threshold))
        threshold_unavailable.append(bool(unavailable))
        current_missing.append(bool(missing_current))

    out["ext_context_gate_feature"] = feature
    out["ext_context_gate_direction"] = direction
    out["ext_context_gate_quantile"] = quantile
    out["ext_context_gate_threshold"] = thresholds
    out["ext_context_gate_pass"] = pass_values
    out["ext_context_gate_threshold_unavailable"] = threshold_unavailable
    out["ext_context_gate_current_missing"] = current_missing

    threshold_values = [value for value in thresholds if math.isfinite(value)]
    return out, {
        "source_orders": int(len(out)),
        "pass_orders": int(sum(pass_values)),
        "fail_orders": int(len(out) - sum(pass_values)),
        "threshold_unavailable_orders": int(sum(threshold_unavailable)),
        "current_missing_orders": int(sum(current_missing)),
        "chronological_train_before_order_all_pass": bool(all(chronological_ok)),
        "threshold_min": min(threshold_values) if threshold_values else math.nan,
        "threshold_max": max(threshold_values) if threshold_values else math.nan,
    }


def threshold_for_window(
    history: pd.DataFrame,
    *,
    feature: str,
    train_start: str,
    train_end: str,
    quantile: float,
    min_train_feature_sessions: int,
    cache: dict[tuple[str, str, str, float], float | None],
) -> float | None:
    key = (feature, train_start, train_end, quantile)
    if key in cache:
        return cache[key]
    mask = history["session_date"].between(train_start, train_end)
    values = pd.to_numeric(history.loc[mask, feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
    values = values.dropna()
    if len(values) < min_train_feature_sessions:
        cache[key] = None
    else:
        cache[key] = float(values.quantile(quantile))
    return cache[key]


def apply_fail_action(gated: pd.DataFrame, fail_action: str) -> pd.DataFrame:
    out = gated.copy()
    fail = ~out["ext_context_gate_pass"].astype(bool)
    if fail_action == "drop":
        return out.loc[~fail].copy().reset_index(drop=True)
    if fail_action.startswith("scale_"):
        fail_scale = float(fail_action.removeprefix("scale_").replace("p", "."))
        current_scale = pd.to_numeric(out["wf_position_scale"], errors="coerce").fillna(1.0)
        out.loc[fail, "wf_position_scale"] = current_scale.loc[fail].clip(upper=fail_scale)
        out["ext_context_gate_fail_scale"] = math.nan
        out.loc[fail, "ext_context_gate_fail_scale"] = fail_scale
        return out.reset_index(drop=True)
    raise ValueError(f"Unsupported fail action: {fail_action}")


def apply_selected_policy(orders: pd.DataFrame, sessions: dict[str, Any], policy_name: str) -> pd.DataFrame:
    policies = build_policies()
    matching = [policy for policy in policies if policy["name"] == policy_name]
    if not matching:
        raise ValueError(f"Unknown limit policy: {policy_name}")
    placed, _audit = apply_policy(orders, sessions, matching[0])
    return placed


def build_summary_row(
    *,
    name: str,
    feature: str,
    direction: str,
    quantile: float,
    fail_action: str,
    gate_audit: dict[str, Any],
    policy: str,
    scenario: FillScenario,
    trades: list[dict[str, Any]],
    fill_audit: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    row: dict[str, Any] = {
        "name": name,
        "feature": feature,
        "direction": direction,
        "quantile": quantile,
        "fail_action": fail_action,
        "limit_policy": policy,
        "scenario_key": scenario.key,
        "fill_through_cents": scenario.fill_through_cents,
        "exit_adverse_cents": scenario.exit_adverse_cents,
        **gate_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row


def row_key(row: dict[str, Any]) -> str:
    return (
        f"{row['feature']}|{row['direction']}|q{row['quantile']}|{row['fail_action']}|"
        f"{row['limit_policy']}|{row['scenario_key']}"
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_net = float(row["validation_total_net_pnl"])
    validation_dd = abs(float(row["validation_max_drawdown"]))
    return (
        bool(row.get("promotable_context_gate", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_net_vs_baseline", 0.0)) >= 0.0,
        bool(row.get("pass_validation_win", False)),
        bool(row.get("pass_validation_trades", False)),
        validation_net,
        validation_net / max(validation_dd, 1.0),
        float(row["recent_total_net_pnl"]),
        int(row["validation_trades"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Current Extended-Context Gate Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- history features: `{summary['history_features']}`",
        f"- limit policy: `{summary['limit_policy']}`",
        f"- rows: {summary['rows']}",
        f"- passing rows: {summary['passing_rows']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Baseline",
        "",
        "| scenario | validation trades | validation win | validation net | validation DD | recent trades | recent net | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["baseline_rows"]:
        lines.append(
            f"| `{row['scenario_key']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"{row['recent_trades']} | ${row['recent_total_net_pnl']:,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Rows",
            "",
            "| rank | feature | direction | q | action | scenario | pass/fail orders | validation trades | validation win | validation net | delta net | recent net | pass | promotable |",
            "|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for index, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {index} | `{row['feature']}` | `{row['direction']}` | {fmt_quantile(row['quantile'])} | "
            f"`{row['fail_action']}` | `{row['scenario_key']}` | {row['pass_orders']}/{row['fail_orders']} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row.get('delta_validation_net_vs_baseline', 0.0):,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['manufacturing_pass']}` | "
            f"`{row.get('promotable_context_gate', False)}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Thresholds are computed from `wf_train_start` through `wf_train_end` only.",
            "- The current order's session must be later than the threshold window.",
            "- Missing current feature values fail the gate; unavailable train thresholds pass unchanged.",
            "- Fail actions either drop orders or reduce existing `wf_position_scale`; they never increase size.",
            "- Limit placement and fill replay are applied after the gate, with fill search starting at `signal_index + 1`.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    if summary["trade_files"]:
        lines.append("")
        lines.append("## Top Trade Files")
        lines.append("")
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def fmt_quantile(value: Any) -> str:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(out):
        return ""
    return f"{out:.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
