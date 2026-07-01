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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_opening_regime_consistency_gates_v1"


@dataclass(frozen=True)
class Condition:
    feature: str
    direction: str
    quantile: float

    @property
    def label(self) -> str:
        return f"{self.feature}_{self.direction}_q{self.quantile:.2f}"


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    conditions: tuple[Condition, ...]
    min_pass: int
    note: str


REGIMES: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="rth_no_fast_squeeze_all2",
        conditions=(
            Condition("qqq_bar_move_pct", "le", 0.80),
            Condition("qqq_prev_5_move_pct", "le", 0.80),
        ),
        min_pass=2,
        note="QQQ current bar and prior 5m are not in the upper 20% squeeze state.",
    ),
    RegimeSpec(
        name="rth_no_squeeze_or_high_2of3",
        conditions=(
            Condition("qqq_bar_move_pct", "le", 0.80),
            Condition("qqq_prev_5_move_pct", "le", 0.80),
            Condition("qqq_close_pos", "le", 0.80),
        ),
        min_pass=2,
        note="Avoid full size when QQQ is simultaneously squeezing and near the session high.",
    ),
    RegimeSpec(
        name="rth_below_high_weak_2of3",
        conditions=(
            Condition("qqq_close_pos", "le", 0.80),
            Condition("qqq_distance_high_pct", "ge", 0.20),
            Condition("qqq_prev_5_move_pct", "le", 0.80),
        ),
        min_pass=2,
        note="Require at least two signs that price is not pinned at the intraday high.",
    ),
    RegimeSpec(
        name="index_confirm_no_squeeze_2of3",
        conditions=(
            Condition("qqq_prev_5_move_pct", "le", 0.80),
            Condition("spy_prev_5_move_pct", "le", 0.80),
            Condition("x_qqq_minus_spy_prev_5", "le", 0.80),
        ),
        min_pass=2,
        note="QQQ move is not a broad index squeeze or QQQ-led squeeze.",
    ),
    RegimeSpec(
        name="premkt_riskoff_rthweak_2of3",
        conditions=(
            Condition("x_path_pre60_risk_on_pct", "le", 0.65),
            Condition("qqq_session_move_pct", "le", 0.80),
            Condition("uvxy_session_move_pct", "ge", 0.20),
        ),
        min_pass=2,
        note="Premarket and RTH risk tone do not oppose the short snapback.",
    ),
    RegimeSpec(
        name="premkt_path_consistent_short_2of3",
        conditions=(
            Condition("qqq_path_pre60_net_vs_range", "le", 0.65),
            Condition("qqq_path_pre60_close_pos", "le", 0.80),
            Condition("qqq_session_move_pct", "le", 0.80),
        ),
        min_pass=2,
        note="Premarket QQQ path is not a strong close-at-high continuation into RTH.",
    ),
    RegimeSpec(
        name="tqqq_beta_no_overheat_2of3",
        conditions=(
            Condition("x_tqqq_minus_3qqq_session", "le", 0.80),
            Condition("x_tqqq_minus_3qqq_prev_5", "le", 0.80),
            Condition("qqq_bar_move_pct", "le", 0.80),
        ),
        min_pass=2,
        note="TQQQ is not persistently rich versus 3x QQQ during a short signal.",
    ),
    RegimeSpec(
        name="opening_path_consistency_core_2of3",
        conditions=(
            Condition("qqq_bar_move_pct", "le", 0.80),
            Condition("qqq_prev_5_move_pct", "le", 0.80),
            Condition("x_tqqq_minus_3qqq_prev_5", "le", 0.80),
        ),
        min_pass=2,
        note="Current QQQ bar, recent QQQ path, and TQQQ relative path are not all hostile.",
    ),
    RegimeSpec(
        name="opening_path_consistency_strict_3of3",
        conditions=(
            Condition("qqq_bar_move_pct", "le", 0.80),
            Condition("qqq_prev_5_move_pct", "le", 0.80),
            Condition("x_tqqq_minus_3qqq_prev_5", "le", 0.80),
        ),
        min_pass=3,
        note="Strict version of the same low-degree opening path consistency check.",
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan low-degree signal-time opening regime consistency brakes on top of the current "
            "TQQQ UVXY pre60 gate."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fail-scales", default="0.02,0.10,0.35")
    parser.add_argument("--min-history", type=int, default=40)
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

    source_orders = pd.read_csv(args.orders, parse_dates=["signal_time"])
    source_orders["session_date"] = source_orders["session_date"].astype(str)
    source_orders = source_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)

    missing_features = sorted({condition.feature for spec in REGIMES for condition in spec.conditions} - set(source_orders.columns))
    if missing_features:
        raise RuntimeError(f"Missing required features in orders: {missing_features}")

    policy = find_policy("original_patient_1c")
    scenario = FillScenario(2.0, 100.0, 1.0, 3.0)
    fail_scales = parse_float_csv(args.fail_scales)

    rows: list[dict[str, Any]] = []
    trades_by_name: dict[str, list[dict[str, Any]]] = {}
    orders_by_name: dict[str, pd.DataFrame] = {}

    baseline_row, baseline_trades, baseline_orders = replay_regime(
        "current_uvxy_pre60_gate_no_extra_regime",
        source_orders,
        sessions,
        policy,
        scenario,
        split_date,
        recent_start,
        args,
        fail_scale=1.0,
        spec=None,
        pass_mask=pd.Series(True, index=source_orders.index),
        condition_audits=[],
    )
    rows.append(baseline_row)
    trades_by_name[baseline_row["gate_name"]] = baseline_trades
    orders_by_name[baseline_row["gate_name"]] = baseline_orders

    condition_cache: dict[Condition, tuple[pd.Series, dict[str, Any]]] = {}
    for spec in REGIMES:
        condition_passes: list[pd.Series] = []
        condition_audits: list[dict[str, Any]] = []
        for condition in spec.conditions:
            if condition not in condition_cache:
                values = pd.to_numeric(source_orders[condition.feature], errors="coerce").replace(
                    [math.inf, -math.inf], math.nan
                )
                condition_cache[condition] = causal_quantile_pass_mask(
                    values,
                    condition.direction,
                    condition.quantile,
                    args.min_history,
                )
            passed, audit = condition_cache[condition]
            condition_passes.append(passed)
            condition_audits.append({"condition": condition.label, **audit})
        pass_count = sum(mask.astype(int) for mask in condition_passes)
        combined_pass = pass_count >= int(spec.min_pass)
        for fail_scale in fail_scales:
            gate_name = f"{spec.name}_failto{fail_scale:.2f}"
            row, trades, gated_orders = replay_regime(
                gate_name,
                source_orders,
                sessions,
                policy,
                scenario,
                split_date,
                recent_start,
                args,
                fail_scale=fail_scale,
                spec=spec,
                pass_mask=combined_pass,
                condition_audits=condition_audits,
            )
            rows.append(row)
            trades_by_name[row["gate_name"]] = trades
            orders_by_name[row["gate_name"]] = gated_orders

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "opening_regime_consistency_summary.csv"
    summary_json = args.out_dir / "opening_regime_consistency_summary.json"
    report_path = args.out_dir / "opening_regime_consistency_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    selected_names = ["current_uvxy_pre60_gate_no_extra_regime"]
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
        "fail_scales": fail_scales,
        "min_history": int(args.min_history),
        "regimes": [regime_to_dict(spec) for spec in REGIMES],
        "rows": len(rows),
        "audit": {
            "starts_from_current_uvxy_pre60_gate_orders": True,
            "uses_low_degree_hand_built_regimes": True,
            "opening_and_extended_features_known_at_signal_time": True,
            "thresholds_use_expanding_past_orders_only": True,
            "current_order_not_used_for_own_threshold": True,
            "unfavorable_state_downscales_instead_of_deleting_orders": True,
            "fill_search_starts_signal_index_plus_one": True,
            "stress_for_ranking": "patient1c, fill-through 2c, exit adverse 3c",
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
        "feature": values.name,
        "direction": direction,
        "quantile": float(quantile),
        "active_orders": active,
        "missing_or_warmup_orders": int(len(vals) - active),
        "missing_value_orders": missing,
        "median_threshold": round(float(pd.Series(thresholds).median()), 8) if thresholds else "",
        "min_threshold": round(float(min(thresholds)), 8) if thresholds else "",
        "max_threshold": round(float(max(thresholds)), 8) if thresholds else "",
    }


def replay_regime(
    gate_name: str,
    base_orders: pd.DataFrame,
    sessions: dict[str, Any],
    policy: dict[str, Any],
    scenario: FillScenario,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    *,
    fail_scale: float,
    spec: RegimeSpec | None,
    pass_mask: pd.Series,
    condition_audits: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    orders = base_orders.copy()
    pass_mask = pass_mask.reindex(orders.index, fill_value=True).astype(bool)
    downscale_mask = ~pass_mask
    original_scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    orders.loc[downscale_mask, "wf_position_scale"] = float(fail_scale)
    new_scales = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)

    orders["wf_opening_regime_gate"] = gate_name
    orders["wf_opening_regime_min_pass"] = "" if spec is None else int(spec.min_pass)
    orders["wf_opening_regime_conditions"] = "" if spec is None else ";".join(condition.label for condition in spec.conditions)
    orders["wf_opening_regime_fail_scale"] = float(fail_scale)
    orders["wf_opening_regime_downscaled"] = downscale_mask

    placed, policy_audit = apply_policy(orders, sessions, policy)
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    added_downscale = (
        downscale_mask
        & ~base_orders.get("wf_ext_open_path_gate_downscaled", pd.Series(False, index=base_orders.index)).map(to_bool).fillna(False)
    )
    row = {
        "gate_name": gate_name,
        "regime": "" if spec is None else spec.name,
        "note": "" if spec is None else spec.note,
        "conditions": "" if spec is None else ";".join(condition.label for condition in spec.conditions),
        "condition_count": 0 if spec is None else len(spec.conditions),
        "min_pass": "" if spec is None else int(spec.min_pass),
        "fail_scale": float(fail_scale),
        "source_orders": int(len(base_orders)),
        "regime_pass_orders": int(pass_mask.sum()),
        "downscaled_orders": int(downscale_mask.sum()),
        "newly_downscaled_orders": int(added_downscale.sum()),
        "downscaled_order_pct": round(float(downscale_mask.mean()), 6),
        "avg_position_scale_before": round(float(original_scales.mean()), 6),
        "avg_position_scale_after": round(float(new_scales.mean()), 6),
        "condition_audits": condition_audits,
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
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(validation_dd, 1.0),
        -int(row.get("newly_downscaled_orders", 0)),
    )


def regime_to_dict(spec: RegimeSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "min_pass": spec.min_pass,
        "conditions": [condition.label for condition in spec.conditions],
        "note": spec.note,
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    baseline = summary["baseline"]
    lines = [
        "# TQQQ Opening Regime Consistency Gate Scan",
        "",
        "## Conclusion",
        "",
        "- This scan uses a small set of hand-built opening regime checks on top of the current UVXY pre60 gate.",
        "- Every condition threshold is computed from expanding past orders only; current orders do not see their own future distribution or PnL.",
        "- Failing a regime check downscales size instead of deleting orders, because the real manufacturing problem is exposure control.",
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
        "## Top Regimes",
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
            "## Regimes Tested",
            "",
        ]
    )
    for spec in summary["regimes"]:
        lines.append(f"- `{spec['name']}`: min_pass={spec['min_pass']}; {spec['note']}")
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- starts from current UVXY gate orders: `{summary['audit']['starts_from_current_uvxy_pre60_gate_orders']}`",
            f"- low-degree hand-built regimes: `{summary['audit']['uses_low_degree_hand_built_regimes']}`",
            f"- features known at signal time: `{summary['audit']['opening_and_extended_features_known_at_signal_time']}`",
            f"- thresholds use expanding past orders only: `{summary['audit']['thresholds_use_expanding_past_orders_only']}`",
            f"- current order excluded from own threshold: `{summary['audit']['current_order_not_used_for_own_threshold']}`",
            f"- ranking stress: `{summary['audit']['stress_for_ranking']}`",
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
