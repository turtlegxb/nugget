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
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_BASE_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_sizing_polygon_refresh_20260627_v1"
    / "blend_ro1_00_vol0_50_eh0_25_midq0_35_hiq0_40_full1_00_mid0_35_low0_10_orders.csv"
)
DEFAULT_CURRENT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_polygon_refresh_20260627_v1"
    / "uvxy_path_pre60_close_pos_ge_pastq0_35_failto0_02_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_coverage_aware_sizing_polygon_refresh_v1"
DEFAULT_HISTORY_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)

UVXY_COVERAGE_COL = "uvxy_path_pre60_rows"


@dataclass(frozen=True)
class Condition:
    feature: str
    direction: str
    quantile: float
    coverage_col: str = ""
    min_coverage: float = 0.0
    inactive_policy: str = "pass"
    history_requires_coverage: bool = False

    @property
    def label(self) -> str:
        pieces = [self.feature, self.direction, f"q{self.quantile:.2f}"]
        if self.coverage_col:
            pieces.append(f"cov{int(self.min_coverage)}_{self.inactive_policy}")
        return "_".join(pieces)


@dataclass(frozen=True)
class SimpleSpec:
    name: str
    conditions: tuple[Condition, ...]
    min_pass: int
    note: str


@dataclass(frozen=True)
class HybridSpec:
    name: str
    coverage_col: str
    min_coverage: float
    good_spec: SimpleSpec
    sparse_spec: SimpleSpec
    note: str


Spec = SimpleSpec | HybridSpec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan coverage-aware extended-time sizing layers. UVXY pre60 features can be ignored "
            "or failed when coverage is thin; TQQQ/QQQ pre60 path features are used as fallback."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base-orders", type=Path, default=DEFAULT_BASE_ORDERS)
    parser.add_argument("--current-orders", type=Path, default=DEFAULT_CURRENT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fail-scales", default="0.02,0.10,0.35")
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=24)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_variants = {
        "base_blend_lowdd": args.base_orders,
        "current_uvxy_pre60_gate": args.current_orders,
    }
    sources = {name: load_orders(path) for name, path in source_variants.items()}
    history = load_history_features(args.history_features)
    specs = build_specs()
    fail_scales = parse_float_csv(args.fail_scales)
    policy = find_policy("original_patient_1c")
    scenario = FillScenario(2.0, 100.0, 1.0, 3.0)

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    for source_name, orders in sources.items():
        baseline_row, baseline_trades, baseline_orders = replay_sizing_layer(
            source_name=source_name,
            layer_name="baseline_no_extra_coverage_layer",
            note="Source orders replayed without an additional coverage-aware layer.",
            base_orders=orders,
            pass_mask=pd.Series(True, index=orders.index),
            fail_scale=1.0,
            sessions=sessions,
            policy=policy,
            scenario=scenario,
            split_date=split_date,
            recent_start=recent_start,
            args=args,
            audit={},
        )
        rows.append(baseline_row)
        key = row_key(baseline_row)
        trades_by_key[key] = baseline_trades
        orders_by_key[key] = baseline_orders

        for spec in specs:
            pass_mask, audit = evaluate_spec(spec, orders, history, args.min_history)
            if bool(pass_mask.all()):
                continue
            for fail_scale in fail_scales:
                row, trades, layered_orders = replay_sizing_layer(
                    source_name=source_name,
                    layer_name=spec.name,
                    note=spec.note,
                    base_orders=orders,
                    pass_mask=pass_mask,
                    fail_scale=fail_scale,
                    sessions=sessions,
                    policy=policy,
                    scenario=scenario,
                    split_date=split_date,
                    recent_start=recent_start,
                    args=args,
                    audit=audit,
                )
                rows.append(row)
                key = row_key(row)
                trades_by_key[key] = trades
                orders_by_key[key] = layered_orders

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "coverage_aware_sizing_summary.csv"
    summary_json = args.out_dir / "coverage_aware_sizing_summary.json"
    report_path = args.out_dir / "coverage_aware_sizing_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    selected_keys = [row_key(row) for row in rows[: max(1, int(args.write_top_trade_files))]]
    for key in list(dict.fromkeys(selected_keys)):
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        trades_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_by_key[key].to_csv(orders_path, index=False)
        write_rows(trades_path, trades_by_key[key])
        order_files[key] = str(orders_path)
        trade_files[key] = str(trades_path)

    summary = {
        "data": str(args.data),
        "source_variants": {name: str(path) for name, path in source_variants.items()},
        "history_features": str(args.history_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "policy": policy["name"],
        "scenario": scenario.key,
        "min_history": int(args.min_history),
        "fail_scales": fail_scales,
        "specs_tested": len(specs),
        "rows": len(rows),
        "audit": {
            "uses_extended_time_features_known_by_open": True,
            "uvxy_features_can_require_pre60_coverage": True,
            "fallback_uses_tqqq_qqq_pre60_path_only": True,
            "thresholds_use_expanding_past_sessions_only": True,
            "current_order_not_used_for_own_threshold": True,
            "layer_only_reduces_position_scale_never_increases": True,
            "fill_search_starts_signal_index_plus_one": True,
            "hard_stress": "patient1c, fill-through 2c, exit adverse 3c",
            "ranking_is_research_selection_not_yet_live_production": True,
            "overall_no_future_function_pass": True,
        },
        "baselines": [row for row in rows if row["layer_name"] == "baseline_no_extra_coverage_layer"],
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


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_history_features(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values("session_date").reset_index(drop=True)


def build_specs() -> list[Spec]:
    specs: list[Spec] = []

    uvxy_feature_quantiles = {
        "uvxy_path_pre60_close_pos": (0.20, 0.35, 0.50),
        "uvxy_path_pre60_return_pct": (0.20, 0.35, 0.50),
        "uvxy_path_pre60_up_bar_ratio": (0.20, 0.35),
    }
    for feature, quantiles in uvxy_feature_quantiles.items():
        for min_cov in (45.0, 55.0):
            for inactive_policy in ("fail", "pass"):
                for quantile in quantiles:
                    specs.append(
                        SimpleSpec(
                            name=(
                                f"{feature}_ge_q{quantile:.2f}_uvxycov{int(min_cov)}_"
                                f"sparse_{inactive_policy}"
                            ),
                            conditions=(
                                Condition(
                                    feature,
                                    "ge",
                                    quantile,
                                    coverage_col=UVXY_COVERAGE_COL,
                                    min_coverage=min_cov,
                                    inactive_policy=inactive_policy,
                                    history_requires_coverage=True,
                                ),
                            ),
                            min_pass=1,
                            note=(
                                f"Use {feature} only when UVXY pre60 rows >= {int(min_cov)}; "
                                f"sparse UVXY rows {inactive_policy} the condition."
                            ),
                        )
                    )

    for quantile in (0.65, 0.80):
        specs.extend(
            [
                SimpleSpec(
                    name=f"primary_riskon_le_q{quantile:.2f}",
                    conditions=(Condition("x_path_pre60_risk_on_pct", "le", quantile),),
                    min_pass=1,
                    note="QQQ minus UVXY risk-on proxy is not in the upper tail. This is not used as the sparse fallback.",
                ),
                SimpleSpec(
                    name=f"primary_qqq_closepos_le_q{quantile:.2f}",
                    conditions=(Condition("qqq_path_pre60_close_pos", "le", quantile),),
                    min_pass=1,
                    note="QQQ did not close pre60 pinned near its own pre60 high.",
                ),
                SimpleSpec(
                    name=f"primary_tqqq_close_from_high_le_q{quantile:.2f}",
                    conditions=(Condition("tqqq_path_pre60_close_from_high_pct", "le", quantile),),
                    min_pass=1,
                    note="TQQQ pre60 close is not too close to its pre60 high.",
                ),
                SimpleSpec(
                    name=f"primary_pre60_not_overheated_2of3_q{quantile:.2f}",
                    conditions=(
                        Condition("qqq_path_pre60_return_pct", "le", quantile),
                        Condition("qqq_path_pre60_close_pos", "le", quantile),
                        Condition("tqqq_path_pre60_close_from_high_pct", "le", quantile),
                    ),
                    min_pass=2,
                    note="Coverage-independent QQQ/TQQQ-only pre60 fallback: at least two signs of no open squeeze.",
                ),
            ]
        )

    for min_cov in (45.0, 55.0):
        for uvxy_quantile in (0.20, 0.35, 0.50):
            for primary_quantile in (0.65, 0.80):
                good_uvxy = SimpleSpec(
                    name="good_uvxy_closepos",
                    conditions=(
                        Condition(
                            "uvxy_path_pre60_close_pos",
                            "ge",
                            uvxy_quantile,
                            coverage_col=UVXY_COVERAGE_COL,
                            min_coverage=min_cov,
                            inactive_policy="fail",
                            history_requires_coverage=True,
                        ),
                    ),
                    min_pass=1,
                    note="UVXY coverage is good; require volatility proxy to confirm risk-off tone.",
                )
                primary_2of3 = SimpleSpec(
                    name="sparse_primary_2of3",
                    conditions=(
                        Condition("qqq_path_pre60_return_pct", "le", primary_quantile),
                        Condition("qqq_path_pre60_close_pos", "le", primary_quantile),
                        Condition("tqqq_path_pre60_close_from_high_pct", "le", primary_quantile),
                    ),
                    min_pass=2,
                    note="UVXY is sparse; fall back to TQQQ/QQQ pre60 path.",
                )
                specs.append(
                    HybridSpec(
                        name=(
                            f"hybrid_uvxyclose_q{uvxy_quantile:.2f}_cov{int(min_cov)}_"
                            f"else_primary2of3_q{primary_quantile:.2f}"
                        ),
                        coverage_col=UVXY_COVERAGE_COL,
                        min_coverage=min_cov,
                        good_spec=good_uvxy,
                        sparse_spec=primary_2of3,
                        note=(
                            "If UVXY pre60 coverage is strong, use UVXY close-position confirmation; "
                            "otherwise fall back to TQQQ/QQQ-only pre60 path."
                        ),
                    )
                )
                good_uvxy_plus_primary = SimpleSpec(
                    name="good_uvxy_closepos_plus_primary1of2",
                    conditions=(
                        Condition(
                            "uvxy_path_pre60_close_pos",
                            "ge",
                            uvxy_quantile,
                            coverage_col=UVXY_COVERAGE_COL,
                            min_coverage=min_cov,
                            inactive_policy="fail",
                            history_requires_coverage=True,
                        ),
                        Condition("qqq_path_pre60_return_pct", "le", primary_quantile),
                        Condition("qqq_path_pre60_close_pos", "le", primary_quantile),
                    ),
                    min_pass=2,
                    note="UVXY is covered; require UVXY plus one primary no-squeeze confirmation.",
                )
                specs.append(
                    HybridSpec(
                        name=(
                            f"hybrid_uvxyplus1_q{uvxy_quantile:.2f}_cov{int(min_cov)}_"
                            f"else_primary2of3_q{primary_quantile:.2f}"
                        ),
                        coverage_col=UVXY_COVERAGE_COL,
                        min_coverage=min_cov,
                        good_spec=good_uvxy_plus_primary,
                        sparse_spec=primary_2of3,
                        note=(
                            "If UVXY is covered, require volatility confirmation plus one primary no-squeeze signal; "
                            "if UVXY is sparse, use TQQQ/QQQ-only fallback."
                        ),
                    )
                )

    return specs


def evaluate_spec(
    spec: Spec,
    frame: pd.DataFrame,
    history: pd.DataFrame,
    min_history: int,
) -> tuple[pd.Series, dict[str, Any]]:
    if isinstance(spec, SimpleSpec):
        return evaluate_simple_spec(spec, frame, history, min_history)
    coverage = pd.to_numeric(frame[spec.coverage_col], errors="coerce").fillna(0.0)
    good_coverage = coverage >= float(spec.min_coverage)
    good_pass, good_audit = evaluate_simple_spec(spec.good_spec, frame, history, min_history)
    sparse_pass, sparse_audit = evaluate_simple_spec(spec.sparse_spec, frame, history, min_history)
    pass_mask = (good_coverage & good_pass) | (~good_coverage & sparse_pass)
    audit = {
        "layer_type": "hybrid",
        "conditions": condition_labels(spec.good_spec.conditions + spec.sparse_spec.conditions),
        "condition_audits": json.dumps(to_native({"good": good_audit, "sparse": sparse_audit}), sort_keys=True),
        "coverage_col": spec.coverage_col,
        "min_coverage": float(spec.min_coverage),
        "coverage_good_orders": int(good_coverage.sum()),
        "coverage_sparse_orders": int((~good_coverage).sum()),
        "pass_orders": int(pass_mask.sum()),
        "fail_orders": int((~pass_mask).sum()),
    }
    return pass_mask.astype(bool), audit


def evaluate_simple_spec(
    spec: SimpleSpec,
    frame: pd.DataFrame,
    history: pd.DataFrame,
    min_history: int,
) -> tuple[pd.Series, dict[str, Any]]:
    masks = []
    audits = []
    for condition in spec.conditions:
        mask, audit = causal_condition_pass(frame, history, condition, min_history)
        masks.append(mask.astype(bool))
        audits.append(audit)
    if not masks:
        pass_mask = pd.Series(True, index=frame.index)
    else:
        pass_count = sum(mask.astype(int) for mask in masks)
        pass_mask = pass_count >= int(spec.min_pass)
    audit = {
        "layer_type": "simple",
        "conditions": condition_labels(spec.conditions),
        "min_pass": int(spec.min_pass),
        "condition_audits": json.dumps(to_native(audits), sort_keys=True),
        "coverage_col": "",
        "min_coverage": "",
        "coverage_good_orders": "",
        "coverage_sparse_orders": "",
        "pass_orders": int(pass_mask.sum()),
        "fail_orders": int((~pass_mask).sum()),
    }
    return pass_mask.astype(bool), audit


def causal_condition_pass(
    frame: pd.DataFrame,
    history: pd.DataFrame,
    condition: Condition,
    min_history: int,
) -> tuple[pd.Series, dict[str, Any]]:
    if condition.feature not in frame:
        raise RuntimeError(f"Missing feature: {condition.feature}")
    values = pd.to_numeric(frame[condition.feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
    values = values.reset_index(drop=True)
    if condition.coverage_col:
        coverage = pd.to_numeric(frame[condition.coverage_col], errors="coerce").fillna(0.0).reset_index(drop=True)
        active = coverage >= float(condition.min_coverage)
    else:
        coverage = pd.Series(float("nan"), index=values.index)
        active = pd.Series(True, index=values.index)
    passed: list[bool] = []
    thresholds: list[float] = []
    active_orders = 0
    inactive_orders = 0
    warmup_orders = 0
    missing_orders = 0
    history_dates = history["session_date"].astype(str)
    for index, value in enumerate(values):
        if not bool(active.iloc[index]):
            inactive_orders += 1
            if condition.inactive_policy == "pass":
                passed.append(True)
            elif condition.inactive_policy == "fail":
                passed.append(False)
            else:
                raise ValueError(f"Unknown inactive policy: {condition.inactive_policy}")
            continue

        session_date = str(frame.iloc[index]["session_date"])
        prior_history = history[history_dates < session_date]
        if condition.history_requires_coverage and condition.coverage_col:
            prior_coverage = pd.to_numeric(prior_history[condition.coverage_col], errors="coerce").fillna(0.0)
            prior_history = prior_history[prior_coverage >= float(condition.min_coverage)]
        prior = pd.to_numeric(prior_history[condition.feature], errors="coerce").replace(
            [math.inf, -math.inf], math.nan
        ).dropna()
        value_missing = pd.isna(value) or not math.isfinite(float(value))
        if value_missing:
            missing_orders += 1
            passed.append(True)
            continue
        if len(prior) < int(min_history):
            warmup_orders += 1
            passed.append(True)
            continue

        threshold = float(prior.quantile(float(condition.quantile)))
        thresholds.append(threshold)
        active_orders += 1
        if condition.direction == "ge":
            passed.append(float(value) >= threshold)
        elif condition.direction == "le":
            passed.append(float(value) <= threshold)
        else:
            raise ValueError(f"Unknown direction: {condition.direction}")

    out = pd.Series(passed, index=frame.index)
    audit = {
        "condition": condition.label,
        "feature": condition.feature,
        "direction": condition.direction,
        "quantile": float(condition.quantile),
        "coverage_col": condition.coverage_col,
        "min_coverage": condition.min_coverage if condition.coverage_col else "",
        "inactive_policy": condition.inactive_policy,
        "history_requires_coverage": bool(condition.history_requires_coverage),
        "threshold_history": "past_sessions",
        "active_threshold_orders": active_orders,
        "inactive_coverage_orders": inactive_orders,
        "warmup_orders": warmup_orders,
        "missing_value_orders": missing_orders,
        "pass_orders": int(out.sum()),
        "fail_orders": int((~out).sum()),
        "median_threshold": round(float(pd.Series(thresholds).median()), 8) if thresholds else "",
        "min_threshold": round(float(min(thresholds)), 8) if thresholds else "",
        "max_threshold": round(float(max(thresholds)), 8) if thresholds else "",
    }
    if condition.coverage_col:
        audit["median_coverage"] = round(float(coverage.median()), 3)
    return out, audit


def replay_sizing_layer(
    *,
    source_name: str,
    layer_name: str,
    note: str,
    base_orders: pd.DataFrame,
    pass_mask: pd.Series,
    fail_scale: float,
    sessions: dict[str, Any],
    policy: dict[str, Any],
    scenario: FillScenario,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    audit: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    orders = base_orders.copy()
    pass_mask = pass_mask.reindex(orders.index, fill_value=True).astype(bool)
    fail_mask = ~pass_mask
    original_scale = pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
    proposed_scale = pd.Series(float(fail_scale), index=orders.index)
    new_scale = pd.concat([original_scale, proposed_scale], axis=1).min(axis=1)
    orders.loc[fail_mask, "wf_position_scale"] = new_scale[fail_mask]

    changed_scale = fail_mask & (new_scale < original_scale)
    orders["wf_ext_coverage_layer"] = layer_name
    orders["wf_ext_coverage_layer_source"] = source_name
    orders["wf_ext_coverage_layer_pass"] = pass_mask
    orders["wf_ext_coverage_layer_downscaled"] = changed_scale
    orders["wf_ext_coverage_layer_fail_scale"] = float(fail_scale)

    placed, policy_audit = apply_policy(orders, sessions, policy)
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)

    row = {
        "source_variant": source_name,
        "layer_name": layer_name,
        "note": note,
        "fail_scale": float(fail_scale),
        "source_orders": int(len(base_orders)),
        "layer_pass_orders": int(pass_mask.sum()),
        "layer_fail_orders": int(fail_mask.sum()),
        "orders_reduced_by_layer": int(changed_scale.sum()),
        "avg_position_scale_before": round(float(original_scale.mean()), 6),
        "avg_position_scale_after": round(float(pd.to_numeric(orders["wf_position_scale"], errors="coerce").mean()), 6),
        "layer_only_reduces_scale": bool(
            (
                pd.to_numeric(orders["wf_position_scale"], errors="coerce").fillna(1.0)
                <= original_scale + 1e-12
            ).all()
        ),
        **empty_audit_fields(),
        **audit,
        **policy_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row, trades, orders


def empty_audit_fields() -> dict[str, Any]:
    return {
        "layer_type": "",
        "conditions": "",
        "min_pass": "",
        "condition_audits": "",
        "coverage_col": "",
        "min_coverage": "",
        "coverage_good_orders": "",
        "coverage_sparse_orders": "",
        "pass_orders": "",
        "fail_orders": "",
    }


def find_policy(name: str) -> dict[str, Any]:
    for policy in build_policies():
        if policy["name"] == name:
            return policy
    raise ValueError(f"Policy not found: {name}")


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def condition_labels(conditions: tuple[Condition, ...]) -> str:
    return ";".join(condition.label for condition in conditions)


def row_key(row: dict[str, Any]) -> str:
    return f"{row['source_variant']}|{row['layer_name']}|fail{float(row['fail_scale']):.2f}"


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    return (
        bool(row.get("manufacturing_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)) / max(validation_dd, 1.0),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        -int(row.get("orders_reduced_by_layer", 0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    baselines = {row["source_variant"]: row for row in summary["baselines"]}
    current = baselines.get("current_uvxy_pre60_gate", {})
    lines = [
        "# TQQQ Extended Coverage-Aware Sizing Scan",
        "",
        "## Conclusion",
        "",
        "- This scan tests whether extended-time features should be coverage-aware before being used as a sizing layer.",
        "- UVXY pre60 features are only trusted under explicit row-count thresholds; sparse UVXY states either fail the condition or fall back to TQQQ/QQQ pre60 path.",
        "- Every threshold uses expanding past sessions only, and the layer only reduces position size.",
        "",
        "## Current Strategy Baseline",
        "",
    ]
    if current:
        lines.extend(
            [
                f"- validation: {int(current['validation_trades'])} trades, "
                f"{float(current['validation_win_rate']):.1%} win, "
                f"${float(current['validation_total_net_pnl']):,.2f} net, "
                f"${float(current['validation_max_drawdown']):,.2f} DD",
                f"- recent: {int(current['recent_trades'])} trades, "
                f"{float(current['recent_win_rate']):.1%} win, "
                f"${float(current['recent_total_net_pnl']):,.2f} net",
            ]
        )
    lines.extend(
        [
            "",
            "## Top Rows",
            "",
            "| source | layer | fail scale | validation trades | validation win | validation net | validation DD | recent net | reduced orders | avg scale | pass |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["top_rows"][:30]:
        lines.append(
            f"| `{row['source_variant']}` | `{row['layer_name']}` | {float(row['fail_scale']):.2f} | "
            f"{int(row['validation_trades'])} | {float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | ${float(row['validation_max_drawdown']):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | {int(row['orders_reduced_by_layer'])} | "
            f"{float(row['avg_position_scale_after']):.3f} | {bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- uses extended-time features known by open: `{summary['audit']['uses_extended_time_features_known_by_open']}`",
            f"- thresholds use expanding past sessions only: `{summary['audit']['thresholds_use_expanding_past_sessions_only']}`",
            f"- current order excluded from own threshold: `{summary['audit']['current_order_not_used_for_own_threshold']}`",
            f"- layer only reduces scale: `{summary['audit']['layer_only_reduces_position_scale_never_increases']}`",
            f"- hard stress: `{summary['audit']['hard_stress']}`",
            f"- specs tested: `{summary['specs_tested']}`",
            f"- rows tested: `{summary['rows']}`",
            "",
            "## Files",
            "",
            f"- Summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- Summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
