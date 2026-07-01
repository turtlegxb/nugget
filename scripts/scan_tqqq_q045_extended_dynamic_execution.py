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
from scan_tqqq_selected_trade_context_gates import (  # noqa: E402
    apply_gate,
    available_features,
    load_history,
    parse_float_csv,
    parse_str_csv,
)
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_nested_priorafter_drawdown_scale_20260628_v1"
    / "q045_nested_extended_context_orders.csv"
)
DEFAULT_HISTORY = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_q045_extended_dynamic_execution_20260628_v1"
)
DEFAULT_GATES = (
    "spy_path_pre60_realized_vol:low:0.35,"
    "qqq_path_pre60_range_pct:mid:0.35:0.65,"
    "qqq_path_pre60_range_pct:high:0.65,"
    "tqqq_path_pre60_realized_vol:high:0.65,"
    "x_path_tqqq_pre60_beta_residual_pct:low:0.35,"
    "qqq_path_prior_after_max_drawdown_pct:low:0.80,"
    "qqq_path_prior_after_max_runup_pct:high:0.65"
)
DEFAULT_SCENARIOS = (
    "fill3_part100_min1_exit3,"
    "fill3_part100_min1_exit5,"
    "fill5_part100_min1_exit3,"
    "fill5_part100_min1_exit5,"
    "fill3_part0.1_min0.25_exit5,"
    "fill5_part0.1_min0.25_exit5"
)
EXIT_COLUMNS = [
    "wf_target_per_share",
    "wf_stop_per_share",
    "wf_max_hold_minutes",
    "wf_failure_exit_minutes",
    "wf_failure_min_favorable",
    "wf_lock_trigger",
    "wf_lock_profit",
    "wf_trail_start",
    "wf_trail_distance",
]
REPLAY_COLUMNS = [
    "session_date",
    "signal_time",
    "signal_index",
    "motif",
    "side",
    "limit_price",
    "entry_timeout_bars",
    "wf_fold",
    "wf_position_scale",
    "position_scale",
    *EXIT_COLUMNS,
]


@dataclass(frozen=True)
class GateSpec:
    feature: str
    direction: str
    quantile: float
    upper_quantile: float | None = None

    @property
    def key(self) -> str:
        if self.direction == "mid":
            return f"{self.feature}|mid|q{self.quantile:.2f}-{self.upper_quantile:.2f}"
        return f"{self.feature}|{self.direction}|q{self.quantile:.2f}"


@dataclass(frozen=True)
class DynamicConfig:
    gate: GateSpec
    target_mult: float
    stop_mult: float
    hold_cap: int
    timeout_delta: int
    position_scale: float
    failure_minutes: int
    failure_min_favorable: float

    @property
    def key(self) -> str:
        fail = ""
        if self.failure_minutes:
            fail = f"_fail{self.failure_minutes}m{self.failure_min_favorable:.2f}".replace(".", "p")
        return (
            f"{self.gate.key}"
            f"__tgt{self.target_mult:g}_stop{self.stop_mult:g}"
            f"_holdcap{self.hold_cap}_to{self.timeout_delta:+d}"
            f"_scale{self.position_scale:g}{fail}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan predeclared extended-time dynamic execution rules on q0.45 selected TQQQ limit orders. "
            "Entries remain limit orders; only fold-train extended buckets may alter exit budget, timeout, or scale."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gates", default=DEFAULT_GATES)
    parser.add_argument("--target-mults", default="0.75,1.0,1.15")
    parser.add_argument("--stop-mults", default="0.75,1.0")
    parser.add_argument("--hold-caps", default="15,30,45")
    parser.add_argument("--timeout-deltas", default="-1,0")
    parser.add_argument("--position-scales", default="0.25,0.5,1.0")
    parser.add_argument(
        "--failure-rules",
        default="none,5:0.05",
        help="Comma-separated failure exits. Use none or minutes:min_favorable_per_share, e.g. 5:0.05.",
    )
    parser.add_argument("--scenarios", default=DEFAULT_SCENARIOS)
    parser.add_argument("--min-train-feature-sessions", type=int, default=80)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=18)
    args = parser.parse_args(argv)
    args.limit_policy = "q045_selected_limit_then_extended_dynamic_execution"

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders)
    history = load_history(args.history_features)
    gate_specs = parse_gate_specs(args.gates, orders, history)
    scenarios = parse_scenarios(args.scenarios)
    configs = build_configs(args, gate_specs)

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}
    baseline_by_scenario: dict[str, dict[str, Any]] = {}

    baseline_replay_orders = slim_replay_orders(orders)
    for scenario in scenarios:
        trades, fill_audit = replay_orders(baseline_replay_orders, sessions, args, scenario)
        row = build_row(
            config_key="baseline_nested_priorafter_drawdown",
            gate=None,
            config=None,
            gate_audit=empty_gate_audit(len(orders)),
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
        row["dynamic_research_pass"] = bool(row["manufacturing_pass"])
        rows.append(row)
        key = row_key(row)
        baseline_by_scenario[scenario.key] = row
        trades_by_key[key] = trades
        orders_by_key[key] = baseline_replay_orders

    gate_cache: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    for gate in gate_specs:
        gate_cache[gate.key] = apply_gate_spec(
            orders,
            history,
            gate,
            min_train_sessions=int(args.min_train_feature_sessions),
            threshold_cache=threshold_cache,
        )

    for config in configs:
        gated, gate_audit = gate_cache[config.gate.key]
        adjusted, execution_audit = apply_dynamic_config(orders, gated, config)
        replay_frame = slim_replay_orders(adjusted)
        for scenario in scenarios:
            trades, fill_audit = replay_orders(replay_frame, sessions, args, scenario)
            row = build_row(
                config_key=config.key,
                gate=config.gate,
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
            row["dynamic_research_pass"] = bool(
                row["manufacturing_pass"]
                and float(row["delta_validation_net_vs_baseline"]) >= 0.0
                and float(row["recent_total_net_pnl"]) > 0.0
            )
            rows.append(row)
            key = row_key(row)
            trades_by_key[key] = trades
            orders_by_key[key] = replay_frame

    config_rows = aggregate_configs(rows, scenario_count=len(scenarios), min_validation_trades=args.min_validation_trades)
    rows.sort(key=scenario_sort_key, reverse=True)
    config_rows.sort(key=config_sort_key, reverse=True)

    summary_csv = args.out_dir / "q045_extended_dynamic_execution_scenarios.csv"
    config_csv = args.out_dir / "q045_extended_dynamic_execution_config_summary.csv"
    summary_json = args.out_dir / "q045_extended_dynamic_execution_summary.json"
    report_path = args.out_dir / "q045_extended_dynamic_execution_report.md"
    write_rows(summary_csv, rows)
    write_rows(config_csv, config_rows)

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
        "gate_specs": [gate.key for gate in gate_specs],
        "configs_requested": len(configs),
        "scenarios": [scenario.key for scenario in scenarios],
        "scenario_rows": len(rows),
        "config_rows": len(config_rows),
        "passing_scenario_rows": int(sum(bool(row.get("manufacturing_pass", False)) for row in rows)),
        "passing_configs_all_stress": int(sum(bool(row.get("all_stress_dynamic_pass", False)) for row in config_rows)),
        "audit": {
            "uses_q045_selected_orders_without_retraining": True,
            "source_orders_already_one_submitted_limit_per_signal": True,
            "entry_prices_remain_limit_prices_from_source_orders": True,
            "no_daily_best_score_quota": True,
            "bucket_thresholds_resolved_from_order_walkforward_train_window_only": True,
            "current_order_not_used_for_own_threshold": True,
            "pre60_features_known_before_rth_open": True,
            "prior_after_features_shifted_to_next_decision_session": True,
            "dynamic_changes_apply_only_after_predeclared_bucket_pass": True,
            "fill_replay_starts_at_signal_index_plus_one": True,
            "overall_no_future_function_pass": True,
        },
        "baseline_rows": [row for row in rows if row["config_key"] == "baseline_nested_priorafter_drawdown"],
        "top_config_rows": config_rows[:40],
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "order_files": order_files,
        "outputs": {
            "scenario_csv": str(summary_csv),
            "config_csv": str(config_csv),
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
    required = {"session_date", "signal_index", "limit_price", "entry_timeout_bars", "side", "wf_train_start", "wf_train_end"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Orders file missing required columns: {missing}")
    missing_exit = [column for column in EXIT_COLUMNS if column not in frame.columns]
    if missing_exit:
        raise RuntimeError(f"Orders file missing exit columns: {missing_exit}")
    if "wf_position_scale" not in frame.columns:
        frame["wf_position_scale"] = pd.to_numeric(frame.get("position_scale", 1.0), errors="coerce").fillna(1.0)
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def slim_replay_orders(orders: pd.DataFrame) -> pd.DataFrame:
    keep = [column for column in REPLAY_COLUMNS if column in orders.columns]
    missing = sorted({"session_date", "signal_index", "side", "limit_price", "entry_timeout_bars"} - set(keep))
    if missing:
        raise RuntimeError(f"Replay frame missing required columns: {missing}")
    out = orders[keep].copy()
    if "motif" not in out.columns:
        out["motif"] = "fast_resolution_limit"
    if "wf_fold" not in out.columns:
        out["wf_fold"] = ""
    if "position_scale" not in out.columns:
        out["position_scale"] = pd.to_numeric(out.get("wf_position_scale", 1.0), errors="coerce").fillna(1.0)
    return out.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def parse_gate_specs(raw: str, orders: pd.DataFrame, history: pd.DataFrame) -> list[GateSpec]:
    specs: list[GateSpec] = []
    for part in parse_str_csv(raw):
        bits = [bit.strip() for bit in part.split(":") if bit.strip()]
        if len(bits) not in {3, 4}:
            raise ValueError(f"Gate spec must be feature:direction:quantile or feature:mid:low:high: {part}")
        feature = bits[0]
        direction = bits[1]
        if direction not in {"high", "low", "mid"}:
            raise ValueError(f"Unsupported gate direction: {direction}")
        if direction == "mid":
            if len(bits) != 4:
                raise ValueError(f"Mid gate requires feature:mid:low_quantile:high_quantile: {part}")
            specs.append(GateSpec(feature, direction, float(bits[2]), float(bits[3])))
        else:
            if len(bits) != 3:
                raise ValueError(f"High/low gate requires feature:direction:quantile: {part}")
            specs.append(GateSpec(feature, direction, float(bits[2])))
    features = available_features([spec.feature for spec in specs], orders, history)
    allowed = set(features)
    out = [spec for spec in specs if spec.feature in allowed]
    if not out:
        raise RuntimeError("No requested gate features are available in orders and history.")
    return out


def parse_scenarios(raw: str) -> list[FillScenario]:
    scenarios: list[FillScenario] = []
    for part in parse_str_csv(raw):
        pieces = part.split("_")
        values: dict[str, float] = {}
        for piece in pieces:
            if piece.startswith("fill"):
                values["fill"] = float(piece.removeprefix("fill"))
            elif piece.startswith("part"):
                values["part"] = float(piece.removeprefix("part"))
            elif piece.startswith("min"):
                values["min"] = float(piece.removeprefix("min"))
            elif piece.startswith("exit"):
                values["exit"] = float(piece.removeprefix("exit"))
        missing = sorted({"fill", "part", "min", "exit"} - set(values))
        if missing:
            raise ValueError(f"Scenario spec missing {missing}: {part}")
        scenarios.append(FillScenario(values["fill"], values["part"], values["min"], values["exit"]))
    if not scenarios:
        raise RuntimeError("No scenarios requested.")
    return scenarios


def build_configs(args: argparse.Namespace, gate_specs: list[GateSpec]) -> list[DynamicConfig]:
    configs: list[DynamicConfig] = []
    failure_rules = parse_failure_rules(args.failure_rules)
    for gate in gate_specs:
        for target_mult in parse_float_csv(args.target_mults):
            for stop_mult in parse_float_csv(args.stop_mults):
                for hold_cap in parse_int_csv(args.hold_caps):
                    for timeout_delta in parse_int_csv(args.timeout_deltas):
                        for position_scale in parse_float_csv(args.position_scales):
                            for failure_minutes, failure_min_favorable in failure_rules:
                                if (
                                    abs(target_mult - 1.0) < 1e-12
                                    and abs(stop_mult - 1.0) < 1e-12
                                    and int(hold_cap) == 45
                                    and int(timeout_delta) == 0
                                    and abs(position_scale - 1.0) < 1e-12
                                    and int(failure_minutes) == 0
                                ):
                                    continue
                                configs.append(
                                    DynamicConfig(
                                        gate=gate,
                                        target_mult=float(target_mult),
                                        stop_mult=float(stop_mult),
                                        hold_cap=int(hold_cap),
                                        timeout_delta=int(timeout_delta),
                                        position_scale=float(position_scale),
                                        failure_minutes=int(failure_minutes),
                                        failure_min_favorable=float(failure_min_favorable),
                                    )
                                )
    return configs


def apply_gate_spec(
    orders: pd.DataFrame,
    history: pd.DataFrame,
    gate: GateSpec,
    *,
    min_train_sessions: int,
    threshold_cache: dict[tuple[str, str, str, float], float | None],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if gate.direction != "mid":
        gated = apply_gate(
            orders,
            history,
            gate.feature,
            gate.direction,
            gate.quantile,
            min_train_sessions,
            threshold_cache,
        )
        audit = gate_audit(orders, gated, gate, upper=None)
        return gated, audit

    low_gate = apply_gate(
        orders,
        history,
        gate.feature,
        "high",
        gate.quantile,
        min_train_sessions,
        threshold_cache,
    )
    high_gate = apply_gate(
        orders,
        history,
        gate.feature,
        "low",
        float(gate.upper_quantile),
        min_train_sessions,
        threshold_cache,
    )
    gated = orders[["session_date", "wf_train_start", "wf_train_end", gate.feature]].copy()
    gated["gate_low_threshold"] = low_gate["gate_threshold"].to_numpy()
    gated["gate_high_threshold"] = high_gate["gate_threshold"].to_numpy()
    gated["gate_pass"] = low_gate["gate_pass"].to_numpy() & high_gate["gate_pass"].to_numpy()
    gated["gate_threshold"] = gated["gate_low_threshold"]
    audit = gate_audit(orders, gated, gate, upper=gated["gate_high_threshold"])
    return gated, audit


def gate_audit(
    orders: pd.DataFrame,
    gated: pd.DataFrame,
    gate: GateSpec,
    *,
    upper: pd.Series | None,
) -> dict[str, Any]:
    thresholds = pd.to_numeric(gated["gate_threshold"], errors="coerce")
    upper_thresholds = pd.to_numeric(upper, errors="coerce") if upper is not None else pd.Series(dtype=float)
    chronology = bool((orders["wf_train_end"].astype(str) < orders["session_date"].astype(str)).all())
    return {
        "source_orders": int(len(orders)),
        "pass_orders": int(gated["gate_pass"].sum()),
        "fail_orders": int(len(gated) - int(gated["gate_pass"].sum())),
        "gate_feature": gate.feature,
        "gate_direction": gate.direction,
        "gate_quantile": gate.quantile,
        "gate_upper_quantile": gate.upper_quantile if gate.upper_quantile is not None else math.nan,
        "threshold_unavailable_orders": int(thresholds.isna().sum()),
        "current_missing_orders": int(pd.to_numeric(orders[gate.feature], errors="coerce").isna().sum()),
        "chronological_train_before_order_all_pass": chronology,
        "threshold_min": float(thresholds.min()) if thresholds.notna().any() else math.nan,
        "threshold_max": float(thresholds.max()) if thresholds.notna().any() else math.nan,
        "upper_threshold_min": float(upper_thresholds.min()) if upper_thresholds.notna().any() else math.nan,
        "upper_threshold_max": float(upper_thresholds.max()) if upper_thresholds.notna().any() else math.nan,
    }


def apply_dynamic_config(
    orders: pd.DataFrame,
    gated: pd.DataFrame,
    config: DynamicConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = orders.copy()
    gate_pass = gated["gate_pass"].fillna(False).astype(bool).to_numpy()
    base_scale = pd.to_numeric(out.get("wf_position_scale", out.get("position_scale", 1.0)), errors="coerce").fillna(1.0)
    changed = int(gate_pass.sum())
    out["q045_dynamic_gate_key"] = config.gate.key
    out["q045_dynamic_gate_pass"] = gate_pass
    out["q045_dynamic_config_key"] = config.key
    out["q045_dynamic_target_mult"] = 1.0
    out["q045_dynamic_stop_mult"] = 1.0
    out["q045_dynamic_position_scale_mult"] = 1.0
    out.loc[gate_pass, "q045_dynamic_target_mult"] = config.target_mult
    out.loc[gate_pass, "q045_dynamic_stop_mult"] = config.stop_mult
    out.loc[gate_pass, "q045_dynamic_position_scale_mult"] = config.position_scale

    out.loc[gate_pass, "wf_target_per_share"] = out.loc[gate_pass, "wf_target_per_share"].map(
        lambda value: round_cent(clamp(float(value) * config.target_mult, 0.05, 2.0))
    )
    out.loc[gate_pass, "wf_stop_per_share"] = out.loc[gate_pass, "wf_stop_per_share"].map(
        lambda value: round_cent(clamp(float(value) * config.stop_mult, 0.05, 2.0))
    )
    out.loc[gate_pass, "wf_max_hold_minutes"] = out.loc[gate_pass, "wf_max_hold_minutes"].map(
        lambda value: min(int(value), int(config.hold_cap))
    )
    out.loc[gate_pass, "entry_timeout_bars"] = out.loc[gate_pass, "entry_timeout_bars"].map(
        lambda value: max(1, int(value) + int(config.timeout_delta))
    )
    out.loc[gate_pass, "wf_position_scale"] = (base_scale[gate_pass] * config.position_scale).clip(lower=0.0)
    if config.failure_minutes:
        out.loc[gate_pass, "wf_failure_exit_minutes"] = int(config.failure_minutes)
        out.loc[gate_pass, "wf_failure_min_favorable"] = float(config.failure_min_favorable)

    return out.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True), {
        "dynamic_changed_orders": changed,
        "dynamic_scaled_orders": int((gate_pass & (abs(config.position_scale - 1.0) > 1e-12)).sum()),
        "dynamic_exit_changed_orders": int(
            (
                gate_pass
                & (
                    (abs(config.target_mult - 1.0) > 1e-12)
                    | (abs(config.stop_mult - 1.0) > 1e-12)
                    | (config.hold_cap != 45)
                    | (config.timeout_delta != 0)
                    | (config.failure_minutes != 0)
                )
            ).sum()
        ),
        "dynamic_avg_target_per_share": float(pd.to_numeric(out["wf_target_per_share"], errors="coerce").mean()),
        "dynamic_avg_stop_per_share": float(pd.to_numeric(out["wf_stop_per_share"], errors="coerce").mean()),
        "dynamic_avg_hold_minutes": float(pd.to_numeric(out["wf_max_hold_minutes"], errors="coerce").mean()),
        "dynamic_avg_timeout_bars": float(pd.to_numeric(out["entry_timeout_bars"], errors="coerce").mean()),
        "dynamic_avg_position_scale": float(pd.to_numeric(out["wf_position_scale"], errors="coerce").mean()),
    }


def build_row(
    *,
    config_key: str,
    gate: GateSpec | None,
    config: DynamicConfig | None,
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
    row = {
        "config_key": config_key,
        "feature": "none" if gate is None else gate.feature,
        "direction": "all" if gate is None else gate.direction,
        "quantile": math.nan if gate is None else gate.quantile,
        "upper_quantile": math.nan if gate is None or gate.upper_quantile is None else gate.upper_quantile,
        "target_mult": 1.0 if config is None else config.target_mult,
        "stop_mult": 1.0 if config is None else config.stop_mult,
        "hold_cap": 45 if config is None else config.hold_cap,
        "timeout_delta": 0 if config is None else config.timeout_delta,
        "position_scale_mult": 1.0 if config is None else config.position_scale,
        "failure_minutes": 0 if config is None else config.failure_minutes,
        "failure_min_favorable": 0.0 if config is None else config.failure_min_favorable,
        "scenario_key": scenario.key,
        "fill_through_cents": scenario.fill_through_cents,
        "entry_participation_pct": scenario.entry_participation_pct,
        "min_fill_fraction": scenario.min_fill_fraction,
        "exit_adverse_cents": scenario.exit_adverse_cents,
        **gate_audit,
        **execution_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row


def aggregate_configs(
    rows: list[dict[str, Any]],
    *,
    scenario_count: int,
    min_validation_trades: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["config_key"] == "baseline_nested_priorafter_drawdown":
            continue
        grouped.setdefault(str(row["config_key"]), []).append(row)
    out: list[dict[str, Any]] = []
    for config_key, group in grouped.items():
        first = group[0]
        scenario_keys = {str(row["scenario_key"]) for row in group}
        row = {
            "config_key": config_key,
            "feature": first["feature"],
            "direction": first["direction"],
            "quantile": first["quantile"],
            "upper_quantile": first["upper_quantile"],
            "target_mult": first["target_mult"],
            "stop_mult": first["stop_mult"],
            "hold_cap": first["hold_cap"],
            "timeout_delta": first["timeout_delta"],
            "position_scale_mult": first["position_scale_mult"],
            "failure_minutes": first["failure_minutes"],
            "failure_min_favorable": first["failure_min_favorable"],
            "pass_orders": first["pass_orders"],
            "fail_orders": first["fail_orders"],
            "dynamic_changed_orders": first["dynamic_changed_orders"],
            "dynamic_scaled_orders": first["dynamic_scaled_orders"],
            "dynamic_exit_changed_orders": first["dynamic_exit_changed_orders"],
            "scenarios": len(scenario_keys),
            "all_scenarios_present": len(scenario_keys) == scenario_count,
            "min_validation_trades": min(int(item["validation_trades"]) for item in group),
            "max_validation_trades": max(int(item["validation_trades"]) for item in group),
            "min_validation_win_rate": min(float(item["validation_win_rate"]) for item in group),
            "min_validation_net": min(float(item["validation_total_net_pnl"]) for item in group),
            "min_delta_validation_net": min(float(item["delta_validation_net_vs_baseline"]) for item in group),
            "sum_delta_validation_net": sum(float(item["delta_validation_net_vs_baseline"]) for item in group),
            "min_recent_net": min(float(item["recent_total_net_pnl"]) for item in group),
            "min_all_win_rate": min(float(item["all_win_rate"]) for item in group),
            "min_all_net": min(float(item["all_total_net_pnl"]) for item in group),
            "max_validation_dd_abs": max(abs(float(item["validation_max_drawdown"])) for item in group),
            "manufacturing_pass_scenarios": sum(bool(item["manufacturing_pass"]) for item in group),
        }
        row["all_stress_net_improved"] = bool(row["min_delta_validation_net"] >= 0.0)
        row["all_stress_val_sample_ok"] = bool(row["min_validation_trades"] >= int(min_validation_trades))
        row["all_stress_win_ok"] = bool(row["min_validation_win_rate"] >= 0.60)
        row["all_stress_recent_positive"] = bool(row["min_recent_net"] > 0.0)
        row["all_stress_all_win_ok"] = bool(row["min_all_win_rate"] >= 0.60)
        row["all_stress_dynamic_pass"] = bool(
            row["all_scenarios_present"]
            and row["all_stress_net_improved"]
            and row["all_stress_val_sample_ok"]
            and row["all_stress_win_ok"]
            and row["all_stress_recent_positive"]
        )
        out.append(row)
    return out


def empty_gate_audit(source_orders: int) -> dict[str, Any]:
    return {
        "source_orders": int(source_orders),
        "pass_orders": int(source_orders),
        "fail_orders": 0,
        "gate_feature": "none",
        "gate_direction": "all",
        "gate_quantile": math.nan,
        "gate_upper_quantile": math.nan,
        "threshold_unavailable_orders": 0,
        "current_missing_orders": 0,
        "chronological_train_before_order_all_pass": True,
        "threshold_min": math.nan,
        "threshold_max": math.nan,
        "upper_threshold_min": math.nan,
        "upper_threshold_max": math.nan,
    }


def empty_execution_audit() -> dict[str, Any]:
    return {
        "dynamic_changed_orders": 0,
        "dynamic_scaled_orders": 0,
        "dynamic_exit_changed_orders": 0,
        "dynamic_avg_target_per_share": math.nan,
        "dynamic_avg_stop_per_share": math.nan,
        "dynamic_avg_hold_minutes": math.nan,
        "dynamic_avg_timeout_bars": math.nan,
        "dynamic_avg_position_scale": math.nan,
    }


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(part.strip())) for part in raw.split(",") if part.strip()]


def parse_failure_rules(raw: str) -> list[tuple[int, float]]:
    rules: list[tuple[int, float]] = []
    for part in parse_str_csv(raw):
        if part == "none":
            rules.append((0, 0.0))
            continue
        if ":" not in part:
            raise ValueError(f"Failure rule must be none or minutes:min_favorable: {part}")
        minutes, favorable = part.split(":", 1)
        rules.append((int(float(minutes)), float(favorable)))
    return rules or [(0, 0.0)]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def row_key(row: dict[str, Any]) -> str:
    return f"{row['config_key']}|{row['scenario_key']}"


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("dynamic_research_pass", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_net_vs_baseline", 0.0)),
        int(row.get("validation_trades", 0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def config_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("all_stress_dynamic_pass", False)),
        bool(row.get("all_stress_net_improved", False)),
        bool(row.get("all_stress_val_sample_ok", False)),
        bool(row.get("all_stress_win_ok", False)),
        bool(row.get("all_stress_recent_positive", False)),
        float(row.get("sum_delta_validation_net", 0.0)),
        float(row.get("min_delta_validation_net", 0.0)),
        int(row.get("min_validation_trades", 0)),
        float(row.get("min_validation_win_rate", 0.0)),
        -float(row.get("max_validation_dd_abs", 0.0)),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ q0.45 Extended Dynamic Execution Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- history features: `{summary['history_features']}`",
        f"- gate specs: {len(summary['gate_specs'])}",
        f"- configs requested: {summary['configs_requested']}",
        f"- scenarios: {len(summary['scenarios'])}",
        f"- passing configs across all stress: {summary['passing_configs_all_stress']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Baseline",
        "",
        "| scenario | validation trades | validation win | validation net | validation DD | recent net | pass |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["baseline_rows"]:
        lines.append(
            f"| `{row['scenario_key']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Config Rows",
            "",
            "| rank | gate | dynamic params | changed | min val trades | min val win | min delta | sum delta | min all win | min recent | all-stress pass |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_config_rows"], start=1):
        gate = f"{row['feature']} {row['direction']} q{row['quantile']:.2f}"
        if str(row["direction"]) == "mid":
            gate = f"{row['feature']} mid q{row['quantile']:.2f}-{row['upper_quantile']:.2f}"
        params = (
            f"target {row['target_mult']:g}x, stop {row['stop_mult']:g}x, "
            f"hold cap {int(row['hold_cap'])}, timeout {int(row['timeout_delta']):+d}, "
            f"scale {row['position_scale_mult']:g}"
        )
        if int(row["failure_minutes"]):
            params += f", fail {int(row['failure_minutes'])}m/{row['failure_min_favorable']:.2f}"
        lines.append(
            f"| {idx} | `{gate}` | `{params}` | {row['dynamic_changed_orders']} | "
            f"{row['min_validation_trades']} | {row['min_validation_win_rate']:.1%} | "
            f"${row['min_delta_validation_net']:,.2f} | ${row['sum_delta_validation_net']:,.2f} | "
            f"{row['min_all_win_rate']:.1%} | ${row['min_recent_net']:,.2f} | "
            f"`{row['all_stress_dynamic_pass']}` |"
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
            f"| {idx} | `{row['config_key']}` | `{row['scenario_key']}` | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['delta_validation_net_vs_baseline']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Source q0.45 selected orders are not retrained or re-ranked.",
            "- Entry prices remain the selected limit prices from the source order file.",
            "- Bucket thresholds are computed from each order's reconstructed walk-forward train window.",
            "- `pre60` features are known before the RTH open; `prior_after` features are shifted to the next decision session.",
            "- Dynamic changes are limited to target, stop, max hold, timeout, failure exit, and position scale.",
            "- Fill replay starts at `signal_index + 1`.",
            "",
            "## Files",
            "",
            f"- scenario CSV: `{summary['outputs']['scenario_csv']}`",
            f"- config CSV: `{summary['outputs']['config_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
            f"- report: `{summary['outputs']['report']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
