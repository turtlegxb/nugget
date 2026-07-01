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
from scan_tqqq_extended_activation_filters import build_fast_context_flags  # noqa: E402
from scan_tqqq_rolling_activation_monitor import MonitorSpec, enrich_monitor_trade, load_orders  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, safe_name  # noqa: E402
from validate_tqqq_monitor_deployment_start import (  # noqa: E402
    DeploymentMode,
    build_summary_row,
    replay_deployment_mode,
)


DEFAULT_DATA_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_DATA = DEFAULT_DATA_DIR / "tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_QQQ_DATA = DEFAULT_DATA_DIR / "qqq_1m_730d_polygon_refresh.csv"
DEFAULT_SPY_DATA = DEFAULT_DATA_DIR / "spy_1m_730d_polygon_refresh.csv"
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_CANDIDATE_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_deployment_regime_gate_scan_20260627_v1"


@dataclass(frozen=True)
class ExitSpec:
    label: str
    target: float
    stop: float
    max_hold: int


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan simple causal QQQ/SPY regime gates on top of the deployment-reset TQQQ monitor candidate."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq-data", type=Path, default=DEFAULT_QQQ_DATA)
    parser.add_argument("--spy-data", type=Path, default=DEFAULT_SPY_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--label", default="priorafter_lowtime_q20")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--criterion", default="sum_gt_0")
    parser.add_argument("--deploy-date", default="")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--entry-participation-pct", type=float, default=100.0)
    parser.add_argument("--min-fill-fraction", type=float, default=1.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=3.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-deploy-trades", type=int, default=30)
    parser.add_argument("--strong-min-deploy-trades", type=int, default=35)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    deploy_date = args.deploy_date or split_date
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_orders = load_orders(args.candidate_dir / f"{args.label}_orders.csv")
    feature_frame = build_regime_features(args, session_dates)
    specs = build_regime_specs(feature_frame)
    flags, context_audit = build_fast_context_flags(
        feature_frame,
        specs,
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )

    scenario = FillScenario(
        fill_through_cents=float(args.fill_through_cents),
        entry_participation_pct=float(args.entry_participation_pct),
        min_fill_fraction=float(args.min_fill_fraction),
        exit_adverse_cents=float(args.exit_adverse_cents),
    )
    monitor_spec = MonitorSpec(
        window=int(args.window),
        min_history=int(args.window),
        criterion=str(args.criterion),
        warmup_action="block",
    )
    mode = DeploymentMode(
        key="prefill_training_shadow_equity_reset",
        description="Live equity resets at deployment; monitor is prefilled with prior completed shadow trades only.",
        prefill_training_shadow=True,
        process_training_orders=False,
        reset_equity_at_deploy=True,
        warmup_action="block",
    )
    exits = [
        ExitSpec("base_045_060_20", 0.45, 0.60, 20),
        ExitSpec("challenger_040_080_15", 0.40, 0.80, 15),
    ]

    rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}
    gate_specs = [
        {
            "name": "no_extra_regime_gate",
            "feature": "none",
            "direction": "none",
            "quantile": math.nan,
            "pass_by_date": {session_date: True for session_date in session_dates},
        }
    ]
    for spec in specs:
        gate_specs.append({**spec, "pass_by_date": flags[str(spec["name"])]})

    for gate in gate_specs:
        allowed_dates = {session_date for session_date, passed in gate["pass_by_date"].items() if passed}
        gated_orders_base = base_orders[base_orders["session_date"].isin(allowed_dates)].copy()
        for exit_spec in exits:
            orders = gated_orders_base.copy()
            orders["wf_target_per_share"] = exit_spec.target
            orders["wf_stop_per_share"] = exit_spec.stop
            orders["wf_max_hold_minutes"] = exit_spec.max_hold

            shadow_trades, shadow_audit = replay_orders(orders, sessions, args, scenario)
            shadow_trades = [
                enrich_monitor_trade({**trade, "strategy_key": f"{args.label}|regime_shadow|{scenario.key}"})
                for trade in shadow_trades
            ]
            trades, audit = replay_deployment_mode(
                orders=orders,
                sessions=sessions,
                args=args,
                scenario=scenario,
                shadow_trades=shadow_trades,
                label=args.label,
                spec=monitor_spec,
                deploy_date=deploy_date,
                mode=mode,
            )
            row = build_summary_row(
                args=args,
                mode_key=mode.key,
                description=mode.description,
                trades=trades,
                audit=audit,
                deploy_date=deploy_date,
                recent_start=recent_start,
                scenario=scenario,
                shadow_audit=shadow_audit,
            )
            row.update(
                {
                    "gate_name": gate["name"],
                    "gate_feature": gate["feature"],
                    "gate_direction": gate["direction"],
                    "gate_quantile": gate["quantile"],
                    "gate_pass_sessions": len(allowed_dates),
                    "source_orders": int(len(base_orders)),
                    "gated_orders": int(len(orders)),
                    "exit_label": exit_spec.label,
                    "target_per_share": exit_spec.target,
                    "stop_per_share": exit_spec.stop,
                    "max_hold_minutes": exit_spec.max_hold,
                    "shadow_trades": int(len(shadow_trades)),
                    "shadow_total_net_pnl": round(sum(float(trade["net_pnl"]) for trade in shadow_trades), 6),
                }
            )
            row["regime_pass"] = (
                bool(row["deployment_pass"])
                and float(row["deploy_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
            )
            row["strong_regime_pass"] = bool(row["regime_pass"]) and int(row["deploy_trades"]) >= int(
                args.strong_min_deploy_trades
            )
            rows.append(row)
            trade_sets[row_key(row)] = trades

    annotate_improvement(rows)
    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "deployment_regime_gate_summary.csv"
    summary_json = args.out_dir / "deployment_regime_gate_summary.json"
    context_csv = args.out_dir / "deployment_regime_gate_context_audit.csv"
    report_path = args.out_dir / "deployment_regime_gate_report.md"
    write_rows(summary_csv, rows)
    write_rows(context_csv, context_audit)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = row_key(row)
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, trade_sets[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "qqq_data": str(args.qqq_data),
        "spy_data": str(args.spy_data),
        "extended_features": str(args.extended_features),
        "candidate_dir": str(args.candidate_dir),
        "label": args.label,
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "deploy_date": deploy_date,
        "recent_start": recent_start.isoformat(),
        "scenario": {
            "fill_through_cents": scenario.fill_through_cents,
            "entry_participation_pct": scenario.entry_participation_pct,
            "min_fill_fraction": scenario.min_fill_fraction,
            "exit_adverse_cents": scenario.exit_adverse_cents,
        },
        "monitor": {
            "window": monitor_spec.window,
            "criterion": monitor_spec.criterion,
            "warmup_action": monitor_spec.warmup_action,
        },
        "regime_specs": len(specs),
        "rows": len(rows),
        "regime_passes": sum(1 for row in rows if row["regime_pass"]),
        "strong_regime_passes": sum(1 for row in rows if row["strong_regime_pass"]),
        "top_rows": rows[:30],
        "trade_files": trade_files,
        "audit": {
            "entry_orders_start_from_selected_priorafter_lowtime_candidate": True,
            "regime_thresholds_use_prior_sessions_only": True,
            "rth_prior_features_are_shifted_to_next_decision_day": True,
            "shadow_trades_are_recomputed_for_each_gate_and_exit": True,
            "deployment_equity_resets_to_initial_capital": True,
            "monitor_prefill_uses_only_pre_deploy_shadow_trades": True,
            "current_signal_uses_only_shadow_trades_exited_before_signal": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "context_audit_csv": str(context_csv),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_regime_features(args: argparse.Namespace, session_dates: list[str]) -> pd.DataFrame:
    extended = pd.read_csv(args.extended_features).sort_values("session_date").reset_index(drop=True)
    extended["session_date"] = extended["session_date"].astype(str)
    features = extended.set_index("session_date").reindex(session_dates).reset_index()
    features = features.rename(columns={"index": "session_date"})

    for symbol, path in (("qqq", args.qqq_data), ("spy", args.spy_data)):
        sessions = load_rth_sessions(path)
        rth = build_rth_feature_frame(sessions, session_dates, symbol)
        features = features.merge(rth, on="session_date", how="left")
    return features


def build_rth_feature_frame(sessions: dict[str, Any], session_dates: list[str], prefix: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    previous: Any | None = None
    for session_date in session_dates:
        session = sessions.get(session_date)
        row: dict[str, Any] = {"session_date": session_date}
        if session is None or previous is None:
            row.update(
                {
                    f"{prefix}_prior_rth_return_pct": math.nan,
                    f"{prefix}_prior_rth_range_pct": math.nan,
                    f"{prefix}_prior_rth_close_pos": math.nan,
                    f"{prefix}_rth_open_gap_pct": math.nan,
                }
            )
        else:
            prev_open = float(previous.open[0])
            prev_high = float(max(previous.high))
            prev_low = float(min(previous.low))
            prev_close = float(previous.close[-1])
            current_open = float(session.open[0])
            prev_range = max(prev_high - prev_low, 1e-9)
            row.update(
                {
                    f"{prefix}_prior_rth_return_pct": (prev_close - prev_open) / max(prev_open, 1e-9),
                    f"{prefix}_prior_rth_range_pct": (prev_high - prev_low) / max(prev_close, 1e-9),
                    f"{prefix}_prior_rth_close_pos": (prev_close - prev_low) / prev_range,
                    f"{prefix}_rth_open_gap_pct": (current_open - prev_close) / max(prev_close, 1e-9),
                }
            )
        rows.append(row)
        if session is not None:
            previous = session
    return pd.DataFrame(rows)


def build_regime_specs(features: pd.DataFrame) -> list[dict[str, Any]]:
    feature_names = [
        "qqq_prior_rth_return_pct",
        "spy_prior_rth_return_pct",
        "qqq_prior_rth_range_pct",
        "spy_prior_rth_range_pct",
        "qqq_prior_rth_close_pos",
        "spy_prior_rth_close_pos",
        "qqq_rth_open_gap_pct",
        "spy_rth_open_gap_pct",
        "qqq_path_pre60_return_pct",
        "spy_path_pre60_return_pct",
        "qqq_path_pre60_range_pct",
        "spy_path_pre60_range_pct",
        "qqq_path_prior_after_return_pct",
        "spy_path_prior_after_return_pct",
        "qqq_path_prior_after_range_pct",
        "spy_path_prior_after_range_pct",
        "x_path_qqq_spy_pre60_spread_pct",
        "x_path_qqq_spy_prior_after_spread_pct",
    ]
    specs: list[dict[str, Any]] = []
    available = set(features.columns)
    for feature in feature_names:
        if feature not in available:
            continue
        for direction in ("high", "low"):
            for quantile in (0.20, 0.35, 0.65, 0.80):
                specs.append(
                    {
                        "name": f"{feature}_{direction}_pastq{quantile:.2f}",
                        "feature": feature,
                        "direction": direction,
                        "quantile": quantile,
                    }
                )
    return specs


def annotate_improvement(rows: list[dict[str, Any]]) -> None:
    baselines: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["gate_name"] == "no_extra_regime_gate":
            baselines[str(row["exit_label"])] = row
    for row in rows:
        base = baselines.get(str(row["exit_label"]))
        if not base:
            row["improves_exit_baseline"] = False
            row["delta_deploy_net_pnl"] = 0.0
            row["delta_deploy_win_rate"] = 0.0
            row["delta_recent_net_pnl"] = 0.0
            continue
        row["delta_deploy_net_pnl"] = round(float(row["deploy_total_net_pnl"]) - float(base["deploy_total_net_pnl"]), 6)
        row["delta_deploy_win_rate"] = round(float(row["deploy_win_rate"]) - float(base["deploy_win_rate"]), 6)
        row["delta_recent_net_pnl"] = round(float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]), 6)
        row["improves_exit_baseline"] = (
            str(row["gate_name"]) != "no_extra_regime_gate"
            and bool(row["regime_pass"])
            and int(row["deploy_trades"]) >= 25
            and float(row["delta_deploy_net_pnl"]) > 0
            and float(row["delta_recent_net_pnl"]) >= 0
            and float(row["deploy_win_rate"]) >= float(base["deploy_win_rate"])
        )


def row_key(row: dict[str, Any]) -> str:
    return (
        f"{row['exit_label']}__{row['gate_name']}__"
        f"target{float(row['target_per_share']):.2f}_stop{float(row['stop_per_share']):.2f}_hold{int(row['max_hold_minutes'])}"
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    dd = abs(float(row["deploy_max_drawdown"]))
    score = float(row["deploy_total_net_pnl"]) / max(dd, 1.0)
    return (
        bool(row["strong_regime_pass"]),
        bool(row["improves_exit_baseline"]),
        bool(row["regime_pass"]),
        int(row["deploy_trades"]) >= 35,
        score,
        float(row["deploy_total_net_pnl"]),
        float(row["deploy_win_rate"]),
        float(row["recent_total_net_pnl"]),
        -dd,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Deployment Regime Gate Scan",
        "",
        "## Summary",
        "",
        f"- label: `{summary['label']}`",
        f"- split date: `{summary['split_date']}`; deploy date: `{summary['deploy_date']}`",
        f"- regime specs: {summary['regime_specs']}; rows: {summary['rows']}; passes: {summary['regime_passes']}; strong passes: {summary['strong_regime_passes']}",
        f"- scenario: fill-through {summary['scenario']['fill_through_cents']}c, participation {summary['scenario']['entry_participation_pct']}%, min fill {summary['scenario']['min_fill_fraction']}, exit adverse {summary['scenario']['exit_adverse_cents']}c",
        "",
        "| rank | strong | improves | pass | exit | gate | dir/q | trades | win | net | max DD | recent net | delta net | delta recent | orders |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_rows"][:25], start=1):
        lines.append(
            f"| {idx} | {row['strong_regime_pass']} | {row['improves_exit_baseline']} | {row['regime_pass']} | "
            f"`{row['exit_label']}` | `{row['gate_feature']}` | {row['gate_direction']}/{format_quantile(row['gate_quantile'])} | "
            f"{row['deploy_trades']} | {row['deploy_win_rate']:.1%} | ${row['deploy_total_net_pnl']:,.2f} | "
            f"${row['deploy_max_drawdown']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"${row['delta_deploy_net_pnl']:,.2f} | ${row['delta_recent_net_pnl']:,.2f} | {row['gated_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- RTH prior-day features are shifted to the next decision day.",
            "- Extended-hours and gap thresholds use rolling prior-session quantiles only.",
            "- Shadow trades are recomputed for each gate and exit combination.",
            "- Deployment uses equity reset with prefilled pre-deploy shadow history.",
            "- No current signal can see a shadow trade that exits after the signal.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def format_quantile(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
