from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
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
from scan_tqqq_extended_open_triggers import (  # noqa: E402
    Candidate,
    build_signal_specs,
    parse_float_csv,
    parse_int_csv,
    precompute_signals,
    robust_pass,
    scan_sort_key,
    simulate_candidate,
)
from stress_tqqq_limit_fill_manufacturing import flatten_metrics, pass_flags, safe_name, summarize_scopes  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_scan_failed_or_long_q65_polygon_refresh_20260627_v1"
)

BASE_CONTEXT = {
    "name": "tqqq_path_prior_after_range_pct_high_pastq0.65",
    "feature": "tqqq_path_prior_after_range_pct",
    "direction": "high",
    "quantile": 0.65,
}
BASE_SIGNAL_NAME = "failed_or_long_or30_buf0_cp0.55"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the failed-OR long candidate with a second causal extended-hours "
            "activation filter. Thresholds use rolling prior-session quantiles only."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--entry-timeout-bars", type=int, default=3)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--targets", default="0.45")
    parser.add_argument("--stops", default="0.60")
    parser.add_argument("--max-holds", default="20")
    parser.add_argument("--patient-offset-cents", default="3")
    parser.add_argument("--fill-through-cents", default="3")
    parser.add_argument("--exit-adverse-cents", default="3")
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--top-trade-files", type=int, default=20)
    parser.add_argument(
        "--mode",
        choices=("curated", "broad"),
        default="curated",
        help="Curated scans interpretable filters; broad scans normalized extended-time columns.",
    )
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = pd.Timestamp(max(sessions)).date() - pd.Timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extended = pd.read_csv(args.extended_features).sort_values("session_date").reset_index(drop=True)
    extended["session_date"] = extended["session_date"].astype(str)
    session_dates = sorted(sessions)

    signal_spec = find_signal_spec(BASE_SIGNAL_NAME)
    signals = precompute_signals(sessions, [signal_spec])[BASE_SIGNAL_NAME]
    activation_specs = build_activation_specs(extended, args.mode)
    context_specs = [BASE_CONTEXT, *activation_specs]
    flags, context_audit = build_fast_context_flags(
        extended,
        context_specs,
        session_dates,
        min_history=args.context_min_history,
        window=args.context_window,
    )

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    candidate_template = Candidate(
        signal_spec=signal_spec,
        context_spec=BASE_CONTEXT,
        target=0.45,
        stop=0.60,
        max_hold=20,
        patient_offset_cents=3.0,
        fill_through_cents=3.0,
        exit_adverse_cents=3.0,
    )

    for activation_spec in activation_specs:
        composite_name = f"{BASE_CONTEXT['name']}__and__{activation_spec['name']}"
        active_by_date = {
            session_date: bool(flags[BASE_CONTEXT["name"]].get(session_date, False))
            and bool(flags[activation_spec["name"]].get(session_date, False))
            for session_date in session_dates
        }
        gated_signals = [signal for signal in signals if active_by_date.get(str(signal["session_date"]), False)]
        for target in parse_float_csv(args.targets):
            for stop in parse_float_csv(args.stops):
                for max_hold in parse_int_csv(args.max_holds):
                    for patient_offset in parse_float_csv(args.patient_offset_cents):
                        for fill_through in parse_float_csv(args.fill_through_cents):
                            for exit_adverse in parse_float_csv(args.exit_adverse_cents):
                                candidate = replace(
                                    candidate_template,
                                    context_spec={
                                        "name": composite_name,
                                        "base_context": BASE_CONTEXT["name"],
                                        "activation_name": activation_spec["name"],
                                        "activation_feature": activation_spec["feature"],
                                        "activation_direction": activation_spec["direction"],
                                        "activation_quantile": activation_spec["quantile"],
                                    },
                                    target=target,
                                    stop=stop,
                                    max_hold=max_hold,
                                    patient_offset_cents=patient_offset,
                                    fill_through_cents=fill_through,
                                    exit_adverse_cents=exit_adverse,
                                )
                                trades, audit = simulate_candidate(gated_signals, sessions, candidate, args)
                                metrics = summarize_scopes(
                                    trades,
                                    split_date,
                                    recent_start,
                                    float(args.initial_capital),
                                )
                                early_net, early_trades = early_bad_segment(trades)
                                row = {
                                    "candidate_key": candidate.key,
                                    "signal_name": signal_spec["name"],
                                    "family": signal_spec["family"],
                                    "side": signal_spec["side"],
                                    "context_name": composite_name,
                                    "base_context": BASE_CONTEXT["name"],
                                    "activation_name": activation_spec["name"],
                                    "activation_feature": activation_spec["feature"],
                                    "activation_direction": activation_spec["direction"],
                                    "activation_quantile": activation_spec["quantile"],
                                    "target_per_share": target,
                                    "stop_per_share": stop,
                                    "max_hold_minutes": max_hold,
                                    "patient_offset_cents": patient_offset,
                                    "fill_through_cents": fill_through,
                                    "exit_adverse_cents": exit_adverse,
                                    "raw_signals": len(signals),
                                    "gated_signals": len(gated_signals),
                                    "activation_pass_sessions": sum(active_by_date.values()),
                                    "early_bad_segment_trades": early_trades,
                                    "early_bad_segment_net_pnl": early_net,
                                    **audit,
                                    **flatten_metrics(metrics),
                                }
                                row.update(pass_flags(row, args))
                                row["activation_pass"] = activation_pass(row)
                                row["robust_pass"] = robust_pass(row, args)
                                rows.append(row)
                                if row["activation_pass"] or row["manufacturing_pass"] or row["robust_pass"]:
                                    trades_by_key[candidate.key] = trades

    rows.sort(key=activation_sort_key, reverse=True)
    summary_csv = args.out_dir / "activation_filter_summary.csv"
    summary_json = args.out_dir / "activation_filter_summary.json"
    context_csv = args.out_dir / "activation_filter_context_audit.csv"
    report_path = args.out_dir / "activation_filter_report.md"
    write_rows(summary_csv, rows)
    write_rows(context_csv, context_audit)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.top_trade_files))]:
        key = str(row["candidate_key"])
        if key not in trades_by_key:
            activation_spec = {
                "name": row["activation_name"],
                "feature": row["activation_feature"],
                "direction": row["activation_direction"],
                "quantile": float(row["activation_quantile"]),
            }
            composite_name = str(row["context_name"])
            active_by_date = {
                session_date: bool(flags[BASE_CONTEXT["name"]].get(session_date, False))
                and bool(flags[activation_spec["name"]].get(session_date, False))
                for session_date in session_dates
            }
            gated_signals = [signal for signal in signals if active_by_date.get(str(signal["session_date"]), False)]
            candidate = Candidate(
                signal_spec=signal_spec,
                context_spec={"name": composite_name},
                target=float(row["target_per_share"]),
                stop=float(row["stop_per_share"]),
                max_hold=int(row["max_hold_minutes"]),
                patient_offset_cents=float(row["patient_offset_cents"]),
                fill_through_cents=float(row["fill_through_cents"]),
                exit_adverse_cents=float(row["exit_adverse_cents"]),
            )
            trades_by_key[key] = simulate_candidate(gated_signals, sessions, candidate, args)[0]
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, trades_by_key[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "mode": args.mode,
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "base_signal": BASE_SIGNAL_NAME,
        "base_context": BASE_CONTEXT,
        "activation_specs": len(activation_specs),
        "rows": len(rows),
        "activation_passes": sum(1 for row in rows if row["activation_pass"]),
        "manufacturing_passes": sum(1 for row in rows if row["manufacturing_pass"]),
        "robust_passes": sum(1 for row in rows if row["robust_pass"]),
        "audit": {
            "base_context_prior_after_shifted_to_decision_day": True,
            "activation_thresholds_use_prior_sessions_only": True,
            "signal_uses_post_open_bars_only_through_signal_bar": True,
            "limit_order_starts_after_signal_bar": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "chronological_single_account_replay": True,
        },
        "assumptions": {
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "commission_per_share_side": args.commission_per_share_side,
            "entry_timeout_bars": args.entry_timeout_bars,
            "max_trades_per_day": args.max_trades_per_day,
            "target_win_rate": args.target_win_rate,
            "min_validation_trades": args.min_validation_trades,
        },
        "top_rows": rows[:30],
        "trade_files": trade_files,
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


def find_signal_spec(name: str) -> dict[str, Any]:
    for spec in build_signal_specs():
        if spec["name"] == name:
            return spec
    raise KeyError(name)


def build_activation_specs(extended: pd.DataFrame, mode: str) -> list[dict[str, Any]]:
    if mode == "curated":
        raw_specs = [
            ("spy_path_prior_after_last_bar_return_pct", "high", 0.20),
            ("spy_path_prior_after_last60_last_bar_return_pct", "high", 0.20),
            ("tqqq_path_prior_after_low_time_pos", "high", 0.20),
            ("tqqq_path_prior_after_low_time_pos", "high", 0.35),
            ("qqq_path_prior_after_low_time_pos", "high", 0.20),
            ("qqq_path_prior_after_net_vs_range", "low", 0.65),
            ("qqq_path_prior_after_net_vs_range", "low", 0.80),
            ("tqqq_path_prior_after_net_vs_range", "low", 0.65),
            ("tqqq_path_prior_after_net_vs_range", "low", 0.80),
            ("x_path_qqq_spy_prior_after_spread_pct", "low", 0.50),
            ("x_path_qqq_spy_prior_after_spread_pct", "low", 0.80),
            ("spy_path_pre60_up_bar_ratio", "high", 0.35),
            ("tqqq_path_pre60_up_bar_ratio", "high", 0.20),
            ("tqqq_path_pre60_max_runup_pct", "high", 0.20),
            ("spy_path_pre_close_from_low_pct", "high", 0.20),
            ("uvxy_path_prior_after_up_bar_ratio", "high", 0.20),
        ]
    else:
        raw_specs = broad_specs(extended)

    columns = set(extended.columns)
    specs = []
    for feature, direction, quantile in raw_specs:
        if feature not in columns:
            continue
        specs.append(
            {
                "name": f"{feature}_{direction}_pastq{quantile:.2f}",
                "feature": feature,
                "direction": direction,
                "quantile": quantile,
            }
        )
    return specs


def broad_specs(extended: pd.DataFrame) -> list[tuple[str, str, float]]:
    specs: list[tuple[str, str, float]] = []
    exclude_tokens = ("first", "future", "target", "outcome")
    allowed_tokens = (
        "pre",
        "pre60",
        "pre30",
        "pre15",
        "prior_after",
        "open_930_gap",
        "risk_on",
        "spread",
        "residual",
    )
    normalized_tokens = (
        "return_pct",
        "range_pct",
        "close_pos",
        "realized_vol",
        "up_bar_ratio",
        "time_pos",
        "from_high",
        "from_low",
        "max_runup",
        "max_drawdown",
        "net_vs_range",
        "risk_on",
        "spread",
        "residual",
        "gap_pct",
    )
    banned_level_tokens = ("_open", "_high", "_low", "_close", "_volume", "dollar_volume", "rows", "complete_ratio")
    for column in extended.columns:
        if column == "session_date" or any(token in column for token in exclude_tokens):
            continue
        if not pd.api.types.is_numeric_dtype(extended[column]):
            continue
        if not any(token in column for token in allowed_tokens):
            continue
        if any(token in column for token in banned_level_tokens) and not any(
            token in column for token in normalized_tokens
        ):
            continue
        for direction in ("high", "low"):
            for quantile in (0.20, 0.35, 0.50, 0.65, 0.80):
                specs.append((column, direction, quantile))
    return specs


def build_fast_context_flags(
    extended: pd.DataFrame,
    specs: list[dict[str, Any]],
    session_dates: list[str],
    *,
    min_history: int,
    window: int,
) -> tuple[dict[str, dict[str, bool]], list[dict[str, Any]]]:
    aligned = (
        extended.set_index("session_date")
        .reindex(session_dates)
        .reset_index()
        .rename(columns={"index": "session_date"})
    )
    flags: dict[str, dict[str, bool]] = {}
    audit_rows: list[dict[str, Any]] = []
    for spec in specs:
        name = str(spec["name"])
        feature = str(spec["feature"])
        direction = str(spec["direction"])
        quantile = float(spec["quantile"])
        values = pd.to_numeric(aligned[feature], errors="coerce")
        history_count = values.rolling(window, min_periods=min_history).count().shift(1).fillna(0)
        threshold = values.rolling(window, min_periods=min_history).quantile(quantile).shift(1)
        ready = history_count >= min_history
        if direction == "high":
            passed = (values >= threshold) & ready & values.notna()
        elif direction == "low":
            passed = (values <= threshold) & ready & values.notna()
        else:
            raise ValueError(f"Unsupported context direction: {direction}")
        pass_by_date = dict(zip(session_dates, passed.fillna(False).astype(bool).tolist()))
        flags[name] = pass_by_date
        audit_rows.append(
            {
                "context_name": name,
                "feature": feature,
                "direction": direction,
                "quantile": quantile,
                "pass_sessions": int(passed.sum()),
                "threshold_ready_sessions": int(ready.sum()),
                "missing_value_sessions": int(values.isna().sum()),
            }
        )
    return flags, audit_rows


def early_bad_segment(trades: list[dict[str, Any]]) -> tuple[float, int]:
    rows = [row for row in trades if str(row["session_date"]) < "2025-04-01"]
    return round(sum(float(row["net_pnl"]) for row in rows), 6), len(rows)


def activation_pass(row: dict[str, Any]) -> bool:
    return (
        int(row["validation_trades"]) >= 35
        and float(row["validation_win_rate"]) >= 0.60
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["recent_total_net_pnl"]) > 0.0
        and float(row["all_worst_day"]) >= -500.0 - 1e-6
    )


def activation_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["robust_pass"]),
        bool(row["manufacturing_pass"]),
        bool(row["activation_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["all_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        -abs(float(row["validation_max_drawdown"])),
        float(row["recent_total_net_pnl"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Activation Filter Scan",
        "",
        "## Summary",
        "",
        f"- mode: `{summary['mode']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: `{summary['split_date']}`; recent start: `{summary['recent_start']}`",
        f"- base signal: `{summary['base_signal']}`",
        f"- base context: `{summary['base_context']['name']}`",
        f"- activation specs: {summary['activation_specs']}; rows: {summary['rows']}",
        f"- activation passes: {summary['activation_passes']}; manufacturing passes: {summary['manufacturing_passes']}; robust passes: {summary['robust_passes']}",
        "",
        "## Top Rows",
        "",
        "| rank | robust | manuf | activation | feature | dir/q | all trades | all win | all net | valid trades | valid win | valid net | recent net | early net |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(summary["top_rows"][:25], start=1):
        lines.append(
            f"| {idx} | {row['robust_pass']} | {row['manufacturing_pass']} | {row['activation_pass']} | "
            f"`{row['activation_feature']}` | {row['activation_direction']}/{row['activation_quantile']:.2f} | "
            f"{row['all_trades']} | {row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | ${row['early_bad_segment_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- The base context is previous after-hours range shifted to the next RTH decision day.",
            "- Every activation threshold is a rolling quantile using prior sessions only.",
            "- The RTH trigger is still observed after the opening range, and limit eligibility starts on the next bar.",
            "- This scan does not use an intraday best-score quota or any same-day future selection.",
            "- Treat low-sample activation passes as research candidates, not production rules.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
