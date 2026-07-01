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
from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from scan_tqqq_extended_open_triggers import (  # noqa: E402
    build_context_flags,
    close_position,
    load_extended_features,
)
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    parse_float_csv,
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
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_opening_drive_pullback_scan_20260627_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal TQQQ opening-drive pullback long entries with extended-hours context, "
            "limit-only entries, and paired participation stress."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--drive-minutes", default="10,15")
    parser.add_argument("--min-drive-return-pcts", default="0.45,0.70")
    parser.add_argument("--min-drive-close-pos", type=float, default=0.60)
    parser.add_argument("--sides", default="long")
    parser.add_argument("--anchors", default="vwap,ema9")
    parser.add_argument("--pullback-buffer-cents", default="3")
    parser.add_argument("--close-positions", default="0.55")
    parser.add_argument("--cutoff-minute", type=int, default=11 * 60)
    parser.add_argument(
        "--first-signal-per-session",
        action="store_true",
        help="Only keep the first qualifying pullback after the opening drive for each signal spec/session.",
    )
    parser.add_argument(
        "--context-specs",
        default=(
            "none,"
            "qqq_path_pre60_return_pct:high:0.50,"
            "qqq_path_pre60_return_pct:high:0.65,"
            "qqq_path_pre60_close_pos:high:0.65,"
            "qqq_path_prior_after_max_runup_pct:high:0.35,"
            "qqq_path_prior_after_max_runup_pct:high:0.50,"
            "tqqq_path_prior_after_max_runup_pct:high:0.35,"
            "tqqq_path_prior_after_max_runup_pct:high:0.50,"
            "x_path_qqq_spy_pre60_spread_pct:high:0.50"
        ),
        help="Comma-separated context specs: none or feature:high|low:quantile.",
    )
    parser.add_argument("--targets", default="0.25,0.40,0.55,0.80")
    parser.add_argument("--stops", default="0.30,0.45,0.60,0.80")
    parser.add_argument("--max-holds", default="5,8,13")
    parser.add_argument("--patient-offset-cents", default="1,3")
    parser.add_argument("--fill-through-cents", default="3,5")
    parser.add_argument("--exit-adverse-cents", default="3")
    parser.add_argument("--participation-scenarios", default="full,part010")
    parser.add_argument("--entry-timeout-bars", type=int, default=3)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--max-validation-dd-multiple", type=float, default=2.0)
    parser.add_argument("--reference-dd", type=float, default=366.9568)
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extended = load_extended_features(args.extended_features)
    signal_specs = build_signal_specs(args)
    signals_by_spec = precompute_signals(sessions, signal_specs)
    context_specs = build_context_specs(extended, args)
    context_flags, context_audit = build_context_flags(
        extended,
        context_specs,
        session_dates,
        min_history=int(args.context_min_history),
        window=int(args.context_window),
    )
    write_rows(args.out_dir / "opening_drive_pullback_signal_audit.csv", signal_audit_rows(signals_by_spec, signal_specs))
    write_rows(args.out_dir / "opening_drive_pullback_context_audit.csv", context_audit)

    scenarios = build_scenarios(args)
    rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    trade_sets: dict[str, list[dict[str, Any]]] = {}
    total_candidates = (
        len(signal_specs)
        * len(context_specs)
        * len(parse_float_csv(args.targets))
        * len(parse_float_csv(args.stops))
        * len(parse_int_csv(args.max_holds))
        * len(parse_float_csv(args.patient_offset_cents))
    )
    completed = 0
    for signal_spec in signal_specs:
        signals = signals_by_spec[str(signal_spec["name"])]
        for context_spec in context_specs:
            gated_signals = [
                signal
                for signal in signals
                if context_flags[str(context_spec["name"])].get(str(signal["session_date"]), False)
            ]
            if not gated_signals:
                continue
            for target in parse_float_csv(args.targets):
                for stop in parse_float_csv(args.stops):
                    for max_hold in parse_int_csv(args.max_holds):
                        for offset in parse_float_csv(args.patient_offset_cents):
                            completed += 1
                            if completed == 1 or completed % 500 == 0:
                                print(f"opening-drive pullback {completed}/{total_candidates}", flush=True)
                            candidate_key = candidate_name(signal_spec, context_spec, target, stop, max_hold, offset)
                            order_frame = build_orders(
                                gated_signals,
                                signal_spec,
                                context_spec,
                                candidate_key,
                                target,
                                stop,
                                max_hold,
                                offset,
                                args,
                            )
                            scenario_rows: list[dict[str, Any]] = []
                            for scenario_label, scenario in scenarios:
                                trades, audit = replay_orders(order_frame, sessions, args, scenario)
                                metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
                                row = {
                                    "candidate_key": candidate_key,
                                    "scenario_label": scenario_label,
                                    "scenario_key": scenario.key,
                                    "signal_name": signal_spec["name"],
                                    "context_name": context_spec["name"],
                                    "context_feature": context_spec.get("feature", ""),
                                    "context_direction": context_spec.get("direction", ""),
                                    "context_quantile": context_spec.get("quantile", ""),
                                    "side": signal_spec["side"],
                                    "drive_minutes": signal_spec["drive_minutes"],
                                    "min_drive_return_pct": signal_spec["min_drive_return_pct"],
                                    "anchor": signal_spec["anchor"],
                                    "pullback_buffer_cents": signal_spec["pullback_buffer_cents"],
                                    "first_signal_per_session": signal_spec["first_signal_per_session"],
                                    "signal_close_pos": signal_spec["close_pos"],
                                    "target_per_share": target,
                                    "stop_per_share": stop,
                                    "max_hold_minutes": max_hold,
                                    "patient_offset_cents": offset,
                                    "fill_through_cents": scenario.fill_through_cents,
                                    "entry_participation_pct": scenario.entry_participation_pct,
                                    "min_fill_fraction": scenario.min_fill_fraction,
                                    "exit_adverse_cents": scenario.exit_adverse_cents,
                                    "raw_signals": len(signals),
                                    "gated_signals": len(gated_signals),
                                    "orders": len(order_frame),
                                    **audit,
                                    **flatten_metrics(metrics),
                                }
                                row.update(strict_flags(row, args))
                                rows.append(row)
                                scenario_rows.append(row)
                                trade_key = f"{candidate_key}|{scenario_label}|{scenario.key}"
                                if should_keep_trades(row, args):
                                    trade_sets[trade_key] = trades
                            paired_rows.extend(pair_candidate_rows(scenario_rows, args))

    rows.sort(key=sort_row, reverse=True)
    paired_rows.sort(key=sort_paired, reverse=True)
    summary_csv = args.out_dir / "opening_drive_pullback_summary.csv"
    paired_csv = args.out_dir / "opening_drive_pullback_paired.csv"
    summary_json = args.out_dir / "opening_drive_pullback_summary.json"
    report_path = args.out_dir / "opening_drive_pullback_report.md"
    write_rows(summary_csv, rows)
    write_rows(paired_csv, paired_rows)

    trade_files: dict[str, str] = {}
    for paired in paired_rows[: max(0, int(args.write_top_trade_files))]:
        prefix = str(paired["candidate_key"])
        for key, trades in list(trade_sets.items()):
            if not key.startswith(prefix + "|full|fill3c"):
                continue
            path = args.out_dir / f"{safe_name(key)}_trades.csv"
            write_rows(path, trades)
            trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "signal_specs": len(signal_specs),
        "context_specs": len(context_specs),
        "candidates": total_candidates,
        "rows": len(rows),
        "paired_rows": len(paired_rows),
        "strict_3c_paired_passes": sum(1 for row in paired_rows if row["strict_3c_paired_pass"]),
        "five_c_paired_passes": sum(1 for row in paired_rows if row["five_c_paired_pass"]),
        "audit": {
            "opening_drive_uses_completed_early_rth_bars_only": True,
            "pullback_signal_uses_current_and_prior_rth_bars_only": True,
            "extended_context_thresholds_use_prior_sessions_only": True,
            "prior_after_features_shifted_to_next_decision_day": True,
            "pre60_features_known_by_0929_et": True,
            "limit_order_starts_at_signal_index_plus_one": True,
            "full_and_part010_paired": True,
            "three_c_and_five_c_fill_through_tested": True,
            "no_daily_best_score_quota": True,
            "no_future_function_added": True,
        },
        "gates": {
            "target_win_rate": args.target_win_rate,
            "min_validation_trades": args.min_validation_trades,
            "max_validation_drawdown": -abs(args.reference_dd) * float(args.max_validation_dd_multiple),
        },
        "top_paired_rows": paired_rows[:40],
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "paired_csv": str(paired_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
            "signal_audit": str(args.out_dir / "opening_drive_pullback_signal_audit.csv"),
            "context_audit": str(args.out_dir / "opening_drive_pullback_context_audit.csv"),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_signal_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for side in parse_str_csv(args.sides):
        if side not in {"long", "short"}:
            raise ValueError(f"Unsupported side: {side}")
        family = "opening_drive_pullback" if side == "long" else "opening_drive_failure"
        label = "opening_drive_pullback_long" if side == "long" else "opening_drive_fail_short"
        for drive_minutes in parse_int_csv(args.drive_minutes):
            for min_drive_return_pct in parse_float_csv(args.min_drive_return_pcts):
                for anchor in parse_str_csv(args.anchors):
                    for pullback_buffer_cents in parse_float_csv(args.pullback_buffer_cents):
                        for close_pos in parse_float_csv(args.close_positions):
                            specs.append(
                                {
                                    "name": (
                                        f"{label}"
                                        f"_d{drive_minutes}"
                                        f"_ret{int(round(min_drive_return_pct * 100)):03d}bp"
                                        f"_{anchor}"
                                        f"_buf{pullback_buffer_cents:g}c"
                                        f"_cp{close_pos:g}"
                                    ),
                                    "family": family,
                                    "side": side,
                                    "drive_minutes": drive_minutes,
                                    "min_drive_return_pct": min_drive_return_pct,
                                    "min_drive_close_pos": float(args.min_drive_close_pos),
                                    "anchor": anchor,
                                    "pullback_buffer_cents": pullback_buffer_cents,
                                    "close_pos": close_pos,
                                    "first_signal_per_session": bool(args.first_signal_per_session),
                                    "cutoff_minute": int(args.cutoff_minute),
                                }
                            )
    return specs


def build_context_specs(extended: pd.DataFrame, args: argparse.Namespace) -> list[dict[str, Any]]:
    columns = set(extended.columns)
    specs: list[dict[str, Any]] = []
    for item in parse_str_csv(args.context_specs):
        if item == "none":
            specs.append({"name": "none"})
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid context spec: {item}")
        feature, direction, quantile_raw = parts
        if feature not in columns:
            continue
        quantile = float(quantile_raw)
        specs.append(
            {
                "name": f"{feature}_{direction}_pastq{quantile:.2f}",
                "feature": feature,
                "direction": direction,
                "quantile": quantile,
            }
        )
    if not specs:
        raise RuntimeError("No context specs available.")
    return specs


def precompute_signals(sessions: dict[str, Any], specs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        rows: list[dict[str, Any]] = []
        for session_date, session in sorted(sessions.items()):
            rows.extend(opening_drive_pullback_signals(session, session_date, spec))
        out[str(spec["name"])] = rows
    return out


def opening_drive_pullback_signals(session: Any, session_date: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    drive_end_minute = RTH_START_MINUTE + int(spec["drive_minutes"])
    drive_indices = [idx for idx in range(len(session)) if int(session.minute[idx]) < drive_end_minute]
    if len(drive_indices) < max(3, int(spec["drive_minutes"]) - 2):
        return []
    first_idx = drive_indices[0]
    last_drive_idx = drive_indices[-1]
    rth_open = float(session.open[first_idx])
    drive_high = max(float(session.high[idx]) for idx in drive_indices)
    drive_low = min(float(session.low[idx]) for idx in drive_indices)
    drive_close = float(session.close[last_drive_idx])
    drive_range = max(drive_high - drive_low, 1e-9)
    drive_return_pct = (drive_close / rth_open - 1.0) * 100.0
    drive_close_pos = (drive_close - drive_low) / drive_range
    if drive_return_pct < float(spec["min_drive_return_pct"]):
        return []
    if drive_close_pos < float(spec["min_drive_close_pos"]):
        return []

    rows: list[dict[str, Any]] = []
    buffer = float(spec["pullback_buffer_cents"]) / 100.0
    close_pos_threshold = float(spec["close_pos"])
    cutoff_minute = int(spec["cutoff_minute"])
    anchor_name = str(spec["anchor"])
    side = str(spec["side"])
    for idx in range(last_drive_idx + 1, len(session) - 2):
        minute = int(session.minute[idx])
        if minute > cutoff_minute:
            break
        anchor = opening_anchor_value(session, idx, anchor_name, rth_open, drive_high, drive_low)
        low = float(session.low[idx])
        high = float(session.high[idx])
        close = float(session.close[idx])
        open_price = float(session.open[idx])
        bar_pos = close_position(session, idx)
        if side == "long":
            if min(float(session.low[j]) for j in range(last_drive_idx + 1, idx + 1)) < drive_low - 0.03:
                continue
            ok = low <= anchor + buffer and close >= anchor and close > open_price and bar_pos >= close_pos_threshold
        else:
            ok = high >= anchor - buffer and close <= anchor and close < open_price and bar_pos <= 1.0 - close_pos_threshold
        if ok:
            rows.append(
                {
                    "session_date": session_date,
                    "signal_name": spec["name"],
                    "family": spec["family"],
                    "side": side,
                    "signal_index": idx,
                    "signal_time": session.timestamp[idx],
                    "signal_minute": minute,
                    "signal_close": close,
                    "signal_bar_close_pos": bar_pos,
                    "drive_return_pct": drive_return_pct,
                    "drive_close_pos": drive_close_pos,
                    "drive_high": drive_high,
                    "drive_low": drive_low,
                    "pullback_anchor": anchor,
                }
            )
            if bool(spec.get("first_signal_per_session", False)):
                break
    return rows


def opening_anchor_value(
    session: Any,
    index: int,
    anchor: str,
    rth_open: float,
    drive_high: float,
    drive_low: float,
) -> float:
    if anchor == "vwap":
        return float(session.vwap[index])
    if anchor == "ema9":
        return float(session.ema[9][index])
    if anchor == "open":
        return rth_open
    if anchor == "drive_mid":
        return (drive_high + drive_low) / 2.0
    raise ValueError(f"Unsupported anchor: {anchor}")


def build_orders(
    signals: list[dict[str, Any]],
    signal_spec: dict[str, Any],
    context_spec: dict[str, Any],
    candidate_key: str,
    target: float,
    stop: float,
    max_hold: int,
    offset_cents: float,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    offset = offset_cents / 100.0
    for signal in signals:
        signal_close = float(signal["signal_close"])
        side = str(signal["side"])
        limit_price = round_cent(signal_close - offset) if side == "long" else round_cent(signal_close + offset)
        rows.append(
            {
                "strategy_key": candidate_key,
                "session_date": str(signal["session_date"]),
                "motif": str(signal_spec["family"]),
                "signal_name": str(signal_spec["name"]),
                "context_name": str(context_spec["name"]),
                "side": side,
                "signal_index": int(signal["signal_index"]),
                "signal_time": signal["signal_time"],
                "signal_close": signal_close,
                "limit_price": limit_price,
                "entry_timeout_bars": int(args.entry_timeout_bars),
                "wf_target_per_share": float(target),
                "wf_stop_per_share": float(stop),
                "wf_max_hold_minutes": int(max_hold),
                "wf_failure_exit_minutes": 0,
                "wf_failure_min_favorable": 0.0,
                "wf_lock_trigger": 0.0,
                "wf_lock_profit": 0.0,
                "wf_trail_start": 0.0,
                "wf_trail_distance": 0.0,
                "wf_position_scale": 1.0,
                "drive_return_pct": signal.get("drive_return_pct", ""),
                "drive_close_pos": signal.get("drive_close_pos", ""),
                "pullback_anchor": signal.get("pullback_anchor", ""),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["session_date", "signal_index", "limit_price"])
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def build_scenarios(args: argparse.Namespace) -> list[tuple[str, FillScenario]]:
    selected = {item.strip().lower() for item in str(args.participation_scenarios).split(",") if item.strip()}
    scenarios: list[tuple[str, FillScenario]] = []
    for fill in parse_float_csv(args.fill_through_cents):
        for exit_adv in parse_float_csv(args.exit_adverse_cents):
            if "full" in selected:
                scenarios.append(("full", FillScenario(fill, 100.0, 1.0, exit_adv)))
            if "part010" in selected:
                scenarios.append(("part010", FillScenario(fill, 0.10, 0.25, exit_adv)))
    return scenarios


def candidate_name(
    signal_spec: dict[str, Any],
    context_spec: dict[str, Any],
    target: float,
    stop: float,
    max_hold: int,
    offset: float,
) -> str:
    return "|".join(
        [
            str(signal_spec["name"]),
            str(context_spec["name"]),
            f"t{target:g}",
            f"s{stop:g}",
            f"h{max_hold:g}",
            f"po{offset:g}c",
        ]
    )


def strict_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    max_validation_dd = -abs(float(args.reference_dd)) * float(args.max_validation_dd_multiple)
    basic = (
        int(row.get("validation_trades", 0)) >= int(args.min_validation_trades)
        and float(row.get("validation_win_rate", 0.0)) >= float(args.target_win_rate)
        and float(row.get("validation_total_net_pnl", 0.0)) > 0.0
        and float(row.get("recent_total_net_pnl", 0.0)) > 0.0
    )
    return {
        "all_win_pass": float(row.get("all_win_rate", 0.0)) >= float(args.target_win_rate),
        "validation_dd_pass": float(row.get("validation_max_drawdown", 0.0)) >= max_validation_dd,
        "manufacturing_pass": basic,
        "strict_pass": (
            basic
            and float(row.get("all_win_rate", 0.0)) >= float(args.target_win_rate)
            and float(row.get("validation_max_drawdown", 0.0)) >= max_validation_dd
        ),
    }


def pair_candidate_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    by_stress: dict[tuple[float, float], dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_stress.setdefault((float(row["fill_through_cents"]), float(row["exit_adverse_cents"])), {})[
            str(row["scenario_label"])
        ] = row
    out: list[dict[str, Any]] = []
    for (fill, exit_adv), scenarios in by_stress.items():
        full = scenarios.get("full")
        part = scenarios.get("part010")
        if not full or not part:
            continue
        min_net = min(float(full["validation_total_net_pnl"]), float(part["validation_total_net_pnl"]))
        min_recent = min(float(full["recent_total_net_pnl"]), float(part["recent_total_net_pnl"]))
        min_trades = min(int(full["validation_trades"]), int(part["validation_trades"]))
        min_win = min(float(full["validation_win_rate"]), float(part["validation_win_rate"]))
        min_all_win = min(float(full["all_win_rate"]), float(part["all_win_rate"]))
        min_all_net = min(float(full["all_total_net_pnl"]), float(part["all_total_net_pnl"]))
        worst_dd = min(float(full["validation_max_drawdown"]), float(part["validation_max_drawdown"]))
        out.append(
            {
                "candidate_key": full["candidate_key"],
                "signal_name": full["signal_name"],
                "context_name": full["context_name"],
                "context_feature": full["context_feature"],
                "context_direction": full["context_direction"],
                "context_quantile": full["context_quantile"],
                "side": full["side"],
                "drive_minutes": full["drive_minutes"],
                "min_drive_return_pct": full["min_drive_return_pct"],
                "anchor": full["anchor"],
                "pullback_buffer_cents": full["pullback_buffer_cents"],
                "first_signal_per_session": full["first_signal_per_session"],
                "target_per_share": full["target_per_share"],
                "stop_per_share": full["stop_per_share"],
                "max_hold_minutes": full["max_hold_minutes"],
                "patient_offset_cents": full["patient_offset_cents"],
                "fill_through_cents": fill,
                "exit_adverse_cents": exit_adv,
                "full_trades": int(full["all_trades"]),
                "part010_trades": int(part["all_trades"]),
                "min_all_win_rate": min_all_win,
                "min_all_net_pnl": min_all_net,
                "min_validation_trades": min_trades,
                "min_validation_win_rate": min_win,
                "min_validation_net_pnl": min_net,
                "worst_validation_drawdown": worst_dd,
                "min_recent_net_pnl": min_recent,
                "strict_3c_paired_pass": (
                    bool(full["strict_pass"]) and bool(part["strict_pass"]) and fill == 3.0 and exit_adv == 3.0
                ),
                "five_c_paired_pass": (
                    bool(full["strict_pass"]) and bool(part["strict_pass"]) and fill == 5.0 and exit_adv == 3.0
                ),
                "paired_score": paired_score(min_net, min_recent, worst_dd, min_trades, min_all_win, min_all_net),
            }
        )
    return out


def paired_score(
    min_net: float,
    min_recent: float,
    worst_dd: float,
    min_trades: int,
    min_all_win: float,
    min_all_net: float,
) -> float:
    sample_penalty = max(0, 50 - int(min_trades)) * 50.0
    all_win_penalty = max(0.0, 0.60 - float(min_all_win)) * 2000.0
    all_net_bonus = min(1000.0, max(-1000.0, float(min_all_net))) * 0.2
    return round(
        (float(min_net) + 0.5 * float(min_recent) + all_net_bonus - sample_penalty - all_win_penalty)
        / max(abs(float(worst_dd)), 1.0),
        6,
    )


def should_keep_trades(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        str(row["scenario_label"]) == "full"
        and float(row["fill_through_cents"]) == 3.0
        and float(row["exit_adverse_cents"]) == 3.0
        and (bool(row.get("strict_pass", False)) or bool(row.get("manufacturing_pass", False)))
    )


def sort_row(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("strict_pass", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("all_win_rate", 0.0)),
        float(row.get("all_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        -abs(float(row.get("validation_max_drawdown", 0.0))),
    )


def sort_paired(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("strict_3c_paired_pass", False)),
        bool(row.get("five_c_paired_pass", False)),
        int(row.get("min_validation_trades", 0)) >= 50,
        float(row.get("paired_score", 0.0)),
        float(row.get("min_validation_net_pnl", 0.0)),
        float(row.get("min_recent_net_pnl", 0.0)),
    )


def signal_audit_rows(signals_by_spec: dict[str, list[dict[str, Any]]], specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        signals = signals_by_spec[str(spec["name"])]
        rows.append(
            {
                "signal_name": spec["name"],
                "drive_minutes": spec["drive_minutes"],
                "min_drive_return_pct": spec["min_drive_return_pct"],
                "side": spec["side"],
                "anchor": spec["anchor"],
                "pullback_buffer_cents": spec["pullback_buffer_cents"],
                "first_signal_per_session": spec["first_signal_per_session"],
                "close_pos": spec["close_pos"],
                "signals": len(signals),
                "sessions_with_signal": len({row["session_date"] for row in signals}),
            }
        )
    return rows


def parse_int_csv(value: str) -> list[int]:
    return [int(float(item.strip())) for item in str(value).split(",") if item.strip()]


def parse_str_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Opening-Drive Pullback Scan",
        "",
        "## Summary",
        "",
        f"- signal specs: {summary['signal_specs']}; context specs: {summary['context_specs']}",
        f"- candidates: {summary['candidates']}; rows: {summary['rows']}; paired rows: {summary['paired_rows']}",
        f"- strict 3c paired passes: {summary['strict_3c_paired_passes']}",
        f"- 5c paired passes: {summary['five_c_paired_passes']}",
        f"- validation drawdown gate: ${summary['gates']['max_validation_drawdown']:,.2f}",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        "",
        "## Top Paired Rows",
        "",
        "| rank | 3c pass | 5c pass | fill | signal | context | t/s/h | all win | all net | val trades | val win | val net | val DD | recent | score |",
        "|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_paired_rows"][:30], start=1):
        lines.append(
            f"| {index} | {bool(row['strict_3c_paired_pass'])} | {bool(row['five_c_paired_pass'])} | "
            f"{float(row['fill_through_cents']):.0f}c | `{row['signal_name']}` | `{row['context_name']}` | "
            f"{float(row['target_per_share']):.2f}/{float(row['stop_per_share']):.2f}/{int(row['max_hold_minutes'])} | "
            f"{float(row['min_all_win_rate']):.1%} | ${float(row['min_all_net_pnl']):,.2f} | "
            f"{int(row['min_validation_trades'])} | {float(row['min_validation_win_rate']):.1%} | "
            f"${float(row['min_validation_net_pnl']):,.2f} | ${float(row['worst_validation_drawdown']):,.2f} | "
            f"${float(row['min_recent_net_pnl']):,.2f} | {float(row['paired_score']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- opening drive uses completed early RTH bars only: `{summary['audit']['opening_drive_uses_completed_early_rth_bars_only']}`",
            f"- pullback signal uses current and prior RTH bars only: `{summary['audit']['pullback_signal_uses_current_and_prior_rth_bars_only']}`",
            f"- extended context thresholds use prior sessions only: `{summary['audit']['extended_context_thresholds_use_prior_sessions_only']}`",
            f"- full and part010 paired: `{summary['audit']['full_and_part010_paired']}`",
            f"- 3c and 5c fill-through tested: `{summary['audit']['three_c_and_five_c_fill_through_tested']}`",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- paired CSV: `{summary['outputs']['paired_csv']}`",
            f"- signal audit: `{summary['outputs']['signal_audit']}`",
            f"- context audit: `{summary['outputs']['context_audit']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
