from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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
from stress_tqqq_limit_fill_manufacturing import flatten_metrics, pass_flags, safe_name, summarize_scopes  # noqa: E402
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
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_open_trigger_scan_polygon_refresh_20260627_v1"

RTH_START_MINUTE = 9 * 60 + 30


@dataclass(frozen=True)
class Candidate:
    signal_spec: dict[str, Any]
    context_spec: dict[str, Any]
    target: float
    stop: float
    max_hold: int
    patient_offset_cents: float
    fill_through_cents: float
    exit_adverse_cents: float

    @property
    def key(self) -> str:
        return "|".join(
            [
                str(self.signal_spec["name"]),
                str(self.context_spec["name"]),
                f"t{self.target:g}",
                f"s{self.stop:g}",
                f"h{self.max_hold:g}",
                f"po{self.patient_offset_cents:g}c",
                f"fill{self.fill_through_cents:g}c",
                f"exitadv{self.exit_adverse_cents:g}c",
            ]
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan leak-safe TQQQ post-open trigger families with extended-hours context "
            "and side-aware patient limit entries."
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
    parser.add_argument("--targets", default="0.20,0.30,0.40,0.55")
    parser.add_argument("--stops", default="0.20,0.30,0.40,0.50")
    parser.add_argument("--max-holds", default="8,13,20")
    parser.add_argument("--patient-offset-cents", default="1,2,3,5")
    parser.add_argument("--fill-through-cents", default="2,3")
    parser.add_argument("--exit-adverse-cents", default="3")
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    parser.add_argument(
        "--families",
        default="",
        help="Optional comma-separated signal families to include.",
    )
    parser.add_argument(
        "--sides",
        default="",
        help="Optional comma-separated sides to include.",
    )
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extended = load_extended_features(args.extended_features)
    signal_specs = filter_signal_specs(build_signal_specs(), args.families, args.sides)
    if not signal_specs:
        raise RuntimeError("No signal specs left after --families/--sides filtering.")
    signals_by_spec = precompute_signals(sessions, signal_specs, extended)
    context_specs = build_context_specs(extended)
    context_flags, context_audit = build_context_flags(
        extended,
        context_specs,
        sorted(sessions),
        min_history=args.context_min_history,
        window=args.context_window,
    )

    candidates = [
        Candidate(
            signal_spec=signal_spec,
            context_spec=context_spec,
            target=target,
            stop=stop,
            max_hold=max_hold,
            patient_offset_cents=patient_offset,
            fill_through_cents=fill_through,
            exit_adverse_cents=exit_adverse,
        )
        for signal_spec in signal_specs
        for context_spec in context_specs
        for target in parse_float_csv(args.targets)
        for stop in parse_float_csv(args.stops)
        for max_hold in parse_int_csv(args.max_holds)
        for patient_offset in parse_float_csv(args.patient_offset_cents)
        for fill_through in parse_float_csv(args.fill_through_cents)
        for exit_adverse in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    candidate_trades: dict[str, list[dict[str, Any]]] = {}
    for idx, candidate in enumerate(candidates, start=1):
        if idx == 1 or idx % 2000 == 0:
            print(f"evaluating {idx}/{len(candidates)}", flush=True)
        signals = signals_by_spec[candidate.signal_spec["name"]]
        gated = [
            signal
            for signal in signals
            if context_flags[candidate.context_spec["name"]].get(str(signal["session_date"]), False)
        ]
        trades, audit = simulate_candidate(gated, sessions, candidate, args)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = {
            "candidate_key": candidate.key,
            "signal_name": candidate.signal_spec["name"],
            "family": candidate.signal_spec["family"],
            "side": candidate.signal_spec["side"],
            "context_name": candidate.context_spec["name"],
            "context_feature": candidate.context_spec.get("feature", ""),
            "context_direction": candidate.context_spec.get("direction", ""),
            "context_quantile": candidate.context_spec.get("quantile", ""),
            "target_per_share": candidate.target,
            "stop_per_share": candidate.stop,
            "max_hold_minutes": candidate.max_hold,
            "patient_offset_cents": candidate.patient_offset_cents,
            "fill_through_cents": candidate.fill_through_cents,
            "exit_adverse_cents": candidate.exit_adverse_cents,
            "raw_signals": len(signals),
            "gated_signals": len(gated),
            **audit,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        row["research_pass"] = research_pass(row)
        row["robust_pass"] = robust_pass(row, args)
        rows.append(row)
        if row["manufacturing_pass"] or row["research_pass"] or len(candidate_trades) < int(args.write_top_trade_files):
            candidate_trades[candidate.key] = trades

    rows.sort(key=scan_sort_key, reverse=True)
    summary_csv = args.out_dir / "extended_open_trigger_summary.csv"
    summary_json = args.out_dir / "extended_open_trigger_summary.json"
    report_path = args.out_dir / "extended_open_trigger_report.md"
    signal_audit_csv = args.out_dir / "extended_open_trigger_signal_audit.csv"
    context_audit_csv = args.out_dir / "extended_open_trigger_context_audit.csv"
    write_rows(summary_csv, rows)
    write_rows(signal_audit_csv, signal_audit_rows(signals_by_spec, signal_specs))
    write_rows(context_audit_csv, context_audit)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = str(row["candidate_key"])
        if key not in candidate_trades:
            candidate = find_candidate(candidates, key)
            signals = signals_by_spec[candidate.signal_spec["name"]]
            gated = [
                signal
                for signal in signals
                if context_flags[candidate.context_spec["name"]].get(str(signal["session_date"]), False)
            ]
            candidate_trades[key] = simulate_candidate(gated, sessions, candidate, args)[0]
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, candidate_trades[key])
        trade_files[key] = str(path)

    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "signal_specs": len(signal_specs),
        "context_specs": len(context_specs),
        "candidates": len(candidates),
        "manufacturing_passes": sum(1 for row in rows if row["manufacturing_pass"]),
        "robust_passes": sum(1 for row in rows if row["robust_pass"]),
        "research_passes": sum(1 for row in rows if row["research_pass"]),
        "audit": {
            "extended_context_thresholds_use_prior_sessions_only": True,
            "post_open_signals_use_bar_data_through_signal_index_only": True,
            "limit_order_starts_at_signal_index_plus_one": True,
            "side_aware_patient_limit": True,
            "limit_only_entries": True,
            "fill_through_queue_proxy": True,
            "exit_adverse_stress_applied": True,
            "no_daily_best_score_quota": True,
            "chronological_single_account_non_overlap": True,
            "no_future_function_added": True,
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
            "signal_audit_csv": str(signal_audit_csv),
            "context_audit_csv": str(context_audit_csv),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_extended_features(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values("session_date").reset_index(drop=True)


def build_signal_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for side in ("long", "short"):
        for anchor in ("vwap", "ema9"):
            for lookback in (5, 10):
                for close_pos in (0.58, 0.68):
                    specs.append(
                        {
                            "name": f"reclaim_{side}_{anchor}_lb{lookback}_cp{close_pos:g}",
                            "family": "pullback_reclaim",
                            "side": side,
                            "anchor": anchor,
                            "lookback": lookback,
                            "close_pos": close_pos,
                            "start_minute": 9 * 60 + 45,
                            "cutoff_minute": 11 * 60 + 30,
                        }
                    )
    for side in ("long", "short"):
        for opening_minutes in (15, 30):
            for break_buffer in (0.0, 0.03):
                for close_pos in (0.55, 0.65):
                    specs.append(
                        {
                            "name": (
                                f"failed_or_{side}_or{opening_minutes}_buf{break_buffer:g}_cp{close_pos:g}"
                            ),
                            "family": "failed_opening_range_break",
                            "side": side,
                            "opening_minutes": opening_minutes,
                            "break_buffer": break_buffer,
                            "close_pos": close_pos,
                            "start_minute": RTH_START_MINUTE + opening_minutes,
                            "cutoff_minute": 11 * 60 + 30,
                        }
                    )
    for side in ("long", "short"):
        for lookback in (10, 15):
            for max_range_frac in (0.25, 0.35):
                for close_pos in (0.55, 0.65):
                    specs.append(
                        {
                            "name": f"compression_break_{side}_lb{lookback}_f{max_range_frac:g}_cp{close_pos:g}",
                            "family": "range_compression_break",
                            "side": side,
                            "lookback": lookback,
                            "max_range_frac": max_range_frac,
                            "close_pos": close_pos,
                            "start_minute": 10 * 60,
                            "cutoff_minute": 12 * 60,
                        }
                    )
    for side in ("long", "short"):
        for level_source in ("pre60", "prior_after"):
            for buffer_cents in (0.0, 3.0):
                for min_wick_cents in (0.0, 3.0):
                    specs.append(
                        {
                            "name": (
                                f"ext_sweep_reversal_{side}_{level_source}_"
                                f"buf{buffer_cents:g}c_wick{min_wick_cents:g}c"
                            ),
                            "family": "extended_level_sweep_reversal",
                            "side": side,
                            "level_source": level_source,
                            "buffer_cents": buffer_cents,
                            "min_wick_cents": min_wick_cents,
                            "close_pos": 0.60,
                            "start_minute": 9 * 60 + 35,
                            "cutoff_minute": 11 * 60 + 30,
                        }
                    )
    for side in ("long", "short"):
        for level_source in ("pre60", "prior_after"):
            for buffer_cents in (0.0, 3.0):
                for min_wick_cents in (0.0, 3.0):
                    for confirm_cents in (0.0, 3.0):
                        specs.append(
                            {
                                "name": (
                                    f"ext_sweep_follow_{side}_{level_source}_"
                                    f"buf{buffer_cents:g}c_wick{min_wick_cents:g}c_"
                                    f"conf{confirm_cents:g}c"
                                ),
                                "family": "extended_level_sweep_followthrough",
                                "side": side,
                                "level_source": level_source,
                                "buffer_cents": buffer_cents,
                                "min_wick_cents": min_wick_cents,
                                "confirm_cents": confirm_cents,
                                "sweep_close_pos": 0.55,
                                "confirm_close_pos": 0.60,
                                "start_minute": 9 * 60 + 36,
                                "cutoff_minute": 11 * 60 + 30,
                            }
                        )
    return specs


def filter_signal_specs(specs: list[dict[str, Any]], families: str, sides: str) -> list[dict[str, Any]]:
    family_set = {item.strip() for item in families.split(",") if item.strip()}
    side_set = {item.strip() for item in sides.split(",") if item.strip()}
    out = []
    for spec in specs:
        if family_set and str(spec["family"]) not in family_set:
            continue
        if side_set and str(spec["side"]) not in side_set:
            continue
        out.append(spec)
    return out


def build_context_specs(extended: pd.DataFrame) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [{"name": "none"}]
    raw_specs = [
        ("tqqq_path_pre60_range_pct", "high", 0.50),
        ("tqqq_path_pre60_range_pct", "high", 0.65),
        ("tqqq_path_pre60_realized_vol", "high", 0.50),
        ("tqqq_path_pre60_realized_vol", "high", 0.65),
        ("qqq_path_pre60_realized_vol", "high", 0.50),
        ("qqq_path_pre60_realized_vol", "high", 0.65),
        ("tqqq_path_prior_after_range_pct", "low", 0.50),
        ("tqqq_path_prior_after_range_pct", "low", 0.65),
        ("tqqq_path_prior_after_range_pct", "high", 0.50),
        ("tqqq_path_prior_after_range_pct", "high", 0.65),
        ("tqqq_path_prior_after_range_pct", "high", 0.80),
        ("tqqq_path_pre_high_time_pos", "low", 0.20),
        ("tqqq_path_pre_high_time_pos", "low", 0.35),
        ("uvxy_path_pre60_range_pct", "high", 0.50),
        ("uvxy_path_pre60_return_pct", "high", 0.80),
    ]
    columns = set(extended.columns)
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


def build_context_flags(
    extended: pd.DataFrame,
    specs: list[dict[str, Any]],
    session_dates: list[str],
    *,
    min_history: int,
    window: int,
) -> tuple[dict[str, dict[str, bool]], list[dict[str, Any]]]:
    by_date = extended.set_index("session_date", drop=False)
    flags: dict[str, dict[str, bool]] = {}
    audit_rows: list[dict[str, Any]] = []
    for spec in specs:
        name = str(spec["name"])
        if name == "none":
            flags[name] = {session_date: True for session_date in session_dates}
            audit_rows.append(
                {
                    "context_name": name,
                    "feature": "",
                    "direction": "",
                    "quantile": "",
                    "pass_sessions": len(session_dates),
                    "threshold_ready_sessions": len(session_dates),
                    "missing_value_sessions": 0,
                }
            )
            continue
        feature = str(spec["feature"])
        direction = str(spec["direction"])
        quantile = float(spec["quantile"])
        values = pd.to_numeric(by_date[feature], errors="coerce") if feature in by_date else pd.Series(dtype=float)
        pass_by_date: dict[str, bool] = {}
        threshold_ready = 0
        missing_values = 0
        for idx, session_date in enumerate(session_dates):
            if session_date not in by_date.index:
                missing_values += 1
                pass_by_date[session_date] = False
                continue
            history_dates = session_dates[max(0, idx - window) : idx]
            history = values.reindex(history_dates).dropna()
            current = pd.to_numeric(pd.Series([by_date.at[session_date, feature]]), errors="coerce").iloc[0]
            if pd.isna(current) or not math.isfinite(float(current)):
                missing_values += 1
                pass_by_date[session_date] = False
                continue
            if len(history) < min_history:
                pass_by_date[session_date] = False
                continue
            threshold_ready += 1
            threshold = float(history.quantile(quantile))
            if direction == "high":
                pass_by_date[session_date] = float(current) >= threshold
            elif direction == "low":
                pass_by_date[session_date] = float(current) <= threshold
            else:
                raise ValueError(f"Unsupported context direction: {direction}")
        flags[name] = pass_by_date
        audit_rows.append(
            {
                "context_name": name,
                "feature": feature,
                "direction": direction,
                "quantile": quantile,
                "pass_sessions": sum(pass_by_date.values()),
                "threshold_ready_sessions": threshold_ready,
                "missing_value_sessions": missing_values,
            }
        )
    return flags, audit_rows


def precompute_signals(
    sessions: dict[str, Any],
    specs: list[dict[str, Any]],
    extended: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    extended_by_date = extended.set_index("session_date", drop=False)
    for spec in specs:
        rows: list[dict[str, Any]] = []
        for session_date, session in sorted(sessions.items()):
            ext_row = extended_by_date.loc[session_date].to_dict() if session_date in extended_by_date.index else {}
            rows.extend(generate_signals(session, session_date, spec, ext_row))
        out[str(spec["name"])] = rows
    return out


def generate_signals(
    session: Any,
    session_date: str,
    spec: dict[str, Any],
    ext_row: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    family = str(spec["family"])
    if family == "pullback_reclaim":
        return pullback_reclaim_signals(session, session_date, spec)
    if family == "failed_opening_range_break":
        return failed_opening_range_signals(session, session_date, spec)
    if family == "range_compression_break":
        return range_compression_signals(session, session_date, spec)
    if family == "extended_level_sweep_reversal":
        return extended_level_sweep_reversal_signals(session, session_date, spec, ext_row or {})
    if family == "extended_level_sweep_followthrough":
        return extended_level_sweep_followthrough_signals(session, session_date, spec, ext_row or {})
    raise ValueError(f"Unsupported signal family: {family}")


def pullback_reclaim_signals(session: Any, session_date: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    side = str(spec["side"])
    lookback = int(spec["lookback"])
    close_pos_threshold = float(spec["close_pos"])
    anchor_name = str(spec["anchor"])
    for i in valid_signal_indices(session, spec):
        if i <= lookback:
            continue
        close = float(session.close[i])
        prev_close = float(session.close[i - 1])
        anchor = anchor_value(session, anchor_name, i)
        prev_anchor = anchor_value(session, anchor_name, i - 1)
        bar_pos = close_position(session, i)
        lo = min(float(item) for item in session.low[i - lookback + 1 : i + 1])
        hi = max(float(item) for item in session.high[i - lookback + 1 : i + 1])
        if side == "long":
            ok = (
                prev_close <= prev_anchor
                and close > anchor
                and lo <= anchor
                and bar_pos >= close_pos_threshold
                and close > float(session.open[i])
            )
        else:
            ok = (
                prev_close >= prev_anchor
                and close < anchor
                and hi >= anchor
                and bar_pos <= 1.0 - close_pos_threshold
                and close < float(session.open[i])
            )
        if ok:
            rows.append(signal_row(session, session_date, i, spec, extra={"anchor_value": anchor}))
    return rows


def failed_opening_range_signals(session: Any, session_date: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    side = str(spec["side"])
    opening_minutes = int(spec["opening_minutes"])
    if len(session) <= opening_minutes + 2:
        return rows
    or_high = max(float(item) for item in session.high[:opening_minutes])
    or_low = min(float(item) for item in session.low[:opening_minutes])
    break_buffer = float(spec["break_buffer"])
    close_pos_threshold = float(spec["close_pos"])
    for i in valid_signal_indices(session, spec):
        if i < opening_minutes:
            continue
        close = float(session.close[i])
        bar_pos = close_position(session, i)
        if side == "short":
            ok = (
                float(session.high[i]) >= or_high + break_buffer
                and close < or_high
                and bar_pos <= 1.0 - close_pos_threshold
            )
        else:
            ok = (
                float(session.low[i]) <= or_low - break_buffer
                and close > or_low
                and bar_pos >= close_pos_threshold
            )
        if ok:
            rows.append(signal_row(session, session_date, i, spec, extra={"or_high": or_high, "or_low": or_low}))
    return rows


def range_compression_signals(session: Any, session_date: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    side = str(spec["side"])
    lookback = int(spec["lookback"])
    close_pos_threshold = float(spec["close_pos"])
    if len(session) <= 35:
        return rows
    opening_range = max(float(item) for item in session.high[:30]) - min(float(item) for item in session.low[:30])
    if opening_range <= 0:
        return rows
    for i in valid_signal_indices(session, spec):
        if i <= lookback + 30:
            continue
        prior_high = max(float(item) for item in session.high[i - lookback : i])
        prior_low = min(float(item) for item in session.low[i - lookback : i])
        prior_range = prior_high - prior_low
        if prior_range > opening_range * float(spec["max_range_frac"]):
            continue
        close = float(session.close[i])
        bar_pos = close_position(session, i)
        if side == "long":
            ok = close > prior_high and bar_pos >= close_pos_threshold
        else:
            ok = close < prior_low and bar_pos <= 1.0 - close_pos_threshold
        if ok:
            rows.append(
                signal_row(
                    session,
                    session_date,
                    i,
                    spec,
                    extra={"prior_range": prior_range, "opening_range_30": opening_range},
                )
            )
    return rows


def extended_level_sweep_reversal_signals(
    session: Any,
    session_date: str,
    spec: dict[str, Any],
    ext_row: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    side = str(spec["side"])
    level_source = str(spec["level_source"])
    if side == "long":
        level_key = f"tqqq_{level_source}_low"
    else:
        level_key = f"tqqq_{level_source}_high"
    level = safe_float(ext_row.get(level_key))
    if level is None:
        return rows
    buffer_price = float(spec["buffer_cents"]) / 100.0
    min_wick = float(spec["min_wick_cents"]) / 100.0
    close_pos_threshold = float(spec["close_pos"])
    for i in valid_signal_indices(session, spec):
        open_ = float(session.open[i])
        close = float(session.close[i])
        high = float(session.high[i])
        low = float(session.low[i])
        bar_pos = close_position(session, i)
        if side == "long":
            lower_wick = min(open_, close) - low
            ok = (
                low <= level - buffer_price
                and close > level
                and close >= open_
                and lower_wick >= min_wick
                and bar_pos >= close_pos_threshold
            )
        else:
            upper_wick = high - max(open_, close)
            ok = (
                high >= level + buffer_price
                and close < level
                and close <= open_
                and upper_wick >= min_wick
                and bar_pos <= 1.0 - close_pos_threshold
            )
        if ok:
            rows.append(
                signal_row(
                    session,
                    session_date,
                    i,
                    spec,
                    extra={
                        "extended_level_source": level_source,
                        "extended_level_key": level_key,
                        "extended_level": level,
                        "extended_level_distance": close - level,
                    },
                )
            )
    return rows


def extended_level_sweep_followthrough_signals(
    session: Any,
    session_date: str,
    spec: dict[str, Any],
    ext_row: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    side = str(spec["side"])
    level_source = str(spec["level_source"])
    if side == "long":
        level_key = f"tqqq_{level_source}_low"
    else:
        level_key = f"tqqq_{level_source}_high"
    level = safe_float(ext_row.get(level_key))
    if level is None:
        return rows
    buffer_price = float(spec["buffer_cents"]) / 100.0
    min_wick = float(spec["min_wick_cents"]) / 100.0
    confirm_price = float(spec["confirm_cents"]) / 100.0
    sweep_close_pos = float(spec["sweep_close_pos"])
    confirm_close_pos = float(spec["confirm_close_pos"])
    for i in valid_signal_indices(session, spec):
        sweep_index = i - 1
        if sweep_index < 0:
            continue
        sweep_open = float(session.open[sweep_index])
        sweep_close = float(session.close[sweep_index])
        sweep_high = float(session.high[sweep_index])
        sweep_low = float(session.low[sweep_index])
        sweep_bar_pos = close_position(session, sweep_index)
        confirm_open = float(session.open[i])
        confirm_close = float(session.close[i])
        confirm_bar_pos = close_position(session, i)
        if side == "long":
            lower_wick = min(sweep_open, sweep_close) - sweep_low
            sweep_ok = (
                sweep_low <= level - buffer_price
                and sweep_close > level
                and sweep_close >= sweep_open
                and lower_wick >= min_wick
                and sweep_bar_pos >= sweep_close_pos
            )
            confirm_ok = (
                confirm_close > sweep_high + confirm_price
                and confirm_close >= confirm_open
                and confirm_bar_pos >= confirm_close_pos
            )
        else:
            upper_wick = sweep_high - max(sweep_open, sweep_close)
            sweep_ok = (
                sweep_high >= level + buffer_price
                and sweep_close < level
                and sweep_close <= sweep_open
                and upper_wick >= min_wick
                and sweep_bar_pos <= 1.0 - sweep_close_pos
            )
            confirm_ok = (
                confirm_close < sweep_low - confirm_price
                and confirm_close <= confirm_open
                and confirm_bar_pos <= 1.0 - confirm_close_pos
            )
        if sweep_ok and confirm_ok:
            rows.append(
                signal_row(
                    session,
                    session_date,
                    i,
                    spec,
                    extra={
                        "extended_level_source": level_source,
                        "extended_level_key": level_key,
                        "extended_level": level,
                        "extended_level_distance": confirm_close - level,
                        "sweep_index": sweep_index,
                        "sweep_time": session.timestamp[sweep_index],
                        "sweep_close": sweep_close,
                    },
                )
            )
    return rows


def valid_signal_indices(session: Any, spec: dict[str, Any]) -> range:
    start_minute = int(spec["start_minute"])
    cutoff_minute = int(spec["cutoff_minute"])
    start = 1
    while start < len(session) - 2 and int(session.minute[start]) < start_minute:
        start += 1
    end = start
    while end < len(session) - 2 and int(session.minute[end + 1]) <= cutoff_minute:
        end += 1
    if end < start:
        return range(0, 0)
    return range(start, end + 1)


def signal_row(
    session: Any,
    session_date: str,
    index: int,
    spec: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "session_date": session_date,
        "signal_name": spec["name"],
        "family": spec["family"],
        "side": spec["side"],
        "signal_index": index,
        "signal_time": session.timestamp[index],
        "signal_minute": int(session.minute[index]),
        "signal_close": float(session.close[index]),
        "signal_bar_close_pos": close_position(session, index),
    }
    if extra:
        row.update(extra)
    return row


def simulate_candidate(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    candidate: Candidate,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    attempted = 0
    filled_orders = 0
    missed_no_touch = 0
    missed_after_touch = 0
    blocked_overlap = 0
    skipped_liquidity = 0
    desired_total = 0
    filled_total = 0

    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for signal in signals:
        by_session[str(signal["session_date"])].append(signal)

    for session_date in sorted(by_session):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for signal in sorted(by_session[session_date], key=lambda row: int(row["signal_index"])):
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                break
            attempted += 1
            signal_index = int(signal["signal_index"])
            if signal_index <= last_exit:
                blocked_overlap += 1
                continue
            result = simulate_signal(session, signal, candidate, args, equity, daily_net)
            if result["status"] == "missed_no_touch":
                missed_no_touch += 1
                continue
            if result["status"] == "missed_after_touch":
                missed_after_touch += 1
                continue
            if result["status"] == "skipped_liquidity":
                skipped_liquidity += 1
                desired_total += int(result["desired_shares"])
                continue
            trade = result["trade"]
            filled_orders += 1
            desired_total += int(trade["desired_shares"])
            filled_total += int(trade["shares"])
            trades.append(trade)
            equity = float(trade["equity_after"])
            daily_net += float(trade["net_pnl"])
            daily_count += 1
            last_exit = int(trade["exit_index"])

    return trades, {
        "attempted_orders": attempted,
        "filled_orders": filled_orders,
        "missed_no_touch_orders": missed_no_touch,
        "missed_after_touch_orders": missed_after_touch,
        "blocked_overlap_orders": blocked_overlap,
        "skipped_liquidity_orders": skipped_liquidity,
        "desired_shares_total": desired_total,
        "filled_shares_total": filled_total,
        "avg_fill_fraction": filled_total / desired_total if desired_total else 0.0,
        "partial_fill_orders": 0,
        "trade_through_fill_orders": filled_orders,
        "stochastic_touch_fill_orders": 0,
    }


def simulate_signal(
    session: Any,
    signal: dict[str, Any],
    candidate: Candidate,
    args: argparse.Namespace,
    equity_before: float,
    daily_net: float,
) -> dict[str, Any]:
    side = str(signal["side"])
    signal_index = int(signal["signal_index"])
    limit_price = side_aware_limit(float(signal["signal_close"]), side, candidate.patient_offset_cents)
    fill = find_fill(
        session,
        signal_index,
        side=side,
        limit_price=limit_price,
        fill_through_cents=candidate.fill_through_cents,
        ttl_bars=int(args.entry_timeout_bars),
    )
    if fill is None:
        touched = touched_during_ttl(session, signal_index, side, limit_price, int(args.entry_timeout_bars))
        return {"status": "missed_after_touch" if touched else "missed_no_touch"}
    fill_index = fill

    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2.0 * commission_side
    remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(candidate.stop + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + commission_side, 1e-9))
    desired_shares = max(0, min(max_risk_shares, max_capital_shares))
    if desired_shares <= 0:
        return {"status": "skipped_liquidity", "desired_shares": desired_shares}

    if side == "long":
        initial_stop = round_cent(limit_price - candidate.stop)
        target = round_cent(limit_price + candidate.target)
    else:
        initial_stop = round_cent(limit_price + candidate.stop)
        target = round_cent(limit_price - candidate.target)

    max_exit_index = min(len(session) - 1, fill_index + int(candidate.max_hold))
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(fill_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if index > fill_index:
            if side == "long" and open_price <= initial_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= initial_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break
        if side == "long":
            stop_hit = float(session.low[index]) <= initial_stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= initial_stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = initial_stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = initial_stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break

    adverse = candidate.exit_adverse_cents / 100.0
    stressed_exit = exit_price - adverse if side == "long" else exit_price + adverse
    gross_per_share = stressed_exit - limit_price if side == "long" else limit_price - stressed_exit
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * desired_shares
    equity_after = equity_before + net_pnl
    return {
        "status": "filled",
        "trade": {
            "strategy_key": candidate.key,
            "session_date": str(signal["session_date"]),
            "motif": candidate.signal_spec["family"],
            "signal_name": candidate.signal_spec["name"],
            "context_name": candidate.context_spec["name"],
            "side": side,
            "entry_index": fill_index,
            "exit_index": exit_index,
            "entry_time": session.timestamp[fill_index],
            "exit_time": session.timestamp[exit_index],
            "entry": round(limit_price, 6),
            "raw_exit": round(exit_price, 6),
            "exit": round(stressed_exit, 6),
            "stop": round(initial_stop, 6),
            "target": round(target, 6),
            "gross_per_share": round(gross_per_share, 6),
            "commission_per_share": round(commission_per_share, 6),
            "net_per_share": round(net_per_share, 6),
            "desired_shares": desired_shares,
            "shares": desired_shares,
            "fill_fraction": 1.0,
            "fill_bar_volume": float(session.volume[fill_index]) if session.volume is not None else 0.0,
            "notional": round(limit_price * desired_shares, 2),
            "equity_before": round(equity_before, 6),
            "equity_after": round(equity_after, 6),
            "net_pnl": round(net_pnl, 6),
            "outcome": outcome,
            "hold_minutes": max(0, exit_index - fill_index),
            "signal_index": int(signal["signal_index"]),
            "signal_time": signal["signal_time"],
            "signal_close": round(float(signal["signal_close"]), 6),
            "patient_offset_cents": candidate.patient_offset_cents,
            "fill_through_cents": candidate.fill_through_cents,
            "exit_adverse_cents": candidate.exit_adverse_cents,
            "target_per_share": candidate.target,
            "stop_per_share": candidate.stop,
            "max_hold_minutes": candidate.max_hold,
            "candidate_key": candidate.key,
        },
    }


def side_aware_limit(signal_close: float, side: str, patient_offset_cents: float) -> float:
    offset = patient_offset_cents / 100.0
    if side == "short":
        return round_cent(signal_close + offset)
    return round_cent(signal_close - offset)


def find_fill(
    session: Any,
    signal_index: int,
    *,
    side: str,
    limit_price: float,
    fill_through_cents: float,
    ttl_bars: int,
) -> int | None:
    through = fill_through_cents / 100.0
    for index in range(signal_index + 1, min(len(session), signal_index + ttl_bars + 1)):
        if side == "long" and float(session.low[index]) <= limit_price - through:
            return index
        if side == "short" and float(session.high[index]) >= limit_price + through:
            return index
    return None


def touched_during_ttl(session: Any, signal_index: int, side: str, limit_price: float, ttl_bars: int) -> bool:
    for index in range(signal_index + 1, min(len(session), signal_index + ttl_bars + 1)):
        if side == "long" and float(session.low[index]) <= limit_price:
            return True
        if side == "short" and float(session.high[index]) >= limit_price:
            return True
    return False


def anchor_value(session: Any, anchor: str, index: int) -> float:
    if anchor == "vwap":
        return float(session.vwap[index])
    if anchor == "ema9":
        return float(session.ema[9][index])
    raise ValueError(f"Unsupported anchor: {anchor}")


def close_position(session: Any, index: int) -> float:
    high = float(session.high[index])
    low = float(session.low[index])
    if high <= low:
        return 0.5
    return (float(session.close[index]) - low) / (high - low)


def safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def signal_audit_rows(signals_by_spec: dict[str, list[dict[str, Any]]], specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        signals = signals_by_spec[str(spec["name"])]
        rows.append(
            {
                "signal_name": spec["name"],
                "family": spec["family"],
                "side": spec["side"],
                "signals": len(signals),
                "sessions_with_signal": len({row["session_date"] for row in signals}),
            }
        )
    return rows


def research_pass(row: dict[str, Any]) -> bool:
    return (
        int(row["validation_trades"]) >= 35
        and float(row["validation_win_rate"]) >= 0.57
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["recent_total_net_pnl"]) > -250.0
    )


def robust_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        bool(row["manufacturing_pass"])
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["all_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
    )


def scan_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_dd = abs(float(row["validation_max_drawdown"]))
    return (
        bool(row["robust_pass"]),
        bool(row["manufacturing_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]) / max(validation_dd, 1.0),
        float(row["validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        -int(row["missed_no_touch_orders"]) - int(row["missed_after_touch_orders"]),
    )


def find_candidate(candidates: list[Candidate], key: str) -> Candidate:
    for candidate in candidates:
        if candidate.key == key:
            return candidate
    raise KeyError(key)


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Extended Open Trigger Scan",
        "",
        "## Summary",
        "",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: `{summary['split_date']}`; recent start: `{summary['recent_start']}`",
        f"- signal specs: {summary['signal_specs']}; context specs: {summary['context_specs']}; candidates: {summary['candidates']}",
        f"- validation/recent passes: {summary['manufacturing_passes']}; robust passes: {summary['robust_passes']}; research passes: {summary['research_passes']}",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        "",
        "## Assumptions",
        "",
        f"- initial capital: `${summary['assumptions']['initial_capital']:,.2f}`",
        f"- fee: `${summary['assumptions']['commission_per_share_side']:.2f}/share/side`",
        f"- daily loss limit: `${summary['assumptions']['daily_loss_limit']:,.2f}`",
        f"- entry: side-aware patient limit, eligible from `signal_index + 1` only",
        f"- queue proxy: deterministic fill-through; exit adverse stress included",
        "- no daily best-score quota; signals are replayed chronologically with one cash account",
        "",
        "## Top Rows",
        "",
        "| rank | robust | val/recent | research | signal | context | side | t/s/h | limit | fill | all net | valid trades | valid win | valid net | recent net |",
        "|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"][:25], start=1):
        lines.append(
            f"| {index} | {row['robust_pass']} | {row['manufacturing_pass']} | {row['research_pass']} | "
            f"`{row['signal_name']}` | `{row['context_name']}` | `{row['side']}` | "
            f"{row['target_per_share']:.2f}/{row['stop_per_share']:.2f}/{row['max_hold_minutes']} | "
            f"{row['patient_offset_cents']:.0f}c | {row['fill_through_cents']:.0f}c | "
            f"${row['all_total_net_pnl']:,.2f} | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Extended context thresholds are rolling prior-session quantiles; the current session is excluded.",
            "- Trigger conditions use only the signal bar and earlier RTH bars.",
            "- Limit fill search starts after the signal bar.",
            "- Long patient limit = signal close minus offset; short patient limit = signal close plus offset.",
            "- Same-bar target/stop ambiguity exits at the stop.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- signal audit CSV: `{summary['outputs']['signal_audit_csv']}`",
            f"- context audit CSV: `{summary['outputs']['context_audit_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    if summary["trade_files"]:
        lines.extend(["", "## Top Trade Files", ""])
        for key, value in summary["trade_files"].items():
            lines.append(f"- `{key}`: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
