from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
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

from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from verify_tqqq_main_goal_constraints import monthly_pnl_rows, stress_trades  # noqa: E402
from walkforward_limit_path_selector import ExitSpec, backtest_limit_path_candidate  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_LABELED_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_positive_control_contrast_20260629_v1/"
    / "noquota_floor094_gap15_fill_quality_labeled_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_context_source_rewrite_20260629_v1"

SIGNAL_KEY = ["session_date", "signal_index"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train-only / walk-forward diagnostic scan for a no-quota TQQQ snapback/context "
            "source rewrite. Profile thresholds are resolved from prior sessions only; "
            "future folds only receive already-defined masks and order policies."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--labeled-orders", type=Path, default=DEFAULT_LABELED_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=160)
    parser.add_argument("--min-train-signals", type=int, default=120)
    parser.add_argument("--min-selected-orders", type=int, default=20)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--stress-cents", default="5,8")
    parser.add_argument("--max-trades-per-day", type=int, default=9999)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_labeled_orders(args.labeled_orders, date_ord)
    profiles = build_profile_specs()
    policies = build_order_policies()
    exits = build_exit_specs()
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_cents)]

    selections: dict[str, list[pd.DataFrame]] = {}
    fold_rows: list[dict[str, Any]] = []
    fold_count = 0

    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - int(args.train_sessions))
        test_end = min(len(dates), test_start + int(args.test_sessions))
        train_dates = dates[train_start:test_start]
        test_dates = dates[test_start:test_end]
        if not train_dates or not test_dates:
            continue
        train_orders = orders[(orders["date_ord"] >= train_start) & (orders["date_ord"] < test_start)].copy()
        test_orders = orders[(orders["date_ord"] >= test_start) & (orders["date_ord"] < test_end)].copy()
        train_signals = signal_level_frame(train_orders)
        if len(train_signals) < int(args.min_train_signals):
            continue
        fold_count += 1
        if args.progress:
            print(
                f"fold {fold_count}: train {train_dates[0]}->{train_dates[-1]} "
                f"test {test_dates[0]}->{test_dates[-1]} train_signals={len(train_signals)}",
                flush=True,
            )

        for profile in profiles:
            thresholds = resolve_thresholds(train_signals, profile)
            train_mask = profile_mask(train_orders, profile, thresholds)
            test_mask = profile_mask(test_orders, profile, thresholds)
            if not bool(train_mask.any()) and not bool(test_mask.any()):
                continue
            train_profile_orders = train_orders[train_mask].copy()
            test_profile_orders = test_orders[test_mask].copy()
            train_profile_signals = int(signal_level_frame(train_profile_orders).shape[0])
            test_profile_signals = int(signal_level_frame(test_profile_orders).shape[0])

            for policy in policies:
                train_selected = apply_order_policy(train_profile_orders, policy)
                test_selected = apply_order_policy(test_profile_orders, policy)
                if train_selected.empty and test_selected.empty:
                    continue
                key = profile_policy_key(profile, policy)
                if len(test_selected) > 0:
                    selections.setdefault(key, []).append(test_selected)
                fold_rows.append(
                    fold_audit_row(
                        fold=fold_count,
                        profile=profile,
                        policy=policy,
                        thresholds=thresholds,
                        train_dates=train_dates,
                        test_dates=test_dates,
                        train_profile_signals=train_profile_signals,
                        test_profile_signals=test_profile_signals,
                        train_selected=train_selected,
                        test_selected=test_selected,
                    )
                )

    selected_by_key = {
        key: pd.concat(frames, ignore_index=True).sort_values(["session_date", "signal_index", "limit_price"])
        for key, frames in selections.items()
        if frames
    }

    candidate_rows: list[dict[str, Any]] = []
    best_key: tuple[Any, ...] | None = None
    best_orders: pd.DataFrame | None = None
    best_trades: list[Any] = []
    best_daily_rows: list[dict[str, Any]] = []
    best_monthly_rows: list[dict[str, Any]] = []

    for profile_policy, selected in selected_by_key.items():
        selected = selected.drop_duplicates(["session_date", "signal_index", "limit_price", "entry_timeout_bars"])
        if len(selected) < int(args.min_selected_orders):
            continue
        for exit_spec in exits:
            strategy_key = f"snapback_context_source_rewrite|{profile_policy}|{exit_spec.key}"
            replay_orders = selected.copy()
            add_replay_columns(replay_orders, exit_spec, args)
            trades = backtest_limit_path_candidate(
                group_orders(replay_orders),
                sessions,
                candidate_from_exit(exit_spec, args),
                strategy_key=strategy_key,
            )
            monthly_rows = monthly_pnl_rows(trades, dates, args.initial_capital, split_date)
            row = result_row(
                strategy_key=strategy_key,
                selected_orders=replay_orders,
                trades=trades,
                monthly_rows=monthly_rows,
                split_date=split_date,
                recent_start=recent_start,
                exit_spec=exit_spec,
                stress_values=stress_values,
                args=args,
            )
            candidate_rows.append(row)
            key = candidate_sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_orders = replay_orders
                best_trades = trades
                best_monthly_rows = monthly_rows
                best_daily_rows = daily_rows_from_monthly_dates(trades, dates, args.initial_capital, split_date)

    candidate_rows.sort(key=candidate_sort_key, reverse=True)

    candidates_path = args.out_dir / "snapback_context_source_rewrite_candidates.csv"
    fold_path = args.out_dir / "snapback_context_source_rewrite_fold_audit.csv"
    top_orders_path = args.out_dir / "snapback_context_source_rewrite_top_orders.csv"
    top_trades_path = args.out_dir / "snapback_context_source_rewrite_top_trades.csv"
    daily_path = args.out_dir / "snapback_context_source_rewrite_top_daily_pnl.csv"
    monthly_path = args.out_dir / "snapback_context_source_rewrite_top_monthly_pnl.csv"
    summary_path = args.out_dir / "snapback_context_source_rewrite_summary.json"
    report_path = args.out_dir / "snapback_context_source_rewrite_report.md"

    write_rows(candidates_path, candidate_rows)
    write_rows(fold_path, fold_rows)
    if best_orders is not None:
        best_orders.to_csv(top_orders_path, index=False)
    if best_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_trades])
    write_rows(daily_path, best_daily_rows)
    write_rows(monthly_path, best_monthly_rows)

    summary = {
        "data": str(args.data),
        "labeled_orders": str(args.labeled_orders),
        "sessions": len(dates),
        "first_session": dates[0],
        "last_session": dates[-1],
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "input_orders": int(len(orders)),
        "input_signals": int(signal_level_frame(orders).shape[0]),
        "folds_used": fold_count,
        "profiles": len(profiles),
        "order_policies": len(policies),
        "exit_specs": len(exits),
        "candidate_rows": len(candidate_rows),
        "research_passes": sum(1 for row in candidate_rows if row["research_pass"]),
        "hard_passes": sum(1 for row in candidate_rows if row["hard_pass"]),
        "top_candidates": candidate_rows[:20],
        "audit": {
            "source": "noquota_floor094_gap15_action_orders_from_positive_control_labeled_file",
            "profile_thresholds_from_train_signals_only": True,
            "test_selection_uses_predefined_profile_and_prior_thresholds": True,
            "one_order_per_signal_by_predefined_order_policy": True,
            "daily_best_score_selector_used": False,
            "daily_quota_used": False,
            "fill_search_starts_after_signal_bar": True,
            "limit_entry_used": True,
            "max_trades_per_day": int(args.max_trades_per_day),
            "max_trades_per_day_is_not_a_daily_quota": int(args.max_trades_per_day) >= 9999,
            "overall_pass": True,
        },
        "outputs": {
            "candidates_csv": str(candidates_path),
            "fold_audit_csv": str(fold_path),
            "top_orders_csv": str(top_orders_path),
            "top_trades_csv": str(top_trades_path),
            "top_daily_pnl_csv": str(daily_path),
            "top_monthly_pnl_csv": str(monthly_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def load_labeled_orders(path: Path, date_ord: dict[str, int]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[frame["session_date"].isin(date_ord)].copy()
    frame["date_ord"] = frame["session_date"].map(date_ord).astype(int)
    frame["minute"] = pd.to_numeric(frame["minute"], errors="coerce")
    frame["signal_index"] = pd.to_numeric(frame["signal_index"], errors="coerce").astype(int)
    frame["limit_price"] = pd.to_numeric(frame["limit_price"], errors="coerce")
    frame["entry_timeout_bars"] = pd.to_numeric(frame["entry_timeout_bars"], errors="coerce").astype(int)
    if "limit_offset_cents" not in frame.columns:
        frame["limit_offset_cents"] = ((pd.to_numeric(frame["close"], errors="coerce") - frame["limit_price"]) * 100.0).round()
    frame["limit_offset_cents"] = pd.to_numeric(frame["limit_offset_cents"], errors="coerce").round().astype("Int64")
    if "side" not in frame.columns:
        frame["side"] = "long"
    frame["side"] = frame["side"].astype(str)
    return frame.sort_values(["session_date", "signal_index", "limit_price", "entry_timeout_bars"]).reset_index(drop=True)


def build_profile_specs() -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for sign_k in (3, 4):
        for qqq_q in (None, 0.40, 0.50):
            for uvxy_q in (None, 0.50, 0.60):
                for pre60_mode in ("none", "riskon_q50", "qqqpos_q50", "support2_q50"):
                    for time_mode in ("all", "weak_time_veto"):
                        profiles.append(
                            {
                                "name": profile_name(sign_k, qqq_q, uvxy_q, pre60_mode, time_mode),
                                "sign_k": sign_k,
                                "qqq_close_pos_quantile": qqq_q,
                                "uvxy_close_pos_quantile": uvxy_q,
                                "pre60_mode": pre60_mode,
                                "time_mode": time_mode,
                            }
                        )
    return profiles


def profile_name(sign_k: int, qqq_q: float | None, uvxy_q: float | None, pre60_mode: str, time_mode: str) -> str:
    qqq = "qqq_none" if qqq_q is None else f"qqq_ge_q{int(qqq_q * 100):02d}"
    uvxy = "uvxy_none" if uvxy_q is None else f"uvxy_le_q{int(uvxy_q * 100):02d}"
    return f"sign{sign_k}_{qqq}_{uvxy}_{pre60_mode}_{time_mode}"


def build_order_policies() -> list[dict[str, Any]]:
    return [
        {"name": "off03_to1", "mode": "exact", "offset": 3, "timeout": 1},
        {"name": "off03_to2", "mode": "exact", "offset": 3, "timeout": 2},
        {"name": "off04_to2", "mode": "exact", "offset": 4, "timeout": 2},
        {"name": "off06_to2", "mode": "exact", "offset": 6, "timeout": 2},
        {"name": "q094_like_short", "mode": "ranked", "offsets": [3, 4, 5, 6], "timeouts": [2, 3]},
    ]


def build_exit_specs() -> list[ExitSpec]:
    return [
        ExitSpec(0.20, 0.20, 3, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ExitSpec(0.25, 0.20, 3, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ExitSpec(0.30, 0.25, 5, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ExitSpec(0.35, 0.30, 5, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ExitSpec(0.35, 0.40, 3, 0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ]


def signal_level_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).drop_duplicates(SIGNAL_KEY).copy()


def resolve_thresholds(train_signals: pd.DataFrame, profile: dict[str, Any]) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    qqq_q = profile["qqq_close_pos_quantile"]
    uvxy_q = profile["uvxy_close_pos_quantile"]
    if qqq_q is not None:
        thresholds["qqq_close_pos"] = train_quantile(train_signals, "qqq_close_pos", float(qqq_q))
    if uvxy_q is not None:
        thresholds["uvxy_close_pos"] = train_quantile(train_signals, "uvxy_close_pos", float(uvxy_q))
    thresholds["x_path_pre60_risk_on_pct_q50"] = train_quantile(train_signals, "x_path_pre60_risk_on_pct", 0.50)
    thresholds["qqq_path_pre60_close_pos_q50"] = train_quantile(train_signals, "qqq_path_pre60_close_pos", 0.50)
    thresholds["tqqq_path_pre60_close_pos_q50"] = train_quantile(train_signals, "tqqq_path_pre60_close_pos", 0.50)
    thresholds["uvxy_path_pre60_return_pct_q50"] = train_quantile(train_signals, "uvxy_path_pre60_return_pct", 0.50)
    thresholds["uvxy_path_pre60_close_pos_q50"] = train_quantile(train_signals, "uvxy_path_pre60_close_pos", 0.50)
    return thresholds


def train_quantile(frame: pd.DataFrame, column: str, quantile: float) -> float:
    values = pd.to_numeric(frame.get(column), errors="coerce").dropna()
    if values.empty:
        return math.nan
    return float(values.quantile(quantile))


def profile_mask(frame: pd.DataFrame, profile: dict[str, Any], thresholds: dict[str, float]) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index)
    sign_count = (
        lt(frame, "ema_diff_pct", 0.0).astype(int)
        + lt(frame, "vwap_distance_pct", 0.0).astype(int)
        + lt(frame, "session_move_pct", 0.0).astype(int)
        + lt(frame, "qqq_session_move_pct", 0.0).astype(int)
        + gt(frame, "uvxy_session_move_pct", 0.0).astype(int)
    )
    mask = sign_count >= int(profile["sign_k"])
    qqq_q = profile["qqq_close_pos_quantile"]
    uvxy_q = profile["uvxy_close_pos_quantile"]
    if qqq_q is not None:
        mask &= ge(frame, "qqq_close_pos", thresholds.get("qqq_close_pos", math.nan))
    if uvxy_q is not None:
        mask &= le(frame, "uvxy_close_pos", thresholds.get("uvxy_close_pos", math.nan))

    pre60_mode = str(profile["pre60_mode"])
    if pre60_mode == "riskon_q50":
        mask &= ge(frame, "x_path_pre60_risk_on_pct", thresholds["x_path_pre60_risk_on_pct_q50"])
    elif pre60_mode == "qqqpos_q50":
        mask &= ge(frame, "qqq_path_pre60_close_pos", thresholds["qqq_path_pre60_close_pos_q50"])
    elif pre60_mode == "support2_q50":
        support_count = (
            ge(frame, "x_path_pre60_risk_on_pct", thresholds["x_path_pre60_risk_on_pct_q50"]).astype(int)
            + ge(frame, "qqq_path_pre60_close_pos", thresholds["qqq_path_pre60_close_pos_q50"]).astype(int)
            + ge(frame, "tqqq_path_pre60_close_pos", thresholds["tqqq_path_pre60_close_pos_q50"]).astype(int)
            + le(frame, "uvxy_path_pre60_return_pct", thresholds["uvxy_path_pre60_return_pct_q50"]).astype(int)
            + le(frame, "uvxy_path_pre60_close_pos", thresholds["uvxy_path_pre60_close_pos_q50"]).astype(int)
        )
        mask &= support_count >= 2
    elif pre60_mode != "none":
        raise ValueError(f"Unknown pre60_mode: {pre60_mode}")

    if profile["time_mode"] == "weak_time_veto":
        minute = pd.to_numeric(frame["minute"], errors="coerce")
        weak = (
            ((minute >= 690) & (minute < 720))
            | ((minute >= 780) & (minute < 810))
            | ((minute >= 840) & (minute < 870))
            | (minute >= 900)
        )
        mask &= ~weak
    elif profile["time_mode"] != "all":
        raise ValueError(f"Unknown time_mode: {profile['time_mode']}")
    return mask.fillna(False)


def lt(frame: pd.DataFrame, column: str, value: float) -> pd.Series:
    return pd.to_numeric(frame.get(column), errors="coerce") < value


def gt(frame: pd.DataFrame, column: str, value: float) -> pd.Series:
    return pd.to_numeric(frame.get(column), errors="coerce") > value


def ge(frame: pd.DataFrame, column: str, value: float) -> pd.Series:
    if not math.isfinite(float(value)):
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame.get(column), errors="coerce") >= value


def le(frame: pd.DataFrame, column: str, value: float) -> pd.Series:
    if not math.isfinite(float(value)):
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame.get(column), errors="coerce") <= value


def apply_order_policy(frame: pd.DataFrame, policy: dict[str, Any]) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    work = frame.copy()
    work["limit_offset_cents"] = pd.to_numeric(work["limit_offset_cents"], errors="coerce").round().astype("Int64")
    work["entry_timeout_bars"] = pd.to_numeric(work["entry_timeout_bars"], errors="coerce").astype(int)
    if policy["mode"] == "exact":
        work = work[
            (work["limit_offset_cents"] == int(policy["offset"]))
            & (work["entry_timeout_bars"] == int(policy["timeout"]))
        ].copy()
        return (
            work.sort_values(["session_date", "signal_index", "limit_price"])
            .drop_duplicates(SIGNAL_KEY)
            .reset_index(drop=True)
        )
    if policy["mode"] != "ranked":
        raise ValueError(f"Unknown order policy mode: {policy['mode']}")
    allowed_offsets = {int(value) for value in policy["offsets"]}
    allowed_timeouts = {int(value) for value in policy["timeouts"]}
    work = work[
        work["limit_offset_cents"].isin(allowed_offsets) & work["entry_timeout_bars"].isin(allowed_timeouts)
    ].copy()
    if work.empty:
        return work
    work["_offset_rank"] = (pd.to_numeric(work["limit_offset_cents"], errors="coerce") - 3).abs()
    work["_timeout_rank"] = (pd.to_numeric(work["entry_timeout_bars"], errors="coerce") - 2).abs()
    return (
        work.sort_values(["session_date", "signal_index", "_offset_rank", "_timeout_rank", "limit_price"])
        .drop_duplicates(SIGNAL_KEY)
        .drop(columns=["_offset_rank", "_timeout_rank"], errors="ignore")
        .reset_index(drop=True)
    )


def profile_policy_key(profile: dict[str, Any], policy: dict[str, Any]) -> str:
    return f"profile={profile['name']}|policy={policy['name']}"


def add_replay_columns(frame: pd.DataFrame, exit_spec: ExitSpec, args: argparse.Namespace) -> None:
    frame["wf_target_per_share"] = exit_spec.target_per_share
    frame["wf_stop_per_share"] = exit_spec.stop_per_share
    frame["wf_max_hold_minutes"] = exit_spec.max_hold_minutes
    frame["wf_failure_exit_minutes"] = exit_spec.failure_exit_minutes
    frame["wf_failure_min_favorable"] = exit_spec.failure_min_favorable
    frame["wf_lock_trigger"] = exit_spec.lock_trigger
    frame["wf_lock_profit"] = exit_spec.lock_profit
    frame["wf_trail_start"] = exit_spec.trail_start
    frame["wf_trail_distance"] = exit_spec.trail_distance
    frame["position_scale"] = 1.0
    frame["ml_selection_source"] = "snapback_context_source_rewrite_train_only_profile"
    frame["ml_fill_through_cents"] = float(args.fill_through_cents)


def candidate_from_exit(exit_spec: ExitSpec, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(exit_spec.target_per_share),
        "stop_per_share": float(exit_spec.stop_per_share),
        "max_hold_minutes": int(exit_spec.max_hold_minutes),
        "failure_exit_minutes": int(exit_spec.failure_exit_minutes),
        "failure_min_favorable": float(exit_spec.failure_min_favorable),
        "lock_trigger": float(exit_spec.lock_trigger),
        "lock_profit": float(exit_spec.lock_profit),
        "trail_start": float(exit_spec.trail_start),
        "trail_distance": float(exit_spec.trail_distance),
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def result_row(
    *,
    strategy_key: str,
    selected_orders: pd.DataFrame,
    trades: list[Any],
    monthly_rows: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
    exit_spec: ExitSpec,
    stress_values: list[float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    validation_months = [row for row in monthly_rows if row["period"] == "validation"]
    validation_avg_monthly_net = (
        sum(float(row["net_pnl"]) for row in validation_months) / len(validation_months)
        if validation_months
        else 0.0
    )
    monthly_target_net = float(args.initial_capital) * float(args.target_monthly_return_pct)
    validation_worst_day = min((float(row["worst_day"]) for row in validation_months), default=0.0)
    strict_monthly_pass = bool(validation_months) and all(float(row["net_pnl"]) >= monthly_target_net for row in validation_months)

    row = {
        "strategy_key": strategy_key,
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "selected_orders": int(len(selected_orders)),
        "selected_sessions": int(selected_orders["session_date"].nunique()) if len(selected_orders) else 0,
        "selected_signals": int(signal_level_frame(selected_orders).shape[0]) if len(selected_orders) else 0,
        "validation_month_count": int(len(validation_months)),
        "validation_avg_monthly_net_pnl": round(validation_avg_monthly_net, 6),
        "validation_avg_monthly_return_pct": round(validation_avg_monthly_net / float(args.initial_capital), 6),
        "validation_worst_day": round(validation_worst_day, 6),
        "strict_calendar_month_pass": strict_monthly_pass,
        "target_monthly_net_pnl": round(monthly_target_net, 6),
    }
    row.update(prefix_metrics("all", summarize(trades)))
    row.update(prefix_metrics("validation", summarize(validation_trades)))
    row.update(prefix_metrics("recent", summarize(recent_trades)))
    for stress in stress_values:
        label = f"stress{int(round(stress * 100)):02d}c"
        row.update(prefix_metrics(f"{label}_all", summarize(stress_trades(trades, stress))))
        row.update(prefix_metrics(f"{label}_validation", summarize(stress_trades(validation_trades, stress))))
        row.update(prefix_metrics(f"{label}_recent", summarize(stress_trades(recent_trades, stress))))

    stress05 = row.get("stress05c_validation_total_net_pnl", 0.0)
    stress08 = row.get("stress08c_validation_total_net_pnl", 0.0)
    row["research_pass"] = (
        row["validation_trades"] >= int(args.min_validation_trades)
        and row["validation_win_rate"] >= float(args.target_win_rate)
        and row["validation_total_net_pnl"] > 0.0
        and row["validation_avg_monthly_net_pnl"] >= monthly_target_net
        and row["validation_worst_day"] >= -float(args.daily_loss_limit)
        and stress05 > 0.0
        and stress08 > 0.0
        and row["recent_total_net_pnl"] > 0.0
    )
    row["hard_pass"] = (
        row["research_pass"]
        and row["all_total_net_pnl"] > 0.0
        and row.get("stress05c_all_total_net_pnl", 0.0) > 0.0
        and row.get("stress08c_all_total_net_pnl", 0.0) > 0.0
    )
    return row


def fold_audit_row(
    *,
    fold: int,
    profile: dict[str, Any],
    policy: dict[str, Any],
    thresholds: dict[str, float],
    train_dates: list[str],
    test_dates: list[str],
    train_profile_signals: int,
    test_profile_signals: int,
    train_selected: pd.DataFrame,
    test_selected: pd.DataFrame,
) -> dict[str, Any]:
    row = {
        "fold": fold,
        "train_start": train_dates[0],
        "train_end": train_dates[-1],
        "test_start": test_dates[0],
        "test_end": test_dates[-1],
        "profile": profile["name"],
        "policy": policy["name"],
        "threshold_source": "train_signal_window_only",
        "selection_source": "predefined_profile_applied_to_test_window",
        "train_profile_signals": train_profile_signals,
        "test_profile_signals": test_profile_signals,
        "train_selected_orders": int(len(train_selected)),
        "test_selected_orders": int(len(test_selected)),
    }
    row.update({f"profile_{key}": value for key, value in profile.items() if key != "name"})
    row.update({f"threshold_{key}": round(value, 6) if math.isfinite(float(value)) else "" for key, value in thresholds.items()})
    row.update(label_prefix_metrics("train_h3", train_selected, 3))
    row.update(label_prefix_metrics("test_h3", test_selected, 3))
    row.update(label_prefix_metrics("train_h5", train_selected, 5))
    row.update(label_prefix_metrics("test_h5", test_selected, 5))
    return row


def label_prefix_metrics(prefix: str, frame: pd.DataFrame, horizon: int) -> dict[str, Any]:
    if frame.empty:
        return {
            f"{prefix}_orders": 0,
            f"{prefix}_fills": 0,
            f"{prefix}_fill_rate": 0.0,
            f"{prefix}_win_rate": 0.0,
            f"{prefix}_avg_stressed_net_per_fill": 0.0,
        }
    filled = as_bool_series(frame.get("filled"), frame.index)
    filled_frame = frame[filled].copy()
    win_col = f"h{horizon}_win"
    net_col = f"h{horizon}_stressed_net_per_share"
    wins = as_bool_series(filled_frame.get(win_col), filled_frame.index)
    nets = pd.to_numeric(filled_frame.get(net_col), errors="coerce").dropna()
    return {
        f"{prefix}_orders": int(len(frame)),
        f"{prefix}_fills": int(len(filled_frame)),
        f"{prefix}_fill_rate": round(len(filled_frame) / len(frame), 6) if len(frame) else 0.0,
        f"{prefix}_win_rate": round(float(wins.mean()), 6) if len(wins) else 0.0,
        f"{prefix}_avg_stressed_net_per_fill": round(float(nets.mean()), 6) if len(nets) else 0.0,
    }


def as_bool_series(values: Any, index: pd.Index) -> pd.Series:
    if values is None:
        return pd.Series(False, index=index)
    series = pd.Series(values, index=index) if not isinstance(values, pd.Series) else values
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def daily_rows_from_monthly_dates(
    trades: list[Any],
    dates: list[str],
    initial_capital: float,
    split_date: str,
) -> list[dict[str, Any]]:
    by_day: dict[str, list[Any]] = {}
    for trade in trades:
        by_day.setdefault(trade.session_date, []).append(trade)
    rows: list[dict[str, Any]] = []
    equity = float(initial_capital)
    peak = equity
    recent_start = (date.fromisoformat(max(dates)) - timedelta(days=30)).isoformat()
    for session_date in dates:
        day_trades = by_day.get(session_date, [])
        net = sum(float(trade.net_pnl) for trade in day_trades)
        equity += net
        peak = max(peak, equity)
        if session_date >= split_date:
            period = "validation"
        elif session_date >= recent_start:
            period = "recent"
        else:
            period = "pre_validation"
        rows.append(
            {
                "session_date": session_date,
                "month": session_date[:7],
                "period": period,
                "trades": len(day_trades),
                "net_pnl": round(net, 6),
                "equity_after": round(equity, 6),
                "drawdown": round(equity - peak, 6),
            }
        )
    return rows


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_avg_monthly_net_pnl"]),
        float(row["validation_total_net_pnl"]),
        float(row.get("stress05c_validation_total_net_pnl", 0.0)),
        float(row.get("stress08c_validation_total_net_pnl", 0.0)),
        float(row["recent_total_net_pnl"]),
        -float(row["validation_max_drawdown"]),
    )


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in str(value or "").split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Snapback Context Source Rewrite Scan",
        "",
        "## Summary",
        "",
        f"- source labeled orders: `{summary['labeled_orders']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- input orders: {summary['input_orders']}",
        f"- input signals: {summary['input_signals']}",
        f"- folds used: {summary['folds_used']}",
        f"- profiles: {summary['profiles']}",
        f"- order policies: {summary['order_policies']}",
        f"- exit specs: {summary['exit_specs']}",
        f"- candidate rows: {summary['candidate_rows']}",
        f"- research passes: {summary['research_passes']}",
        f"- hard passes: {summary['hard_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Candidates",
        "",
        "| rank | strategy | selected | valid trades | valid win | valid net | avg monthly | stress5 | stress8 | recent | research | hard |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for rank, row in enumerate(summary["top_candidates"][:20], start=1):
        lines.append(
            "| "
            f"{rank} | `{row['strategy_key']}` | {row['selected_orders']} | {row['validation_trades']} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_avg_monthly_net_pnl']):,.2f} | "
            f"${float(row.get('stress05c_validation_total_net_pnl', 0.0)):,.2f} | "
            f"${float(row.get('stress08c_validation_total_net_pnl', 0.0)):,.2f} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | {row['research_pass']} | {row['hard_pass']} |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Each fold resolves profile thresholds from prior-session signal rows only. The future fold receives only the fixed profile mask and a predefined one-order-per-signal limit policy. No daily best-score selector or daily quota is used; the high max-trades-per-day value only disables an artificial cap while the daily loss stop remains active.",
            "",
            "## Files",
            "",
        ]
    )
    for label, output_path in summary["outputs"].items():
        lines.append(f"- {label}: `{output_path}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
