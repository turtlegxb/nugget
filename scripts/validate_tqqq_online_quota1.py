from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_tqqq_exit_stability import build_session_regimes  # noqa: E402
from evaluate_tqqq_limit_entry_execution import (  # noqa: E402
    find_fill,
    limit_for_anchor,
    simulate_filled_trade,
)
from mine_tqqq_aux_ml import model_feature_columns  # noqa: E402
from mine_tqqq_quota_regime_ml import (  # noqa: E402
    add_walk_forward_scores,
    score_floor_column,
    select_daily_quota,
)
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    to_native,
    validation_split_date,
    write_rows,
    write_trades,
)
from mine_tqqq_tree_scalps import label_probe_frame  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from optimize_tqqq_adaptive_exit import (  # noqa: E402
    AdaptiveRule,
    VARIANTS,
    build_adaptive_events,
    compute_feature_rows as compute_adaptive_feature_rows,
    price_and_enrich as price_adaptive_events,
)
from optimize_tqqq_cutoff_exit_layer import (  # noqa: E402
    flatten_metrics,
    format_et,
    goal_checks,
    price_events,
    simulate_raw_events,
    summarize,
)
from optimize_tqqq_entry_filters import compute_feature_rows as compute_entry_feature_rows  # noqa: E402
from walkforward_tqqq_entry_filters import (  # noqa: E402
    FilterFamily,
    build_walkforward_events,
    fold_result_rows,
    price_and_enrich as price_walkforward_events,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FEATURE_CACHE = ROOT_DIR / "data/research/tqqq_aux_ml_smoke/tqqq_aux_ml_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_online_quota1_validation"
DEFAULT_REFERENCE_FINAL = (
    ROOT_DIR
    / "data/research/tqqq_entry_filter_walkforward/"
    / "touch_risk_balanced_fixed_initial_session_move_pct_ge_rolling_q05_adv0p03_trades.csv"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the current TQQQ candidate with causal online quota=1 selection."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reference-final", type=Path, default=DEFAULT_REFERENCE_FINAL)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--side", default="long")
    parser.add_argument("--source-target", type=float, default=1.00)
    parser.add_argument("--source-stop", type=float, default=0.30)
    parser.add_argument("--source-hold", type=int, default=55)
    parser.add_argument("--score-floor", type=float, default=0.55)
    parser.add_argument("--exec-target", type=float, default=1.00)
    parser.add_argument("--exec-stop", type=float, default=0.30)
    parser.add_argument("--exec-hold", type=int, default=70)
    parser.add_argument("--profit-age", type=int, default=40)
    parser.add_argument("--profit-min-gross", type=float, default=0.20)
    parser.add_argument("--limit-anchor", default="close")
    parser.add_argument("--fill-mode", default="touch")
    parser.add_argument("--ttl-bars", type=int, default=3)
    parser.add_argument("--cutoff-et", default="15:15")
    parser.add_argument("--adverse-per-share", type=float, default=0.03)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--entry-filter-train-sessions", type=int, default=120)
    parser.add_argument("--entry-filter-test-sessions", type=int, default=20)
    parser.add_argument("--entry-filter-min-train-events", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(session_dates)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scored = build_scored_frame(args, sessions, date_ord, session_dates)
    oracle_top1 = select_daily_quota(scored, quota=1, score_floor=args.score_floor)
    oracle_top1["motif"] = "fast_resolution_hindsight_top1"
    oracle_top1["variant"] = "hgb_target_top_per_day"
    online_selected = select_online_quota1(scored, args.score_floor)
    write_rows(args.out_dir / "online_quota1_selected_signals.csv", online_selected.to_dict("records"))
    write_rows(args.out_dir / "hindsight_top1_reference_signals.csv", oracle_top1.to_dict("records"))

    signals = build_execution_signals(online_selected, sessions)
    oracle_signals = build_execution_signals(oracle_top1, sessions)
    exec_args = build_exec_namespace(args)
    session_regimes = build_session_regimes(sessions)
    cutoff_minutes = parse_et_minutes(args.cutoff_et)
    cutoff_signals = [
        signal for signal in signals if et_minutes(str(signal["signal_time"])) <= cutoff_minutes
    ]

    market_trades = backtest_market_entries(signals, sessions, exec_args, "online_first_market")
    oracle_market_trades = backtest_market_entries(
        oracle_signals,
        sessions,
        exec_args,
        "hindsight_top1_market_reference",
    )
    touch_trades, touch_rows, touch_details = backtest_limit_enriched(
        signals,
        sessions,
        exec_args,
        strategy_key="online_first_limit_touch_ttl3",
        anchor=args.limit_anchor,
        fill_mode=args.fill_mode,
        ttl_bars=args.ttl_bars,
    )
    cutoff_trades, cutoff_rows, cutoff_details = backtest_limit_enriched(
        cutoff_signals,
        sessions,
        exec_args,
        strategy_key="online_first_limit_touch_ttl3_cutoff1515",
        anchor=args.limit_anchor,
        fill_mode=args.fill_mode,
        ttl_bars=args.ttl_bars,
    )

    write_trades(args.out_dir / "online_quota1_market_trades.csv", market_trades)
    write_trades(args.out_dir / "hindsight_top1_market_reference_trades.csv", oracle_market_trades)
    write_rows(args.out_dir / "online_quota1_touch_ttl3_trades.csv", touch_rows)
    write_rows(args.out_dir / "online_quota1_touch_ttl3_fill_details.csv", touch_details)
    write_rows(args.out_dir / "online_quota1_touch_ttl3_cutoff1515_trades.csv", cutoff_rows)
    write_rows(args.out_dir / "online_quota1_touch_ttl3_cutoff1515_fill_details.csv", cutoff_details)

    raw_by_variant = {
        name: simulate_raw_events(cutoff_rows, sessions, spec) for name, spec in VARIANTS.items()
    }
    adaptive_feature_rows = compute_adaptive_feature_rows(cutoff_rows, sessions)
    adaptive_rule = fixed_family_adaptive_rule(adaptive_feature_rows, split_date)
    adaptive_events, adaptive_switch_count = build_adaptive_events(
        raw_by_variant,
        adaptive_feature_rows,
        adaptive_rule,
        split_date,
    )
    adaptive_trades = price_adaptive_events(
        adaptive_events,
        exec_args,
        strategy_key=(
            "online_first_touch_ttl3_cutoff1515|risk_balanced_adaptive|"
            f"{adaptive_rule.name}|adv={args.adverse_per_share:.2f}"
        ),
        adverse_per_share=args.adverse_per_share,
        session_regimes=session_regimes,
    )
    adaptive_path = args.out_dir / "online_quota1_touch_adaptive_risk_adv0p03_trades.csv"
    write_rows(adaptive_path, adaptive_trades)

    entry_family = FilterFamily("touch_risk_balanced", "session_move_pct", ">=", 0.05)
    entry_feature_rows = compute_entry_feature_rows(adaptive_events, sessions, split_date)
    base_events, rolling_events, fixed_events, folds = build_walkforward_events(
        adaptive_events,
        entry_feature_rows,
        session_dates,
        entry_family,
        train_sessions=args.entry_filter_train_sessions,
        test_sessions=args.entry_filter_test_sessions,
        min_train_events=args.entry_filter_min_train_events,
    )
    fixed_trades = price_walkforward_events(
        fixed_events,
        exec_args,
        strategy_key=(
            "online_first_touch_ttl3_cutoff1515|risk_balanced_adaptive|"
            f"{adaptive_rule.name}|fixed_initial_{entry_family.label}|"
            f"adv={args.adverse_per_share:.2f}"
        ),
        adverse_per_share=args.adverse_per_share,
        session_regimes=session_regimes,
    )
    final_path = args.out_dir / "online_quota1_final_fixed_filter_adv0p03_trades.csv"
    write_rows(final_path, fixed_trades)
    write_rows(args.out_dir / "online_quota1_entry_filter_folds.csv", fold_result_rows(folds, "touch_risk_balanced", entry_family))

    rows = build_summary_rows(
        args,
        split_date,
        recent_start,
        market_trades=[asdict(trade) for trade in market_trades],
        oracle_market_trades=[asdict(trade) for trade in oracle_market_trades],
        touch_rows=touch_rows,
        cutoff_rows=cutoff_rows,
        adaptive_trades=adaptive_trades,
        fixed_trades=fixed_trades,
    )
    if args.reference_final.exists():
        reference_trades = pd.read_csv(args.reference_final).to_dict("records")
        rows.append(
            layer_result_row(
                "previous_hindsight_reference_final",
                reference_trades,
                split_date,
                recent_start,
                notes="Prior final file; kept only as comparison, not a causal result.",
            )
        )
    write_rows(args.out_dir / "online_quota1_validation_summary.csv", rows)

    review_path = args.out_dir / "online_quota1_final_recent_30d_trade_review.html"
    daily_svg_path = args.out_dir / "online_quota1_final_recent_30d_daily_pnl.svg"
    artifact_summary = generate_review_artifacts(final_path, args.data, review_path, daily_svg_path)

    overlap = signal_overlap(online_selected, oracle_top1)
    summary = {
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "selection": {
            "mode": "online quota=1",
            "rule": "first intraday candidate whose walk-forward probability is above the train-derived score floor",
            "score_floor": args.score_floor,
            "source_bracket": f"t{args.source_target:.2f}_s{args.source_stop:.2f}_h{args.source_hold}",
            "online_signals": len(online_selected),
            "hindsight_top1_reference_signals": len(oracle_top1),
            **overlap,
        },
        "execution": {
            "limit_anchor": args.limit_anchor,
            "fill_mode": args.fill_mode,
            "ttl_bars": args.ttl_bars,
            "cutoff_et": args.cutoff_et,
            "adverse_per_share": args.adverse_per_share,
            "commission_per_share_side": args.commission_per_share_side,
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
        },
        "adaptive_rule": {
            "feature": adaptive_rule.feature,
            "direction": adaptive_rule.direction,
            "quantile": adaptive_rule.quantile,
            "threshold": adaptive_rule.threshold,
            "switch_variant": adaptive_rule.switch_variant,
            "switch_count": adaptive_switch_count,
            "switch_pct": adaptive_switch_count / len(adaptive_events) if adaptive_events else 0.0,
        },
        "entry_filter": {
            "family": entry_family.label,
            "fixed_events": len(fixed_events),
            "base_events_after_warmup": len(base_events),
            "folds": len(folds),
            "first_fixed_threshold": folds[0]["fixed_initial_threshold"] if folds else None,
        },
        "summary_csv": str(args.out_dir / "online_quota1_validation_summary.csv"),
        "report": str(args.out_dir / "online_quota1_validation_report.md"),
        "final_trades": str(final_path),
        "review": artifact_summary,
        "rows": rows,
    }
    (args.out_dir / "online_quota1_validation_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "online_quota1_validation_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_scored_frame(
    args: argparse.Namespace,
    sessions: dict[str, Any],
    date_ord: dict[str, int],
    dates: list[str],
) -> pd.DataFrame:
    features = pd.read_csv(args.feature_cache)
    features = features[features["side"].eq(args.side)].reset_index(drop=True)
    features["date_ord"] = features["session_date"].map(date_ord)
    features = features.dropna(subset=["date_ord"]).reset_index(drop=True)
    features["date_ord"] = features["date_ord"].astype(int)
    feature_columns = model_feature_columns(features)
    labeled = label_probe_frame(
        features,
        sessions,
        target_per_share=args.source_target,
        stop_per_share=args.source_stop,
        max_hold_minutes=args.source_hold,
        commission_per_share_side=args.commission_per_share_side,
    )
    labeled["label_fast_target"] = labeled["label_outcome"].eq("target")
    labeled["label_win"] = labeled["label_fast_target"]
    scored, _ = add_walk_forward_scores(labeled, feature_columns, dates, [args.score_floor], args)
    return scored


def select_online_quota1(scored: pd.DataFrame, score_floor: float) -> pd.DataFrame:
    floor_col = score_floor_column(score_floor)
    eligible = scored[scored["wf_prob"].notna()].copy()
    eligible = eligible[eligible["wf_prob"] >= eligible[floor_col]].copy()
    eligible = eligible.sort_values(["session_date", "entry_index", "wf_prob"], ascending=[True, True, False])
    selected = eligible.groupby("session_date", sort=False).head(1).copy()
    selected = selected.sort_values(["session_date", "entry_index"]).reset_index(drop=True)
    selected["motif"] = "fast_resolution_online_quota1"
    selected["variant"] = "hgb_target_first_per_day"
    selected["selection"] = f"online_first_floor{score_floor:.2f}"
    return selected


def build_execution_signals(selected: pd.DataFrame, sessions: dict[str, Any]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for row in selected.to_dict("records"):
        session_date = str(row["session_date"])
        session = sessions[session_date]
        signal_index = int(row["signal_index"])
        entry_index = int(row["entry_index"])
        if signal_index < 0 or entry_index >= len(session):
            continue
        signals.append(
            {
                "session_date": session_date,
                "signal_index": signal_index,
                "base_entry_index": entry_index,
                "signal_time": session.timestamp[signal_index],
                "side": str(row["side"]),
                "motif": str(row.get("motif", "fast_resolution_online_quota1")),
                "original_entry": float(session.open[entry_index]),
                "original_net_pnl": float(row.get("label_net_per_share", 0.0)),
                "original_outcome": str(row.get("label_outcome", "")),
                "wf_prob": float(row.get("wf_prob", math.nan)),
            }
        )
    return sorted(signals, key=lambda item: (item["session_date"], item["signal_index"]))


def build_exec_namespace(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        initial_capital=args.initial_capital,
        commission_per_share_side=args.commission_per_share_side,
        daily_loss_limit=args.daily_loss_limit,
        target=args.exec_target,
        stop=args.exec_stop,
        max_hold=args.exec_hold,
        profit_age=args.profit_age,
        profit_min_gross=args.profit_min_gross,
    )


def backtest_market_entries(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    args: argparse.Namespace,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    for signal in signals:
        session_date = str(signal["session_date"])
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            continue
        session = sessions[session_date]
        fill_index = int(signal["base_entry_index"])
        if fill_index >= len(session):
            continue
        entry = float(session.open[fill_index])
        trade = simulate_filled_trade(
            session,
            signal,
            strategy_key,
            fill_index,
            entry,
            args,
            equity_before=equity,
            daily_net=daily_net,
        )
        if trade is None:
            continue
        trades.append(trade)
        equity = trade.equity_after
        daily_net_by_date[session_date] += trade.net_pnl
    return trades


def backtest_limit_enriched(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    anchor: str,
    fill_mode: str,
    ttl_bars: int,
) -> tuple[list[Trade], list[dict[str, Any]], list[dict[str, Any]]]:
    trades: list[Trade] = []
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    for signal in signals:
        session_date = str(signal["session_date"])
        session = sessions[session_date]
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            details.append(limit_detail(signal, anchor, fill_mode, ttl_bars, None, None, False, "daily_loss_stop"))
            continue
        limit_price = limit_for_anchor(session, int(signal["signal_index"]), anchor)
        fill = find_fill(session, int(signal["signal_index"]), limit_price, fill_mode, ttl_bars)
        if fill is None:
            details.append(limit_detail(signal, anchor, fill_mode, ttl_bars, limit_price, None, False, "missed"))
            continue
        fill_index, entry_price = fill
        trade = simulate_filled_trade(
            session,
            signal,
            strategy_key,
            fill_index,
            entry_price,
            args,
            equity_before=equity,
            daily_net=daily_net,
        )
        if trade is None:
            details.append(limit_detail(signal, anchor, fill_mode, ttl_bars, limit_price, fill_index, False, "no_shares"))
            continue
        trades.append(trade)
        equity = trade.equity_after
        daily_net_by_date[session_date] += trade.net_pnl
        detail = limit_detail(signal, anchor, fill_mode, ttl_bars, limit_price, fill_index, True, "filled")
        detail.update(
            {
                "entry": trade.entry,
                "exit": trade.exit,
                "exit_index": trade.exit_index,
                "exit_time": trade.exit_time,
                "net_pnl": trade.net_pnl,
                "outcome": trade.outcome,
            }
        )
        details.append(detail)
        row = asdict(trade)
        row.update(
            {
                "signal_index": int(signal["signal_index"]),
                "signal_time": signal["signal_time"],
                "signal_time_et": format_et(str(signal["signal_time"])),
                "entry_time_et": format_et(str(trade.entry_time)),
                "exit_time_et": format_et(str(trade.exit_time)),
                "limit_price": round(float(limit_price), 6),
                "fill_mode": fill_mode,
                "ttl_bars": ttl_bars,
                "fill_wait_minutes": int(fill_index) - int(signal["signal_index"]),
                "base_entry_index": int(signal["base_entry_index"]),
                "anchor": anchor,
                "original_entry": round(float(signal["original_entry"]), 6),
                "original_net_pnl": round(float(signal["original_net_pnl"]), 6),
                "original_outcome": signal["original_outcome"],
            }
        )
        rows.append(row)
    return trades, rows, details


def limit_detail(
    signal: dict[str, Any],
    anchor: str,
    fill_mode: str,
    ttl_bars: int,
    limit_price: float | None,
    fill_index: int | None,
    filled: bool,
    status: str,
) -> dict[str, Any]:
    return {
        "session_date": signal["session_date"],
        "signal_index": signal["signal_index"],
        "signal_time": signal["signal_time"],
        "signal_time_et": format_et(str(signal["signal_time"])),
        "base_entry_index": signal["base_entry_index"],
        "anchor": anchor,
        "fill_mode": fill_mode,
        "ttl_bars": ttl_bars,
        "limit_price": limit_price if limit_price is not None else "",
        "filled": filled,
        "status": status,
        "fill_index": fill_index if fill_index is not None else "",
        "fill_wait_minutes": int(fill_index) - int(signal["signal_index"]) if fill_index is not None else "",
        "original_entry": signal["original_entry"],
        "original_net_pnl": signal["original_net_pnl"],
        "original_outcome": signal["original_outcome"],
        "wf_prob": signal.get("wf_prob", ""),
    }


def fixed_family_adaptive_rule(feature_rows: list[dict[str, Any]], split_date: str) -> AdaptiveRule:
    feature = "last60_range_pct"
    training_values = [
        float(row[feature])
        for row in feature_rows
        if str(row["session_date"]) < split_date and math.isfinite(float(row[feature]))
    ]
    if not training_values:
        raise RuntimeError("No training values for adaptive rule")
    threshold = float(pd.Series(training_values).quantile(0.15))
    return AdaptiveRule(feature, "below", 0.15, threshold, "fallback_timeexit")


def build_summary_rows(
    args: argparse.Namespace,
    split_date: str,
    recent_start: date,
    *,
    market_trades: list[dict[str, Any]],
    oracle_market_trades: list[dict[str, Any]],
    touch_rows: list[dict[str, Any]],
    cutoff_rows: list[dict[str, Any]],
    adaptive_trades: list[dict[str, Any]],
    fixed_trades: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        layer_result_row("hindsight_top1_market_reference", oracle_market_trades, split_date, recent_start),
        layer_result_row("online_first_market_overlay", market_trades, split_date, recent_start),
        layer_result_row("online_first_touch_ttl3", touch_rows, split_date, recent_start),
        layer_result_row("online_first_touch_ttl3_cutoff1515", cutoff_rows, split_date, recent_start),
        layer_result_row(
            f"online_first_touch_adaptive_risk_adv{args.adverse_per_share:.2f}",
            adaptive_trades,
            split_date,
            recent_start,
        ),
        layer_result_row(
            f"online_first_final_fixed_filter_adv{args.adverse_per_share:.2f}",
            fixed_trades,
            split_date,
            recent_start,
        ),
    ]


def layer_result_row(
    layer: str,
    trades: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
    *,
    notes: str = "",
) -> dict[str, Any]:
    metrics = summarize(trades, split_date, recent_start)
    row: dict[str, Any] = {
        "layer": layer,
        "notes": notes,
        "entry_opportunities": len(trades),
        **flatten_metrics(metrics),
    }
    row.update(goal_checks(row))
    return row


def signal_overlap(online: pd.DataFrame, oracle: pd.DataFrame) -> dict[str, Any]:
    online_keys = {(str(row.session_date), int(row.signal_index)) for row in online.itertuples()}
    oracle_keys = {(str(row.session_date), int(row.signal_index)) for row in oracle.itertuples()}
    common = online_keys & oracle_keys
    same_day = {key[0] for key in online_keys} & {key[0] for key in oracle_keys}
    return {
        "same_signal_count": len(common),
        "same_signal_pct_of_online": len(common) / len(online_keys) if online_keys else 0.0,
        "same_signal_pct_of_hindsight": len(common) / len(oracle_keys) if oracle_keys else 0.0,
        "same_day_count": len(same_day),
    }


def parse_et_minutes(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def et_minutes(timestamp: str) -> int:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    et = ts.tz_convert("America/New_York")
    return int(et.hour) * 60 + int(et.minute)


def generate_review_artifacts(
    final_trades: Path,
    candles: Path,
    review_path: Path,
    daily_svg_path: Path,
) -> dict[str, Any]:
    review_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "generate_recent_trade_review.py"),
        str(final_trades),
        str(candles),
        str(review_path),
        "--title",
        "TQQQ Online Quota1 Final Recent 30d Trade Review",
        "--case-prefix",
        "tqqq_online_q1",
        "--description",
        "TQQQ online quota=1 first eligible signal, close touch TTL3 limit, 15:15 ET cutoff, risk-balanced adaptive exit, fixed-initial entry filter, $0.03/share exit adverse stress.",
    ]
    daily_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "generate_recent_daily_pnl_chart.py"),
        str(final_trades),
        str(candles),
        str(daily_svg_path),
        "--title",
        "TQQQ Online Quota1 Final Recent 30d Daily Net PnL",
    ]
    review = subprocess.run(review_cmd, check=True, capture_output=True, text=True)
    daily = subprocess.run(daily_cmd, check=True, capture_output=True, text=True)
    return {
        "review_html": str(review_path),
        "review_csv": str(review_path.with_suffix(".csv")),
        "daily_pnl_svg": str(daily_svg_path),
        "daily_pnl_csv": str(daily_svg_path.with_suffix(".csv")),
        "review_stdout": json.loads(review.stdout),
        "daily_stdout": json.loads(daily.stdout),
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    lines = [
        "# TQQQ Online Quota=1 Validation",
        "",
        "## Conclusion",
        "",
        "- Selection was changed from end-of-day highest score to causal first eligible signal per day.",
        "- The hindsight reference is shown only as a comparison row.",
        "- The final row includes limit entry, 15:15 ET cutoff, adaptive exit, fixed-initial entry filter, and 3c/share adverse exit stress.",
        "",
        "## Selection",
        "",
        f"- online signals: {summary['selection']['online_signals']}",
        f"- hindsight top1 reference signals: {summary['selection']['hindsight_top1_reference_signals']}",
        f"- same exact signal: {summary['selection']['same_signal_count']} ({summary['selection']['same_signal_pct_of_online']:.1%} of online)",
        "",
        "## Metrics",
        "",
        "| layer | trades | win | payoff | all net | valid trades | valid win | valid net | recent trades | recent win | recent net | worst day | pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['layer']} | "
            f"{int(row['all_trades'])} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"{int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{int(row['recent_trades'])} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['all_worst_day']):,.2f} | "
            f"{'pass' if row.get('goal_shape_pass') else 'fail'} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- final trades: `{summary['final_trades']}`",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- recent K-line review: `{summary['review']['review_html']}`",
            f"- recent daily PnL: `{summary['review']['daily_pnl_svg']}`",
            "",
            "## Risk Notes",
            "",
            "- This removes the intraday ranking oracle, but still uses 1-minute OHLC replay; queue priority and same-bar path remain model assumptions.",
            "- The adaptive and entry-filter families are inherited from the previous research path; their thresholds are recalibrated only from causal training windows for this online signal set.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
