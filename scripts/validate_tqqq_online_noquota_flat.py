from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import validate_tqqq_online_noquota as nq  # noqa: E402
import validate_tqqq_online_quota1 as q1  # noqa: E402
from evaluate_tqqq_limit_entry_execution import (  # noqa: E402
    find_fill,
    limit_for_anchor,
    simulate_filled_trade,
)
from mine_tqqq_quota_regime_ml import select_daily_quota  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows, write_trades  # noqa: E402
from optimize_tqqq_adaptive_exit import (  # noqa: E402
    EXTRA_EVENT_FIELDS,
    VARIANTS,
    build_adaptive_events,
    compute_feature_rows as compute_adaptive_feature_rows,
)
from optimize_tqqq_cutoff_exit_layer import (  # noqa: E402
    format_et,
    simulate_raw_events,
    summarize,
)
from optimize_tqqq_entry_filters import compute_feature_rows as compute_entry_feature_rows  # noqa: E402
from walkforward_tqqq_entry_filters import (  # noqa: E402
    WALK_EVENT_FIELDS,
    FilterFamily,
    build_walkforward_events,
    fold_result_rows,
)


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_online_noquota_flat_validation"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sessions = q1.load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(session_dates)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scored = q1.build_scored_frame(args, sessions, date_ord, session_dates)
    selected = nq.select_online_noquota(scored, args.score_floor)
    oracle_top1 = select_daily_quota(scored, quota=1, score_floor=args.score_floor)
    oracle_top1["motif"] = "fast_resolution_hindsight_top1"
    oracle_top1["variant"] = "hgb_target_top_per_day"
    write_rows(args.out_dir / "online_noquota_selected_signals.csv", selected.to_dict("records"))
    write_rows(args.out_dir / "hindsight_top1_reference_signals.csv", oracle_top1.to_dict("records"))

    signals = q1.build_execution_signals(selected, sessions)
    oracle_signals = q1.build_execution_signals(oracle_top1, sessions)
    exec_args = q1.build_exec_namespace(args)
    session_regimes = q1.build_session_regimes(sessions)
    cutoff_minutes = q1.parse_et_minutes(args.cutoff_et)
    cutoff_signals = [
        signal for signal in signals if q1.et_minutes(str(signal["signal_time"])) <= cutoff_minutes
    ]

    market_trades, market_skips = backtest_market_entries_flat(
        signals,
        sessions,
        exec_args,
        "online_noquota_flat_market",
    )
    oracle_market_trades = q1.backtest_market_entries(
        oracle_signals,
        sessions,
        exec_args,
        "hindsight_top1_market_reference",
    )
    touch_trades, touch_rows, touch_details, touch_skips = backtest_limit_enriched_flat(
        signals,
        sessions,
        exec_args,
        strategy_key="online_noquota_flat_limit_touch_ttl3",
        anchor=args.limit_anchor,
        fill_mode=args.fill_mode,
        ttl_bars=args.ttl_bars,
    )
    cutoff_trades, cutoff_rows, cutoff_details, cutoff_skips = backtest_limit_enriched_flat(
        cutoff_signals,
        sessions,
        exec_args,
        strategy_key="online_noquota_flat_limit_touch_ttl3_cutoff1515",
        anchor=args.limit_anchor,
        fill_mode=args.fill_mode,
        ttl_bars=args.ttl_bars,
    )

    write_trades(args.out_dir / "online_noquota_flat_market_trades.csv", market_trades)
    write_trades(args.out_dir / "hindsight_top1_market_reference_trades.csv", oracle_market_trades)
    write_rows(args.out_dir / "online_noquota_flat_touch_ttl3_trades.csv", touch_rows)
    write_rows(args.out_dir / "online_noquota_flat_touch_ttl3_fill_details.csv", touch_details)
    write_rows(args.out_dir / "online_noquota_flat_touch_ttl3_cutoff1515_trades.csv", cutoff_rows)
    write_rows(args.out_dir / "online_noquota_flat_touch_ttl3_cutoff1515_fill_details.csv", cutoff_details)

    raw_by_variant = {
        name: simulate_raw_events(cutoff_rows, sessions, spec) for name, spec in VARIANTS.items()
    }
    adaptive_feature_rows = compute_adaptive_feature_rows(cutoff_rows, sessions)
    adaptive_rule = q1.fixed_family_adaptive_rule(adaptive_feature_rows, split_date)
    adaptive_events, adaptive_switch_count = build_adaptive_events(
        raw_by_variant,
        adaptive_feature_rows,
        adaptive_rule,
        split_date,
    )
    adaptive_trades, adaptive_skips = price_and_enrich_flat(
        adaptive_events,
        exec_args,
        strategy_key=(
            "online_noquota_flat_touch_ttl3_cutoff1515|risk_balanced_adaptive|"
            f"{adaptive_rule.name}|adv={args.adverse_per_share:.2f}"
        ),
        adverse_per_share=args.adverse_per_share,
        session_regimes=session_regimes,
        extra_fields=EXTRA_EVENT_FIELDS,
    )
    write_rows(args.out_dir / "online_noquota_flat_touch_adaptive_risk_adv0p03_trades.csv", adaptive_trades)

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
    fixed_trades, fixed_skips = price_and_enrich_flat(
        fixed_events,
        exec_args,
        strategy_key=(
            "online_noquota_flat_touch_ttl3_cutoff1515|risk_balanced_adaptive|"
            f"{adaptive_rule.name}|fixed_initial_{entry_family.label}|"
            f"adv={args.adverse_per_share:.2f}"
        ),
        adverse_per_share=args.adverse_per_share,
        session_regimes=session_regimes,
        extra_fields=WALK_EVENT_FIELDS,
    )
    final_path = args.out_dir / "online_noquota_flat_final_fixed_filter_adv0p03_trades.csv"
    write_rows(final_path, fixed_trades)
    write_rows(args.out_dir / "online_noquota_flat_entry_filter_folds.csv", fold_result_rows(folds, "touch_risk_balanced", entry_family))

    rows = [
        nq.layer_result_row("hindsight_top1_market_reference", [asdict(t) for t in oracle_market_trades], split_date, recent_start),
        nq.layer_result_row("online_noquota_flat_market_overlay", [asdict(t) for t in market_trades], split_date, recent_start),
        nq.layer_result_row("online_noquota_flat_touch_ttl3", touch_rows, split_date, recent_start),
        nq.layer_result_row("online_noquota_flat_touch_ttl3_cutoff1515", cutoff_rows, split_date, recent_start),
        nq.layer_result_row("online_noquota_flat_touch_adaptive_risk_adv0.03", adaptive_trades, split_date, recent_start),
        nq.layer_result_row("online_noquota_flat_final_fixed_filter_adv0.03", fixed_trades, split_date, recent_start),
    ]
    if args.reference_final.exists():
        reference_trades = pd.read_csv(args.reference_final).to_dict("records")
        rows.append(
            nq.layer_result_row(
                "previous_hindsight_reference_final",
                reference_trades,
                split_date,
                recent_start,
                notes="Prior final file; kept only as comparison, not a causal result.",
            )
        )
    write_rows(args.out_dir / "online_noquota_flat_validation_summary.csv", rows)

    review_path = args.out_dir / "online_noquota_flat_final_recent_30d_trade_review.html"
    daily_svg_path = args.out_dir / "online_noquota_flat_final_recent_30d_daily_pnl.svg"
    artifact_summary = generate_review_artifacts(final_path, args.data, review_path, daily_svg_path)

    signal_count_by_day = Counter(str(row.session_date) for row in selected.itertuples())
    skip_stats = {
        "market_overlap_skips": market_skips,
        "touch_overlap_skips": touch_skips,
        "cutoff_overlap_skips": cutoff_skips,
        "adaptive_overlap_skips": adaptive_skips,
        "final_overlap_skips": fixed_skips,
    }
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
            "mode": "online no quota, flat-only capital constraint",
            "rule": "all eligible signals may be considered, but new entries are skipped while a prior position is open",
            "score_floor": args.score_floor,
            "signals": len(selected),
            "days_with_signals": len(signal_count_by_day),
            "avg_signals_per_signal_day": len(selected) / len(signal_count_by_day) if signal_count_by_day else 0.0,
            "max_signals_per_day": max(signal_count_by_day.values()) if signal_count_by_day else 0,
            "hindsight_top1_reference_signals": len(oracle_top1),
            **nq.signal_overlap(selected, oracle_top1),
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
            "capital_mode": "flat_only_full_notional",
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
        "overlap_skips": skip_stats,
        "concurrency": {
            "market": nq.max_open_positions([asdict(trade) for trade in market_trades]),
            "touch_ttl3": nq.max_open_positions(touch_rows),
            "touch_ttl3_cutoff1515": nq.max_open_positions(cutoff_rows),
            "adaptive": nq.max_open_positions(adaptive_trades),
            "final": nq.max_open_positions(fixed_trades),
        },
        "summary_csv": str(args.out_dir / "online_noquota_flat_validation_summary.csv"),
        "report": str(args.out_dir / "online_noquota_flat_validation_report.md"),
        "final_trades": str(final_path),
        "review": artifact_summary,
        "rows": rows,
    }
    (args.out_dir / "online_noquota_flat_validation_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "online_noquota_flat_validation_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate TQQQ causal no-quota selection with a flat-only capital constraint."
    )
    parser.add_argument("--data", type=Path, default=nq.DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=nq.DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reference-final", type=Path, default=nq.DEFAULT_REFERENCE_FINAL)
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
    return parser


def backtest_market_entries_flat(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    args: argparse.Namespace,
    strategy_key: str,
) -> tuple[list[q1.Trade], int]:
    trades: list[q1.Trade] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    next_available_by_date: dict[str, pd.Timestamp] = {}
    overlap_skips = 0
    for signal in signals:
        session_date = str(signal["session_date"])
        signal_ts = pd.Timestamp(str(signal["signal_time"]))
        if signal_ts <= next_available_by_date.get(session_date, pd.Timestamp.min.tz_localize("UTC")):
            overlap_skips += 1
            continue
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
        next_available_by_date[session_date] = pd.Timestamp(str(trade.exit_time))
    return trades, overlap_skips


def backtest_limit_enriched_flat(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    anchor: str,
    fill_mode: str,
    ttl_bars: int,
) -> tuple[list[q1.Trade], list[dict[str, Any]], list[dict[str, Any]], int]:
    trades: list[q1.Trade] = []
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    next_available_by_date: dict[str, pd.Timestamp] = {}
    overlap_skips = 0
    for signal in signals:
        session_date = str(signal["session_date"])
        signal_ts = pd.Timestamp(str(signal["signal_time"]))
        if signal_ts <= next_available_by_date.get(session_date, pd.Timestamp.min.tz_localize("UTC")):
            overlap_skips += 1
            details.append(q1.limit_detail(signal, anchor, fill_mode, ttl_bars, None, None, False, "flat_overlap_skip"))
            continue
        session = sessions[session_date]
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            details.append(q1.limit_detail(signal, anchor, fill_mode, ttl_bars, None, None, False, "daily_loss_stop"))
            continue
        limit_price = limit_for_anchor(session, int(signal["signal_index"]), anchor)
        fill = find_fill(session, int(signal["signal_index"]), limit_price, fill_mode, ttl_bars)
        if fill is None:
            details.append(q1.limit_detail(signal, anchor, fill_mode, ttl_bars, limit_price, None, False, "missed"))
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
            details.append(q1.limit_detail(signal, anchor, fill_mode, ttl_bars, limit_price, fill_index, False, "no_shares"))
            continue
        trades.append(trade)
        equity = trade.equity_after
        daily_net_by_date[session_date] += trade.net_pnl
        next_available_by_date[session_date] = pd.Timestamp(str(trade.exit_time))
        detail = q1.limit_detail(signal, anchor, fill_mode, ttl_bars, limit_price, fill_index, True, "filled")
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
    return trades, rows, details, overlap_skips


def price_and_enrich_flat(
    events: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    adverse_per_share: float,
    session_regimes: dict[str, dict[str, Any]],
    extra_fields: tuple[str, ...],
) -> tuple[list[dict[str, Any]], int]:
    trades, overlap_skips = price_events_flat(
        events,
        args,
        strategy_key=strategy_key,
        adverse_per_share=adverse_per_share,
    )
    extras_by_key = {
        event_key(event): {field: event.get(field, "") for field in extra_fields}
        for event in events
    }
    for trade in trades:
        trade.update(extras_by_key.get(event_key(trade), {}))
        session_date = str(trade["session_date"])
        regime = session_regimes.get(session_date, {})
        trade["month"] = session_date[:7]
        trade["vol_regime"] = regime.get("vol_regime", "unknown")
        trade["session_range_pct"] = regime.get("range_pct", "")
        trade["session_day_return"] = regime.get("day_return", "")
    return trades, overlap_skips


def price_events_flat(
    events: list[dict[str, Any]],
    args: argparse.Namespace,
    *,
    strategy_key: str,
    adverse_per_share: float,
) -> tuple[list[dict[str, Any]], int]:
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    next_available_by_date: dict[str, pd.Timestamp] = {}
    commission_side = float(args.commission_per_share_side)
    commission_per_share = 2 * commission_side
    overlap_skips = 0
    for row in sorted(events, key=lambda item: (str(item["session_date"]), int(item["signal_index"]), int(item["entry_index"]))):
        session_date = str(row["session_date"])
        signal_ts = pd.Timestamp(str(row["signal_time"]))
        if signal_ts <= next_available_by_date.get(session_date, pd.Timestamp.min.tz_localize("UTC")):
            overlap_skips += 1
            continue
        daily_net = daily_net_by_date[session_date]
        if daily_net <= -float(args.daily_loss_limit):
            continue
        entry = float(row["entry"])
        stop = float(row["stop"])
        stop_distance = max(0.0, entry - stop)
        remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net)
        max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
        max_capital_shares = math.floor(equity / max(entry + commission_side, 1e-9))
        shares = max(0, min(max_risk_shares, max_capital_shares))
        if shares <= 0:
            continue
        exit_price = float(row["exit"]) - adverse_per_share
        gross_per_share = exit_price - entry
        net_per_share = gross_per_share - commission_per_share
        net_pnl = net_per_share * shares
        trade = {
            "strategy_key": strategy_key,
            "session_date": session_date,
            "motif": row["motif"],
            "side": row["side"],
            "signal_index": int(row["signal_index"]),
            "signal_time": row["signal_time"],
            "signal_time_et": format_et(str(row["signal_time"])),
            "limit_price": round(float(row["limit_price"]), 6),
            "fill_mode": row["fill_mode"],
            "ttl_bars": int(row["ttl_bars"]),
            "fill_wait_minutes": int(row["fill_wait_minutes"]),
            "entry_index": int(row["entry_index"]),
            "exit_index": int(row["exit_index"]),
            "entry_time": row["entry_time"],
            "entry_time_et": format_et(str(row["entry_time"])),
            "exit_time": row["exit_time"],
            "exit_time_et": format_et(str(row["exit_time"])),
            "entry": round(entry, 6),
            "exit": round(exit_price, 6),
            "original_exit": round(float(row["exit"]), 6),
            "exit_adverse_per_share": round(adverse_per_share, 6),
            "stop": round(stop, 6),
            "target": round(float(row["target"]), 6),
            "gross_per_share": round(gross_per_share, 6),
            "commission_per_share": round(commission_per_share, 6),
            "net_per_share": round(net_per_share, 6),
            "shares": shares,
            "notional": round(entry * shares, 2),
            "equity_before": round(equity, 6),
            "equity_after": round(equity + net_pnl, 6),
            "net_pnl": round(net_pnl, 6),
            "outcome": row["outcome"],
            "hold_minutes": int(row["hold_minutes"]),
            "mfe": row.get("mfe", ""),
            "base_entry_index": int(row["base_entry_index"]),
            "anchor": row["anchor"],
            "original_entry": round(float(row["original_entry"]), 6),
            "original_net_pnl": round(float(row["original_net_pnl"]), 6),
            "original_outcome": row["original_outcome"],
        }
        trades.append(trade)
        equity = float(trade["equity_after"])
        daily_net_by_date[session_date] += float(trade["net_pnl"])
        next_available_by_date[session_date] = pd.Timestamp(str(trade["exit_time"]))
    return trades, overlap_skips


def event_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (str(row["session_date"]), int(row["signal_index"]), int(row["entry_index"]))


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
        "TQQQ Online No-Quota Flat Final Recent 30d Trade Review",
        "--case-prefix",
        "tqqq_online_noquota_flat",
        "--description",
        "TQQQ online no-quota flat-only full-notional account, close touch TTL3 limit, 15:15 ET cutoff, risk-balanced adaptive exit, fixed-initial entry filter, $0.03/share exit adverse stress.",
    ]
    daily_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "generate_recent_daily_pnl_chart.py"),
        str(final_trades),
        str(candles),
        str(daily_svg_path),
        "--title",
        "TQQQ Online No-Quota Flat Final Recent 30d Daily Net PnL",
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
    selection = summary["selection"]
    lines = [
        "# TQQQ Online No-Quota Flat Validation",
        "",
        "## Conclusion",
        "",
        "- Daily quota was removed, but the account must be flat before accepting the next signal.",
        "- This is the capital-constrained no-quota baseline for a full-notional single-account strategy.",
        "",
        "## Selection",
        "",
        f"- eligible signals: {selection['signals']}",
        f"- days with signals: {selection['days_with_signals']}",
        f"- average signals per signal day: {selection['avg_signals_per_signal_day']:.2f}",
        f"- max signals per day: {selection['max_signals_per_day']}",
        "",
        "## Overlap Skips",
        "",
        f"- final overlap skips: {summary['overlap_skips']['final_overlap_skips']}",
        f"- final max simultaneously open trades: {summary['concurrency']['final']['max_open']}",
        "",
        "## Metrics",
        "",
        "| layer | trades | win | payoff | all net | valid trades | valid win | valid net | recent trades | recent win | recent net | worst day | pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["rows"]:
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
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
