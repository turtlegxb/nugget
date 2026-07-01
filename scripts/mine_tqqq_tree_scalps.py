from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import date, timedelta
from itertools import product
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

from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    candidate_row,
    candidate_sort_key,
    group_signals,
    prefix_metrics,
    previous_move_pct,
    prior_context,
    round_cent,
    simulate_trade,
    summarize,
    to_native,
    validation_split_date,
    value_at,
    write_rows,
    write_trades,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_tree_probe_goal"

FEATURE_COLUMNS = (
    "minute",
    "close_pos",
    "bar_move_pct",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "volume_ratio",
    "vwap_distance_pct",
    "ema_diff_pct",
    "close_ema9_pct",
    "close_ema21_pct",
    "session_move_pct",
    "prev_1_move_pct",
    "prev_3_move_pct",
    "prev_5_move_pct",
    "prev_10_move_pct",
    "prev_15_move_pct",
    "prev_30_move_pct",
    "range_5_pct",
    "range_15_pct",
    "range_30_pct",
    "range_pos_10",
    "range_pos_30",
    "day_range_to_signal_pct",
    "distance_from_day_high_pct",
    "distance_from_day_low_pct",
    "opening_range_15_pct",
    "opening_range_30_pct",
    "opening_move_15_pct",
    "opening_move_30_pct",
    "prior_range_pct",
    "gap_pct",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine TQQQ every-minute market-entry scalps with simple tree/leaf filters."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--entry-start-minute", type=int, default=RTH_START_MINUTE + 5)
    parser.add_argument("--entry-cutoff-minute", type=int, default=950)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-signals", type=int, default=200)
    parser.add_argument("--min-train-signals", type=int, default=120)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--min-train-win-rate", type=float, default=0.56)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--beam-width", type=int, default=30)
    parser.add_argument("--rules-per-bracket", type=int, default=12)
    parser.add_argument("--limit-brackets", type=int, default=0)
    parser.add_argument("--bracket-offset", type=int, default=0)
    parser.add_argument("--include-sides", default="long,short")
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    features_path = args.feature_cache or args.out_dir / "tqqq_tree_probe_features.csv"
    if args.reuse_features and features_path.exists():
        features = pd.read_csv(features_path)
    else:
        features = build_probe_features(
            sessions,
            entry_start_minute=args.entry_start_minute,
            entry_cutoff_minute=args.entry_cutoff_minute,
        )
        features.to_csv(features_path, index=False)
    features = features[features["side"].isin(parse_csv_arg(args.include_sides))].reset_index(drop=True)

    brackets = build_brackets(args.commission_per_share_side)
    if args.bracket_offset > 0:
        brackets = brackets[args.bracket_offset :]
    if args.limit_brackets > 0:
        brackets = brackets[: args.limit_brackets]

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    total = max(1, len(brackets) * len(parse_csv_arg(args.include_sides)))
    progress = 0
    for side in sorted(parse_csv_arg(args.include_sides)):
        side_frame = features[features["side"] == side].reset_index(drop=True)
        if side_frame.empty:
            continue
        train_mask = (side_frame["session_date"].astype(str) < split_date).to_numpy()
        condition_cache = build_condition_cache(side_frame, train_mask)
        for bracket in brackets:
            progress += 1
            labeled = label_probe_frame(
                side_frame,
                sessions,
                target_per_share=float(bracket["target_per_share"]),
                stop_per_share=float(bracket["stop_per_share"]),
                max_hold_minutes=int(bracket["max_hold_minutes"]),
                commission_per_share_side=args.commission_per_share_side,
            )
            rules = mine_rules(labeled, train_mask, condition_cache, args)
            if progress == 1 or progress % 10 == 0:
                print(
                    f"TQQQ tree {progress}/{total} side={side} "
                    f"t={bracket['target_per_share']:.2f} s={bracket['stop_per_share']:.2f} "
                    f"h={bracket['max_hold_minutes']} rules={len(rules)}",
                    flush=True,
                )
            for rule in rules[: args.rules_per_bracket]:
                mask = apply_rule(labeled, rule["conditions"])
                if int(mask.sum()) < args.min_signals:
                    continue
                selected = labeled.loc[mask].copy()
                selected["motif"] = "tree_probe"
                selected["variant"] = "market_1m"
                grouped = group_signals(selected)
                candidate = {
                    "motif": "tree_probe",
                    "side": side,
                    "variant": "market_1m",
                    "filter_spec": rule_name(rule["conditions"]),
                    "signal_count": int(mask.sum()),
                    "target_per_share": float(bracket["target_per_share"]),
                    "stop_per_share": float(bracket["stop_per_share"]),
                    "max_hold_minutes": int(bracket["max_hold_minutes"]),
                    "initial_capital": args.initial_capital,
                    "commission_per_share_side": args.commission_per_share_side,
                    "round_trip_commission_per_share": 2 * args.commission_per_share_side,
                    "daily_loss_limit": args.daily_loss_limit,
                    "max_trades_per_day": args.max_trades_per_day,
                }
                strategy_key = tqqq_tree_strategy_key(candidate)
                trades = backtest_tree_candidate(grouped, sessions, candidate, strategy_key=strategy_key)
                row = candidate_row(candidate, trades, split_date, recent_start, args)
                row["strategy_key"] = strategy_key
                row["rule_json"] = json.dumps(rule["conditions"], separators=(",", ":"))
                row["train_rule_signals"] = rule["train_signals"]
                row["train_rule_win_rate"] = round(rule["train_win_rate"], 6)
                row["train_rule_avg_net_per_share"] = round(rule["train_avg_net_per_share"], 6)
                row["train_rule_payoff_ratio_per_share"] = round(rule["train_payoff_ratio_per_share"], 6)
                rows.append(row)
                key = candidate_sort_key(row)
                if best_key is None or key > best_key:
                    best_key = key
                    best_trades = trades

    rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_tree_probe_candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "tqqq_tree_probe_top_trades.csv"
    if best_trades:
        write_trades(top_trades_path, best_trades)

    report_path = args.out_dir / "tqqq_tree_probe_report.md"
    summary = {
        "data": str(args.data),
        "features": str(features_path),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "feature_rows": len(features),
        "brackets": len(brackets),
        "tested_candidates": len(rows),
        "formal_passes": sum(1 for row in rows if row["formal_pass"]),
        "goal_shape_passes": sum(
            1
            for row in rows
            if row["all_trades"] > args.min_all_trades
            and row["all_win_rate"] > args.target_win_rate
            and row["all_payoff_ratio"] > args.target_payoff_ratio
            and row["all_worst_day"] >= -args.daily_loss_limit - 1e-6
        ),
        "target": {
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "commission_per_share_side": args.commission_per_share_side,
            "max_trades_per_day": args.max_trades_per_day,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_payoff_ratio": args.target_payoff_ratio,
            "min_train_win_rate": args.min_train_win_rate,
            "max_depth": args.max_depth,
            "beam_width": args.beam_width,
            "rules_per_bracket": args.rules_per_bracket,
            "bracket_offset": args.bracket_offset,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(report_path),
        },
    }
    (args.out_dir / "tqqq_tree_probe_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(report_path, summary, best_trades)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_probe_features(
    sessions: dict[str, Any],
    *,
    entry_start_minute: int,
    entry_cutoff_minute: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    context_by_date = prior_context(sessions)
    for session_date in sorted(sessions):
        session = sessions[session_date]
        context = context_by_date.get(session_date, {})
        for signal_index in range(35, len(session) - 1):
            minute = int(session.minute[signal_index])
            if minute < entry_start_minute or minute >= entry_cutoff_minute:
                continue
            base = feature_row(session, session_date, signal_index, context)
            for side in ("long", "short"):
                rows.append({**base, "side": side})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["session_date", "entry_index", "side"]).reset_index(drop=True)


def feature_row(session: Any, session_date: str, signal_index: int, context: dict[str, float]) -> dict[str, Any]:
    entry_index = signal_index + 1
    open_ = float(session.open[signal_index])
    high = float(session.high[signal_index])
    low = float(session.low[signal_index])
    close = float(session.close[signal_index])
    price = max(close, 1e-9)
    bar_range = max(0.0, high - low)
    body = abs(close - open_)
    running_high = float(max(session.high[: signal_index + 1]))
    running_low = float(min(session.low[: signal_index + 1]))
    opening_15_end = min(15, len(session))
    opening_30_end = min(30, len(session))
    opening_range_15 = float(max(session.high[:opening_15_end]) - min(session.low[:opening_15_end]))
    opening_range_30 = float(max(session.high[:opening_30_end]) - min(session.low[:opening_30_end]))
    opening_move_15 = float(session.close[opening_15_end - 1]) - float(session.open[0])
    opening_move_30 = float(session.close[opening_30_end - 1]) - float(session.open[0])
    row = {
        "session_date": session_date,
        "signal_time": session.timestamp[signal_index],
        "entry_time": session.timestamp[entry_index],
        "signal_index": signal_index,
        "entry_index": entry_index,
        "minute": int(session.minute[signal_index]),
        "entry": float(session.open[entry_index]),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "close_pos": 0.5 if bar_range == 0.0 else (close - low) / bar_range,
        "bar_move_pct": (close - open_) / max(open_, 1e-9),
        "body_pct": body / price,
        "upper_wick_pct": max(0.0, high - max(open_, close)) / price,
        "lower_wick_pct": max(0.0, min(open_, close) - low) / price,
        "volume_ratio": value_at(session.volume_ratio_20, signal_index),
        "vwap_distance_pct": (close - value_at(session.vwap, signal_index)) / price,
        "ema_diff_pct": (value_at(session.ema[9], signal_index) - value_at(session.ema[21], signal_index)) / price,
        "close_ema9_pct": (close - value_at(session.ema[9], signal_index)) / price,
        "close_ema21_pct": (close - value_at(session.ema[21], signal_index)) / price,
        "session_move_pct": (close - float(session.open[0])) / max(float(session.open[0]), 1e-9),
        "prev_1_move_pct": previous_move_pct(session, signal_index, 1),
        "prev_3_move_pct": previous_move_pct(session, signal_index, 3),
        "prev_5_move_pct": previous_move_pct(session, signal_index, 5),
        "prev_10_move_pct": previous_move_pct(session, signal_index, 10),
        "prev_15_move_pct": previous_move_pct(session, signal_index, 15),
        "prev_30_move_pct": previous_move_pct(session, signal_index, 30),
        "range_5_pct": rolling_range_pct(session, signal_index, 5, price),
        "range_15_pct": rolling_range_pct(session, signal_index, 15, price),
        "range_30_pct": rolling_range_pct(session, signal_index, 30, price),
        "range_pos_10": rolling_range_pos(session, signal_index, 10, close),
        "range_pos_30": rolling_range_pos(session, signal_index, 30, close),
        "day_range_to_signal_pct": (running_high - running_low) / price,
        "distance_from_day_high_pct": (running_high - close) / price,
        "distance_from_day_low_pct": (close - running_low) / price,
        "opening_range_15_pct": opening_range_15 / max(float(session.open[0]), 1e-9),
        "opening_range_30_pct": opening_range_30 / max(float(session.open[0]), 1e-9),
        "opening_move_15_pct": opening_move_15 / max(float(session.open[0]), 1e-9),
        "opening_move_30_pct": opening_move_30 / max(float(session.open[0]), 1e-9),
        **context,
    }
    return row


def rolling_range_pct(session: Any, index: int, lookback: int, price: float) -> float:
    start = max(0, index - lookback + 1)
    return (float(max(session.high[start : index + 1])) - float(min(session.low[start : index + 1]))) / price


def rolling_range_pos(session: Any, index: int, lookback: int, close: float) -> float:
    start = max(0, index - lookback + 1)
    high = float(max(session.high[start : index + 1]))
    low = float(min(session.low[start : index + 1]))
    span = high - low
    if span <= 0:
        return 0.5
    return (close - low) / span


def label_probe_frame(
    frame: pd.DataFrame,
    sessions: dict[str, Any],
    *,
    target_per_share: float,
    stop_per_share: float,
    max_hold_minutes: int,
    commission_per_share_side: float,
) -> pd.DataFrame:
    net_values: list[float] = []
    outcomes: list[str] = []
    exit_offsets: list[int] = []
    commission_per_share = 2 * commission_per_share_side
    for row in frame.itertuples(index=False):
        session = sessions[str(row.session_date)]
        entry_index = int(row.entry_index)
        side = str(row.side)
        entry = float(session.open[entry_index])
        if side == "long":
            target = round_cent(entry + target_per_share)
            stop = round_cent(entry - stop_per_share)
        else:
            target = round_cent(entry - target_per_share)
            stop = round_cent(entry + stop_per_share)
        max_exit_index = min(len(session) - 1, entry_index + max_hold_minutes)
        exit_index = max_exit_index
        exit_price = float(session.close[max_exit_index])
        outcome = "time_exit"
        for index in range(entry_index, max_exit_index + 1):
            open_price = float(session.open[index])
            if index > entry_index:
                if side == "long" and open_price <= stop:
                    exit_index = index
                    exit_price = open_price
                    outcome = "stop_gap_open"
                    break
                if side == "short" and open_price >= stop:
                    exit_index = index
                    exit_price = open_price
                    outcome = "stop_gap_open"
                    break
            if side == "long":
                stop_hit = float(session.low[index]) <= stop
                target_hit = float(session.high[index]) >= target
            else:
                stop_hit = float(session.high[index]) >= stop
                target_hit = float(session.low[index]) <= target
            if stop_hit and target_hit:
                exit_index = index
                exit_price = stop
                outcome = "ambiguous_stop"
                break
            if stop_hit:
                exit_index = index
                exit_price = stop
                outcome = "stop"
                break
            if target_hit:
                exit_index = index
                exit_price = target
                outcome = "target"
                break
        gross = exit_price - entry if side == "long" else entry - exit_price
        net_values.append(gross - commission_per_share)
        outcomes.append(outcome)
        exit_offsets.append(max(0, exit_index - entry_index))
    labeled = frame.copy()
    labeled["label_net_per_share"] = net_values
    labeled["label_win"] = np.array(net_values) > 0
    labeled["label_outcome"] = outcomes
    labeled["label_exit_offset"] = exit_offsets
    return labeled


def build_condition_cache(frame: pd.DataFrame, train_mask: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in FEATURE_COLUMNS:
        if feature not in frame.columns:
            continue
        values = pd.to_numeric(frame[feature], errors="coerce")
        train_values = values[train_mask].replace([np.inf, -np.inf], np.nan).dropna()
        if len(train_values) < 50:
            continue
        thresholds = sorted(
            {
                float(value)
                for value in train_values.quantile([0.12, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.88]).values
                if math.isfinite(float(value))
            }
        )
        full_values = values.to_numpy(dtype=float)
        for threshold in thresholds:
            le_mask = np.isfinite(full_values) & (full_values <= threshold)
            gt_mask = np.isfinite(full_values) & (full_values > threshold)
            rows.append({"feature": feature, "op": "<=", "threshold": threshold, "mask": le_mask})
            rows.append({"feature": feature, "op": ">", "threshold": threshold, "mask": gt_mask})
    return rows


def mine_rules(
    labeled: pd.DataFrame,
    train_mask: np.ndarray,
    condition_cache: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    labels = labeled["label_win"].to_numpy(dtype=bool)
    net = labeled["label_net_per_share"].to_numpy(dtype=float)
    start = {
        "conditions": [],
        "mask": train_mask.copy(),
        "score": (-1.0, -1.0, 0),
    }
    beam = [start]
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _depth in range(1, max(1, args.max_depth) + 1):
        next_nodes: list[dict[str, Any]] = []
        for node in beam:
            used = {(item["feature"], item["op"], round(float(item["threshold"]), 12)) for item in node["conditions"]}
            for condition in condition_cache:
                key = (condition["feature"], condition["op"], round(float(condition["threshold"]), 12))
                if key in used:
                    continue
                child_mask = node["mask"] & condition["mask"]
                metrics = raw_rule_metrics(child_mask, labels, net)
                if metrics["signals"] < args.min_train_signals:
                    continue
                conditions = [
                    *node["conditions"],
                    {
                        "feature": condition["feature"],
                        "op": condition["op"],
                        "threshold": round(float(condition["threshold"]), 10),
                    },
                ]
                name = rule_name(conditions)
                if name in seen:
                    continue
                seen.add(name)
                score = rule_score(metrics)
                child = {"conditions": conditions, "mask": child_mask, "score": score, **metrics}
                next_nodes.append(child)
                if (
                    metrics["win_rate"] >= args.min_train_win_rate
                    and metrics["avg_net_per_share"] > 0
                    and metrics["payoff_ratio_per_share"] > args.target_payoff_ratio
                ):
                    candidates.append(
                        {
                            "conditions": conditions,
                            "train_signals": metrics["signals"],
                            "train_win_rate": metrics["win_rate"],
                            "train_avg_net_per_share": metrics["avg_net_per_share"],
                            "train_payoff_ratio_per_share": metrics["payoff_ratio_per_share"],
                            "score": score,
                        }
                    )
        next_nodes.sort(key=lambda item: item["score"], reverse=True)
        beam = next_nodes[: args.beam_width]
        if not beam:
            break
    candidates.sort(key=lambda item: item["score"], reverse=True)
    deduped: list[dict[str, Any]] = []
    names: set[str] = set()
    for item in candidates:
        name = rule_name(item["conditions"])
        if name in names:
            continue
        names.add(name)
        deduped.append(item)
    return deduped


def raw_rule_metrics(mask: np.ndarray, labels: np.ndarray, net: np.ndarray) -> dict[str, Any]:
    signals = int(mask.sum())
    if signals <= 0:
        return {
            "signals": 0,
            "win_rate": 0.0,
            "avg_net_per_share": 0.0,
            "payoff_ratio_per_share": 0.0,
        }
    selected_net = net[mask]
    wins = selected_net[selected_net > 0]
    losses = selected_net[selected_net <= 0]
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    return {
        "signals": signals,
        "win_rate": float(labels[mask].mean()),
        "avg_net_per_share": float(selected_net.mean()),
        "payoff_ratio_per_share": avg_win / abs(avg_loss) if avg_loss < 0 else 0.0,
    }


def rule_score(metrics: dict[str, Any]) -> tuple[float, float, float, int]:
    support_score = min(0.08, math.log(max(metrics["signals"], 1)) / 100.0)
    return (
        float(metrics["win_rate"]),
        min(0.10, max(-0.10, float(metrics["avg_net_per_share"]))),
        min(2.0, float(metrics["payoff_ratio_per_share"])),
        int(metrics["signals"]),
    )


def apply_rule(frame: pd.DataFrame, conditions: list[dict[str, Any]]) -> np.ndarray:
    mask = np.ones(len(frame), dtype=bool)
    for condition in conditions:
        values = pd.to_numeric(frame[condition["feature"]], errors="coerce").to_numpy(dtype=float)
        threshold = float(condition["threshold"])
        if condition["op"] == "<=":
            mask &= np.isfinite(values) & (values <= threshold)
        else:
            mask &= np.isfinite(values) & (values > threshold)
    return mask


def rule_name(conditions: list[dict[str, Any]]) -> str:
    if not conditions:
        return "all"
    return "&".join(
        f"{item['feature']}{item['op']}{format_threshold(float(item['threshold']))}" for item in conditions
    )


def format_threshold(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.5f}".rstrip("0").rstrip(".")


def build_brackets(commission_side: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target, stop, hold in product(
        (0.18, 0.25, 0.32, 0.40, 0.50, 0.65, 0.80),
        (0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30),
        (2, 3, 5, 8, 13),
    ):
        static_payoff = (target - 2 * commission_side) / max(stop + 2 * commission_side, 1e-9)
        if static_payoff <= 1.0:
            continue
        rows.append(
            {
                "target_per_share": target,
                "stop_per_share": stop,
                "max_hold_minutes": hold,
                "static_net_payoff_ratio": static_payoff,
            }
        )
    return rows


def backtest_tree_candidate(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    *,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    max_trades_per_day = int(candidate["max_trades_per_day"])
    daily_loss_limit = float(candidate["daily_loss_limit"])
    equity = float(candidate["initial_capital"])
    for session_date in sorted(grouped):
        session = sessions[session_date]
        last_exit_index = -1
        daily_count = 0
        daily_net = 0.0
        for signal in grouped[session_date]:
            entry_index = int(signal["entry_index"])
            if entry_index <= last_exit_index:
                continue
            if daily_net <= -daily_loss_limit:
                break
            if daily_count >= max_trades_per_day:
                break
            trade = simulate_trade(
                session,
                session_date,
                signal,
                candidate,
                strategy_key,
                equity_before=equity,
                daily_net=daily_net,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            last_exit_index = trade.exit_index
            daily_count += 1
    return trades


def tqqq_tree_strategy_key(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|{candidate['filter_spec']}|"
        f"t={float(candidate['target_per_share']):.2f}|s={float(candidate['stop_per_share']):.2f}|"
        f"h={int(candidate['max_hold_minutes'])}"
    )


def write_report(path: Path, summary: dict[str, Any], trades: list[Trade]) -> None:
    top = summary["top_candidates"][:10]
    lines = [
        "# TQQQ Tree-Probe Scalp Research",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- feature rows: {summary['feature_rows']}; brackets: {summary['brackets']}; candidates: {summary['tested_candidates']}",
        f"- formal passes: {summary['formal_passes']}; goal shape passes: {summary['goal_shape_passes']}",
        "",
        "## Top Candidates",
        "",
    ]
    if top:
        lines.append("| rank | pass | strategy | trades | win | payoff | net | worst day | valid trades | valid win | valid payoff | valid net |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['formal_pass']} | `{row['strategy_key']}` | {row['all_trades']} | "
                f"{row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
                f"${row['all_total_net_pnl']:,.2f} | ${row['all_worst_day']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"{row['validation_payoff_ratio']:.2f} | ${row['validation_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    if trades:
        metrics = summarize(trades)
        lines.extend(
            [
                "",
                "## Current Top Path",
                "",
                f"- trades: {metrics['trades']}, win: {metrics['win_rate']:.1%}, payoff: {metrics['payoff_ratio']:.2f}",
                f"- total net: ${metrics['total_net_pnl']:.2f}, worst day: ${metrics['worst_day']:.2f}",
                f"- ending equity: ${metrics['ending_equity']:.2f}, return: {metrics['return_pct']:.2%}",
            ]
        )
    lines.extend(
        [
            "",
            "## Risk Note",
            "",
            "This is a leaf-rule miner, not a predictive model with a stable law behind it. Any pass needs a separate stability audit because the edge may be a regime fragment rather than a replicable manufacturing process.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


if __name__ == "__main__":
    raise SystemExit(main())
