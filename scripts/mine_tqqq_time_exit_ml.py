from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from mine_tqqq_aux_ml import (  # noqa: E402
    build_aux_feature_frame,
    model_feature_columns,
)
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    candidate_row,
    candidate_sort_key,
    group_signals,
    round_cent,
    to_native,
    validation_split_date,
    write_rows,
    write_trades,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv"
DEFAULT_SPY = ROOT_DIR / "data/training/spy_1m_730d_polygon.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_time_exit_ml_goal"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine TQQQ fixed-time-exit scalp candidates with walk-forward ML selection."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-feature-cache", type=Path)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--reuse-features", action="store_true")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--entry-start-minute", type=int, default=RTH_START_MINUTE + 5)
    parser.add_argument("--entry-cutoff-minute", type=int, default=950)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--min-signals", type=int, default=250)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--include-sides", default="long,short")
    parser.add_argument("--holds", default="1,2,3,5,8,13,21,34,55")
    parser.add_argument("--min-win-per-share", default="0.0,0.04,0.08,0.12,0.18")
    parser.add_argument("--quantiles", default="0.90,0.94,0.96,0.98,0.99")
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feature_path = args.feature_cache or args.out_dir / "tqqq_time_exit_features.csv"
    if args.reuse_features and feature_path.exists():
        features = pd.read_csv(feature_path)
    else:
        features = build_aux_feature_frame(args, sessions)
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(feature_path, index=False)

    sides = sorted(parse_csv_arg(args.include_sides))
    features = features[features["side"].isin(sides)].reset_index(drop=True)
    feature_columns = model_feature_columns(features)
    dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    features["date_ord"] = features["session_date"].map(date_ord)

    holds = parse_int_csv(args.holds)
    min_wins = parse_float_csv(args.min_win_per_share)
    quantiles = sorted(parse_float_csv(args.quantiles))

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    progress = 0
    total = max(1, len(sides) * len(holds) * len(min_wins))
    for side in sides:
        side_frame = features[features["side"] == side].reset_index(drop=True)
        if side_frame.empty:
            continue
        x_all = side_frame[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        date_values = side_frame["date_ord"].to_numpy(dtype=int)
        for hold_minutes in holds:
            labeled = label_time_exit_frame(
                side_frame,
                sessions,
                hold_minutes=hold_minutes,
                commission_per_share_side=args.commission_per_share_side,
            )
            net = labeled["label_net_per_share"].to_numpy(dtype=float)
            for min_win in min_wins:
                progress += 1
                y = net > float(min_win)
                selections = walk_forward_select(x_all, y, date_values, dates, quantiles, args)
                produced = sum(len(item) for item in selections.values())
                if progress == 1 or progress % 10 == 0:
                    print(
                        f"TQQQ time-exit ML {progress}/{total} side={side} "
                        f"hold={hold_minutes} min_win={min_win:.2f} selected={produced}",
                        flush=True,
                    )
                for quantile, selected_indices in selections.items():
                    if len(selected_indices) < args.min_signals:
                        continue
                    selected = labeled.iloc[selected_indices].copy()
                    selected = selected.sort_values(["session_date", "entry_index"]).reset_index(drop=True)
                    selected["motif"] = "time_exit_ml"
                    selected["variant"] = "fixed_time"
                    grouped = group_signals(selected)
                    auc_values = [value for value in selections.metrics.get(quantile, []) if math.isfinite(value)]
                    auc_mean = sum(auc_values) / len(auc_values) if auc_values else 0.0
                    candidate = {
                        "motif": "time_exit_ml",
                        "side": side,
                        "variant": "fixed_time",
                        "filter_spec": f"q{quantile:.2f}_minwin{min_win:.2f}_auc{auc_mean:.3f}",
                        "signal_count": len(selected),
                        "target_per_share": 0.0,
                        "stop_per_share": 0.0,
                        "max_hold_minutes": int(hold_minutes),
                        "initial_capital": args.initial_capital,
                        "commission_per_share_side": args.commission_per_share_side,
                        "round_trip_commission_per_share": 2 * args.commission_per_share_side,
                        "daily_loss_limit": args.daily_loss_limit,
                        "max_trades_per_day": args.max_trades_per_day,
                    }
                    strategy_key = strategy_key_for(candidate)
                    trades = backtest_time_exit_candidate(grouped, sessions, candidate, strategy_key=strategy_key)
                    row = candidate_row(candidate, trades, split_date, recent_start, args)
                    row["strategy_key"] = strategy_key
                    row["walkforward_quantile"] = quantile
                    row["label_min_win_per_share"] = float(min_win)
                    row["walkforward_auc_mean"] = round(auc_mean, 6)
                    row["walkforward_blocks"] = len(auc_values)
                    rows.append(row)
                    key = candidate_sort_key(row)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_trades = trades

    rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_time_exit_ml_candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "tqqq_time_exit_ml_top_trades.csv"
    if best_trades:
        write_trades(top_trades_path, best_trades)

    report_path = args.out_dir / "tqqq_time_exit_ml_report.md"
    summary = {
        "data": str(args.data),
        "feature_path": str(feature_path),
        "auxiliary_data": {"qqq": str(args.qqq), "spy": str(args.spy), "uvxy": str(args.uvxy)},
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "feature_rows": len(features),
        "model_features": len(feature_columns),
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
            "train_sessions": args.train_sessions,
            "test_sessions": args.test_sessions,
            "warmup_sessions": args.warmup_sessions,
            "holds": holds,
            "min_win_per_share": min_wins,
            "quantiles": quantiles,
        },
        "assumptions": {
            "entry": "next one-minute bar open after signal",
            "exit": "fixed hold close unless daily-loss stop is touched first",
            "position_sizing": "full notional integer shares from current equity",
            "daily_loss_control": "intratrade protective stop sized to keep realized daily PnL above -limit before new trades",
            "slippage_per_share_side": 0.0,
            "overlap": "one open trade at a time per session",
        },
        "top_candidates": rows[:20],
        "output_files": {
            "features": str(feature_path),
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(report_path),
        },
    }
    (args.out_dir / "tqqq_time_exit_ml_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(report_path, summary, best_trades)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


class SelectionMap(dict):
    def __init__(self, *args: Any, metrics: dict[float, list[float]] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.metrics = metrics or {}


def label_time_exit_frame(
    frame: pd.DataFrame,
    sessions: dict[str, Any],
    *,
    hold_minutes: int,
    commission_per_share_side: float,
) -> pd.DataFrame:
    net_values: list[float] = []
    gross_values: list[float] = []
    exit_offsets: list[int] = []
    commission_per_share = 2 * commission_per_share_side
    for row in frame.itertuples(index=False):
        session = sessions[str(row.session_date)]
        entry_index = int(row.entry_index)
        side = str(row.side)
        exit_index = min(len(session) - 1, entry_index + hold_minutes)
        entry = float(session.open[entry_index])
        exit_price = float(session.close[exit_index])
        gross = exit_price - entry if side == "long" else entry - exit_price
        gross_values.append(gross)
        net_values.append(gross - commission_per_share)
        exit_offsets.append(max(0, exit_index - entry_index))
    labeled = frame.copy()
    labeled["label_gross_per_share"] = gross_values
    labeled["label_net_per_share"] = net_values
    labeled["label_win"] = np.array(net_values) > 0
    labeled["label_exit_offset"] = exit_offsets
    return labeled


def walk_forward_select(
    x_all: pd.DataFrame,
    y: np.ndarray,
    date_values: np.ndarray,
    dates: list[str],
    quantiles: list[float],
    args: argparse.Namespace,
) -> SelectionMap:
    selections: dict[float, list[int]] = {quantile: [] for quantile in quantiles}
    auc_metrics: dict[float, list[float]] = {quantile: [] for quantile in quantiles}
    y = np.asarray(y, dtype=int)
    for test_start in range(args.warmup_sessions, len(dates), args.test_sessions):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < 1000 or int(test_mask.sum()) == 0 or len(set(y[train_mask])) < 2:
            continue
        model = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2,
            random_state=23,
        )
        model.fit(x_all.loc[train_mask], y[train_mask])
        train_prob = model.predict_proba(x_all.loc[train_mask])[:, 1]
        test_prob = model.predict_proba(x_all.loc[test_mask])[:, 1]
        test_indices = np.where(test_mask)[0]
        try:
            auc = float(roc_auc_score(y[test_mask], test_prob))
        except ValueError:
            auc = math.nan
        for quantile in quantiles:
            threshold = float(np.quantile(train_prob, quantile))
            picked = test_indices[test_prob >= threshold]
            if len(picked):
                selections[quantile].extend(int(index) for index in picked)
            auc_metrics[quantile].append(auc)
    return SelectionMap({key: sorted(set(value)) for key, value in selections.items()}, metrics=auc_metrics)


def backtest_time_exit_candidate(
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
            trade = simulate_time_exit_trade(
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


def simulate_time_exit_trade(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    candidate: dict[str, Any],
    strategy_key: str,
    *,
    equity_before: float,
    daily_net: float,
) -> Trade | None:
    entry_index = int(signal["entry_index"])
    if entry_index >= len(session):
        return None
    side = str(signal["side"])
    entry = float(session.open[entry_index])
    commission_side = float(candidate["commission_per_share_side"])
    commission_per_share = 2 * commission_side
    daily_loss_limit = float(candidate["daily_loss_limit"])
    max_exit_index = min(len(session) - 1, entry_index + int(candidate["max_hold_minutes"]))
    if max_exit_index <= entry_index:
        return None
    max_capital_shares = math.floor(equity_before / max(entry + commission_side, 1e-9))
    if max_capital_shares <= 0:
        return None
    remaining_daily_loss = max(0.0, daily_loss_limit + daily_net)
    risk_distance = remaining_daily_loss / max_capital_shares - commission_per_share
    if risk_distance <= 0.0:
        return None
    shares = max_capital_shares
    if side == "long":
        stop = protective_stop(entry - risk_distance, side)
        target = round_cent(entry)
    else:
        stop = protective_stop(entry + risk_distance, side)
        target = round_cent(entry)

    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(entry_index, max_exit_index + 1):
        if side == "long" and float(session.low[index]) <= stop:
            exit_index = index
            exit_price = stop
            outcome = "stop"
            break
        if side == "short" and float(session.high[index]) >= stop:
            exit_index = index
            exit_price = stop
            outcome = "stop"
            break

    gross_per_share = exit_price - entry if side == "long" else entry - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    return Trade(
        strategy_key=strategy_key,
        session_date=session_date,
        motif=str(signal["motif"]),
        side=side,
        entry_index=entry_index,
        exit_index=exit_index,
        entry_time=session.timestamp[entry_index],
        exit_time=session.timestamp[exit_index],
        entry=round(entry, 6),
        exit=round(exit_price, 6),
        stop=round(stop, 6),
        target=round(target, 6),
        gross_per_share=round(gross_per_share, 6),
        commission_per_share=round(commission_per_share, 6),
        net_per_share=round(net_per_share, 6),
        shares=shares,
        notional=round(entry * shares, 2),
        equity_before=round(equity_before, 6),
        equity_after=round(equity_after, 6),
        net_pnl=round(net_pnl, 6),
        outcome=outcome,
        hold_minutes=max(0, exit_index - entry_index),
    )


def protective_stop(raw_stop: float, side: str) -> float:
    if side == "long":
        return math.ceil(raw_stop * 100.0 - 1e-9) / 100.0
    return math.floor(raw_stop * 100.0 + 1e-9) / 100.0


def strategy_key_for(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|"
        f"{candidate['filter_spec']}|hold={int(candidate['max_hold_minutes'])}"
    )


def write_report(path: Path, summary: dict[str, Any], trades: list[Trade]) -> None:
    top = summary["top_candidates"][:12]
    lines = [
        "# TQQQ Fixed-Time ML Scalp Research",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        "- aux: QQQ/SPY/UVXY",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- feature rows: {summary['feature_rows']}; model features: {summary['model_features']}",
        f"- tested candidates: {summary['tested_candidates']}",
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
        from mine_tqqq_scalps import summarize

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
            "This test removes profit targets and ordinary stop-loss geometry, but it still has a daily-loss stop. Treat any pass as a behavioral edge that needs month-by-month stability and execution stress before it is tradable.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
