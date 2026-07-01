from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, timedelta
from itertools import product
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
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    candidate_row,
    candidate_sort_key,
    group_signals,
    to_native,
    validation_split_date,
    write_rows,
    write_trades,
)
from mine_tqqq_tree_scalps import (  # noqa: E402
    FEATURE_COLUMNS,
    build_brackets,
    build_probe_features,
    label_probe_frame,
    summarize,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_aux_ml_goal"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv"
DEFAULT_SPY = ROOT_DIR / "data/training/spy_1m_730d_polygon.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward TQQQ scalp miner with QQQ/SPY/UVXY context.")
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
    parser.add_argument("--min-signals", type=int, default=500)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--include-sides", default="long,short")
    parser.add_argument("--quantiles", default="0.84,0.88,0.90,0.92,0.94,0.96,0.98")
    parser.add_argument("--limit-brackets", type=int, default=0)
    parser.add_argument("--bracket-offset", type=int, default=0)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    feature_path = args.feature_cache or args.out_dir / "tqqq_aux_ml_features.csv"
    if args.reuse_features and feature_path.exists():
        features = pd.read_csv(feature_path)
    else:
        features = build_aux_feature_frame(args, sessions)
        features.to_csv(feature_path, index=False)

    features = features[features["side"].isin(parse_csv_arg(args.include_sides))].reset_index(drop=True)
    feature_columns = model_feature_columns(features)
    dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    features["date_ord"] = features["session_date"].map(date_ord)

    brackets = build_brackets(args.commission_per_share_side)
    if args.bracket_offset > 0:
        brackets = brackets[args.bracket_offset :]
    if args.limit_brackets > 0:
        brackets = brackets[: args.limit_brackets]
    quantiles = sorted(parse_float_csv(args.quantiles))

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    progress = 0
    total = max(1, len(parse_csv_arg(args.include_sides)) * len(brackets))
    for side in sorted(parse_csv_arg(args.include_sides)):
        side_frame = features[features["side"] == side].reset_index(drop=True)
        if side_frame.empty:
            continue
        x_all = side_frame[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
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
            y = labeled["label_win"].astype(int).to_numpy()
            date_values = labeled["date_ord"].to_numpy(dtype=int)
            selections = walk_forward_select(
                x_all,
                y,
                date_values,
                dates,
                quantiles,
                args,
            )
            if progress == 1 or progress % 10 == 0:
                produced = sum(len(item) for item in selections.values())
                print(
                    f"TQQQ aux-ml {progress}/{total} side={side} "
                    f"t={bracket['target_per_share']:.2f} s={bracket['stop_per_share']:.2f} "
                    f"h={bracket['max_hold_minutes']} selected={produced}",
                    flush=True,
                )
            for quantile, selected_indices in selections.items():
                if len(selected_indices) < args.min_signals:
                    continue
                selected = labeled.iloc[selected_indices].copy()
                selected = selected.sort_values(["session_date", "entry_index"]).reset_index(drop=True)
                selected["motif"] = "aux_ml"
                selected["variant"] = "hgb_walkforward"
                grouped = group_signals(selected)
                auc_values = [value for value in selections.metrics.get(quantile, []) if math.isfinite(value)]
                auc_mean = sum(auc_values) / len(auc_values) if auc_values else 0.0
                candidate = {
                    "motif": "aux_ml",
                    "side": side,
                    "variant": "hgb_walkforward",
                    "filter_spec": f"q{quantile:.2f}_auc{auc_mean:.3f}",
                    "signal_count": len(selected),
                    "target_per_share": float(bracket["target_per_share"]),
                    "stop_per_share": float(bracket["stop_per_share"]),
                    "max_hold_minutes": int(bracket["max_hold_minutes"]),
                    "initial_capital": args.initial_capital,
                    "commission_per_share_side": args.commission_per_share_side,
                    "round_trip_commission_per_share": 2 * args.commission_per_share_side,
                    "daily_loss_limit": args.daily_loss_limit,
                    "max_trades_per_day": args.max_trades_per_day,
                }
                strategy_key = strategy_key_for(candidate)
                trades = backtest_aux_candidate(grouped, sessions, candidate, strategy_key=strategy_key)
                row = candidate_row(candidate, trades, split_date, recent_start, args)
                row["strategy_key"] = strategy_key
                row["walkforward_quantile"] = quantile
                row["walkforward_auc_mean"] = round(auc_mean, 6)
                row["walkforward_blocks"] = len(auc_values)
                rows.append(row)
                key = candidate_sort_key(row)
                if best_key is None or key > best_key:
                    best_key = key
                    best_trades = trades

    rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_aux_ml_candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "tqqq_aux_ml_top_trades.csv"
    if best_trades:
        write_trades(top_trades_path, best_trades)

    report_path = args.out_dir / "tqqq_aux_ml_report.md"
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
            "train_sessions": args.train_sessions,
            "test_sessions": args.test_sessions,
            "warmup_sessions": args.warmup_sessions,
            "quantiles": quantiles,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "features": str(feature_path),
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(report_path),
        },
    }
    (args.out_dir / "tqqq_aux_ml_summary.json").write_text(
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


def build_aux_feature_frame(args: argparse.Namespace, sessions: dict[str, Any]) -> pd.DataFrame:
    base_path = args.base_feature_cache or args.out_dir / "tqqq_base_probe_features.csv"
    if base_path.exists():
        base = pd.read_csv(base_path)
    else:
        base = build_probe_features(
            sessions,
            entry_start_minute=args.entry_start_minute,
            entry_cutoff_minute=args.entry_cutoff_minute,
        )
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base.to_csv(base_path, index=False)
    base["_dt"] = pd.to_datetime(base["signal_time"], utc=True)
    base = base.sort_values("_dt").reset_index(drop=True)
    merged = base
    for symbol, path in (("qqq", args.qqq), ("spy", args.spy), ("uvxy", args.uvxy)):
        aux = build_symbol_features(symbol, path)
        merged = pd.merge_asof(
            merged.sort_values("_dt"),
            aux.sort_values("_dt"),
            on="_dt",
            direction="backward",
            tolerance=pd.Timedelta(seconds=90),
        )
    merged = add_cross_features(merged)
    aux_columns = [column for column in merged.columns if column.startswith(("qqq_", "spy_", "uvxy_", "x_"))]
    merged = merged.dropna(subset=aux_columns).reset_index(drop=True)
    merged = merged.drop(columns=["_dt"])
    return merged


def build_symbol_features(symbol: str, path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["_dt"] = pd.to_datetime(frame["timestamp"], utc=True)
    eastern = frame["_dt"].dt.tz_convert("America/New_York")
    frame["session_date"] = eastern.dt.date.astype(str)
    frame["minute"] = eastern.dt.hour * 60 + eastern.dt.minute
    frame = frame[(frame["minute"] >= 570) & (frame["minute"] <= 960)].copy()
    frame = frame.sort_values(["session_date", "_dt"]).reset_index(drop=True)
    grouped = frame.groupby("session_date", sort=False)
    close = frame["close"].astype(float)
    open_ = frame["open"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    session_open = grouped["open"].transform("first").astype(float)
    running_high = grouped["high"].cummax().astype(float)
    running_low = grouped["low"].cummin().astype(float)
    out = pd.DataFrame({"_dt": frame["_dt"]})
    prefix = symbol.lower()
    out[f"{prefix}_bar_move_pct"] = (close - open_) / open_.replace(0, np.nan)
    out[f"{prefix}_session_move_pct"] = (close - session_open) / session_open.replace(0, np.nan)
    out[f"{prefix}_day_range_pct"] = (running_high - running_low) / close.replace(0, np.nan)
    out[f"{prefix}_distance_high_pct"] = (running_high - close) / close.replace(0, np.nan)
    out[f"{prefix}_distance_low_pct"] = (close - running_low) / close.replace(0, np.nan)
    out[f"{prefix}_close_pos"] = ((close - low) / (high - low).replace(0, np.nan)).fillna(0.5)
    for lookback in (1, 3, 5, 10, 15, 30):
        shifted = grouped["close"].shift(lookback).astype(float)
        out[f"{prefix}_prev_{lookback}_move_pct"] = (close - shifted) / shifted.replace(0, np.nan)
    ret_1 = grouped["close"].pct_change().replace([np.inf, -np.inf], np.nan)
    out[f"{prefix}_ret_std_15"] = ret_1.groupby(frame["session_date"]).transform(lambda s: s.rolling(15, min_periods=5).std())
    out[f"{prefix}_ret_std_30"] = ret_1.groupby(frame["session_date"]).transform(lambda s: s.rolling(30, min_periods=8).std())
    volume = frame["volume"].astype(float)
    rolling_volume = volume.groupby(frame["session_date"]).transform(lambda s: s.rolling(20, min_periods=5).mean())
    out[f"{prefix}_volume_ratio_20"] = volume / rolling_volume.replace(0, np.nan)
    return out


def add_cross_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["x_qqq_minus_spy_session"] = out["qqq_session_move_pct"] - out["spy_session_move_pct"]
    out["x_qqq_minus_spy_prev_5"] = out["qqq_prev_5_move_pct"] - out["spy_prev_5_move_pct"]
    out["x_tqqq_minus_3qqq_session"] = out["session_move_pct"] - 3.0 * out["qqq_session_move_pct"]
    out["x_tqqq_minus_3qqq_prev_5"] = out["prev_5_move_pct"] - 3.0 * out["qqq_prev_5_move_pct"]
    out["x_risk_on_session"] = out["qqq_session_move_pct"] - out["uvxy_session_move_pct"]
    out["x_risk_on_prev_5"] = out["qqq_prev_5_move_pct"] - out["uvxy_prev_5_move_pct"]
    out["x_uvxy_vs_spy_prev_10"] = out["uvxy_prev_10_move_pct"] + out["spy_prev_10_move_pct"]
    return out


def model_feature_columns(features: pd.DataFrame) -> list[str]:
    candidates = [column for column in FEATURE_COLUMNS if column in features.columns]
    candidates += [
        column
        for column in features.columns
        if column.startswith(("tqqq_", "qqq_", "spy_", "uvxy_", "x_"))
    ]
    return sorted(dict.fromkeys(candidates))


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
            random_state=17,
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


def backtest_aux_candidate(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    *,
    strategy_key: str,
) -> list[Trade]:
    from mine_tqqq_tree_scalps import backtest_tree_candidate

    return backtest_tree_candidate(grouped, sessions, candidate, strategy_key=strategy_key)


def strategy_key_for(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|{candidate['filter_spec']}|"
        f"t={float(candidate['target_per_share']):.2f}|s={float(candidate['stop_per_share']):.2f}|"
        f"h={int(candidate['max_hold_minutes'])}"
    )


def write_report(path: Path, summary: dict[str, Any], trades: list[Trade]) -> None:
    top = summary["top_candidates"][:12]
    lines = [
        "# TQQQ Auxiliary ML Walk-Forward Research",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- aux: QQQ/SPY/UVXY",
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
            "The selected trades are out-of-sample walk-forward selections, but the model is still a behavioral filter, not a deterministic hedge. Any apparent edge must survive monthly stability and execution stress before becoming a live rule.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
