from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import date, timedelta
from itertools import combinations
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_aux_ml import model_feature_columns  # noqa: E402
from mine_tqqq_quota_regime_ml import (  # noqa: E402
    Gate,
    add_walk_forward_scores,
    apply_gates,
    build_single_gates,
    parse_float_csv,
    parse_int_csv,
    select_daily_quota,
)
from mine_tqqq_scalps import (  # noqa: E402
    Trade,
    candidate_row,
    group_signals,
    to_native,
    validation_split_date,
    write_rows,
    write_trades,
)
from mine_tqqq_tree_scalps import backtest_tree_candidate, label_probe_frame  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FEATURE_CACHE = ROOT_DIR / "data/research/tqqq_aux_ml_smoke/tqqq_aux_ml_features.csv"
DEFAULT_BASELINE = ROOT_DIR / "data/research/tqqq_metric_reprobe/rerun_candidate_summary.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_time_exit_reduction/fast_resolution_ml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine TQQQ candidates trained on true fast target resolution."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--baseline-label", default="rerun_highval_no_recent_loss")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--include-sides", default="long,short")
    parser.add_argument("--brackets", default="0.25:0.06:8,0.25:0.08:13,0.32:0.08:13,0.40:0.12:21,0.50:0.15:21,0.65:0.20:34,0.80:0.25:34")
    parser.add_argument("--quotas", default="1,2,3")
    parser.add_argument("--score-floors", default="0.70,0.80,0.88,0.94")
    parser.add_argument("--gate-quantiles", default="0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    parser.add_argument("--min-selected-signals", type=int, default=180)
    parser.add_argument("--pair-top-n", type=int, default=14)
    parser.add_argument("--disable-pairs", action="store_true")
    parser.add_argument("--max-time-exit-pct", type=float, default=0.20)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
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
    dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline(args.baseline_summary, args.baseline_label)
    features = pd.read_csv(args.feature_cache)
    sides = sorted(parse_csv_set(args.include_sides))
    features = features[features["side"].isin(sides)].reset_index(drop=True)
    features["date_ord"] = features["session_date"].map(date_ord)
    features = features.dropna(subset=["date_ord"]).reset_index(drop=True)
    features["date_ord"] = features["date_ord"].astype(int)
    feature_columns = model_feature_columns(features)

    brackets = parse_brackets(args.brackets)
    quotas = parse_int_csv(args.quotas)
    score_floors = parse_float_csv(args.score_floors)
    gate_quantiles = parse_float_csv(args.gate_quantiles)

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    best_goal_trades: list[Trade] = []
    best_goal_key: tuple[Any, ...] | None = None
    selected_snapshots: list[pd.DataFrame] = []

    total = max(1, len(sides) * len(brackets))
    progress = 0
    for side in sides:
        side_frame = features[features["side"].eq(side)].reset_index(drop=True)
        if side_frame.empty:
            continue
        x_all = side_frame[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        for bracket in brackets:
            progress += 1
            labeled = label_probe_frame(
                side_frame,
                sessions,
                target_per_share=bracket["target"],
                stop_per_share=bracket["stop"],
                max_hold_minutes=bracket["hold"],
                commission_per_share_side=args.commission_per_share_side,
            )
            labeled["label_fast_target"] = labeled["label_outcome"].eq("target")
            labeled["label_win"] = labeled["label_fast_target"]
            if labeled["label_fast_target"].nunique() < 2:
                continue
            scored, auc_values = add_walk_forward_scores(labeled, feature_columns, dates, score_floors, args)
            auc_mean = float(np.nanmean(auc_values)) if auc_values else 0.0
            print(
                f"fast-resolution {progress}/{total} side={side} "
                f"t={bracket['target']:.2f} s={bracket['stop']:.2f} h={bracket['hold']} "
                f"auc={auc_mean:.3f}",
                flush=True,
            )
            for quota in quotas:
                for score_floor in score_floors:
                    selected = select_daily_quota(scored, quota=quota, score_floor=score_floor)
                    selected_snapshots.append(
                        selected.assign(
                            bracket=f"t{bracket['target']:.2f}_s{bracket['stop']:.2f}_h{bracket['hold']}",
                            selection=f"top{quota}_floor{score_floor:.2f}",
                        )
                    )
                    if len(selected) < args.min_selected_signals:
                        continue
                    single_gates = build_single_gates(selected, split_date, gate_quantiles)
                    specs: list[tuple[Gate, ...]] = [tuple()]
                    specs.extend((gate,) for gate in single_gates)
                    single_rows: list[tuple[tuple[Any, ...], Gate]] = []
                    for gates in specs:
                        row, trades = evaluate_gates(
                            selected,
                            gates,
                            side=side,
                            quota=quota,
                            score_floor=score_floor,
                            auc_mean=auc_mean,
                            bracket=bracket,
                            sessions=sessions,
                            split_date=split_date,
                            recent_start=recent_start,
                            baseline=baseline,
                            args=args,
                        )
                        if row is None:
                            continue
                        rows.append(row)
                        key = sort_key(row)
                        if gates:
                            single_rows.append((key, gates[0]))
                        if best_key is None or key > best_key:
                            best_key = key
                            best_trades = trades
                        if row["goal_pass"] and (best_goal_key is None or goal_sort_key(row) > best_goal_key):
                            best_goal_key = goal_sort_key(row)
                            best_goal_trades = trades
                    if args.disable_pairs:
                        continue
                    single_rows.sort(key=lambda item: item[0], reverse=True)
                    pair_seed_gates = [item[1] for item in single_rows[: args.pair_top_n]]
                    seen_pairs: set[tuple[str, str]] = set()
                    for gate_a, gate_b in combinations(pair_seed_gates, 2):
                        pair_name = tuple(sorted((gate_a.name, gate_b.name)))
                        if pair_name in seen_pairs:
                            continue
                        seen_pairs.add(pair_name)
                        row, trades = evaluate_gates(
                            selected,
                            (gate_a, gate_b),
                            side=side,
                            quota=quota,
                            score_floor=score_floor,
                            auc_mean=auc_mean,
                            bracket=bracket,
                            sessions=sessions,
                            split_date=split_date,
                            recent_start=recent_start,
                            baseline=baseline,
                            args=args,
                        )
                        if row is None:
                            continue
                        rows.append(row)
                        key = sort_key(row)
                        if best_key is None or key > best_key:
                            best_key = key
                            best_trades = trades
                        if row["goal_pass"] and (best_goal_key is None or goal_sort_key(row) > best_goal_key):
                            best_goal_key = goal_sort_key(row)
                            best_goal_trades = trades

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "candidates.csv"
    write_rows(candidates_path, rows)
    if best_trades:
        write_trades(args.out_dir / "best_trades.csv", best_trades)
    if best_goal_trades:
        write_trades(args.out_dir / "goal_trades.csv", best_goal_trades)
    if selected_snapshots:
        pd.concat(selected_snapshots, ignore_index=True).to_csv(args.out_dir / "selected_signals.csv", index=False)

    summary = {
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "baseline_summary": str(args.baseline_summary),
        "baseline_label": args.baseline_label,
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "feature_rows": len(features),
        "model_features": len(feature_columns),
        "brackets": brackets,
        "tested_candidates": len(rows),
        "pass_baseline_candidates": sum(1 for row in rows if row["pass_baseline"]),
        "low_time_candidates": sum(1 for row in rows if row["all_time_exit_pct"] < args.max_time_exit_pct),
        "goal_candidates": sum(1 for row in rows if row["goal_pass"]),
        "baseline": baseline,
        "top_candidates": rows[:30],
        "output_files": {
            "candidates": str(candidates_path),
            "best_trades": str(args.out_dir / "best_trades.csv"),
            "goal_trades": str(args.out_dir / "goal_trades.csv"),
            "selected_signals": str(args.out_dir / "selected_signals.csv"),
            "report": str(args.out_dir / "report.md"),
            "summary": str(args.out_dir / "summary.json"),
        },
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def evaluate_gates(
    selected: pd.DataFrame,
    gates: tuple[Gate, ...],
    *,
    side: str,
    quota: int,
    score_floor: float,
    auc_mean: float,
    bracket: dict[str, Any],
    sessions: dict[str, Any],
    split_date: str,
    recent_start: date,
    baseline: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, list[Trade]]:
    filtered = apply_gates(selected, gates)
    if len(filtered) < args.min_selected_signals:
        return None, []
    grouped = group_signals(filtered)
    gate_name = "none" if not gates else "&".join(gate.name for gate in gates)
    target_rate = float(filtered["label_fast_target"].mean()) if len(filtered) else 0.0
    candidate = {
        "motif": "fast_resolution_ml",
        "side": side,
        "variant": "hgb_target_top_per_day",
        "filter_spec": f"top{quota}_floor{score_floor:.2f}_targetauc{auc_mean:.3f}|gate={gate_name}",
        "signal_count": len(filtered),
        "target_per_share": bracket["target"],
        "stop_per_share": bracket["stop"],
        "max_hold_minutes": bracket["hold"],
        "initial_capital": args.initial_capital,
        "commission_per_share_side": args.commission_per_share_side,
        "round_trip_commission_per_share": 2 * args.commission_per_share_side,
        "daily_loss_limit": args.daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
    }
    strategy_key = strategy_key_for(candidate)
    trades = backtest_tree_candidate(grouped, sessions, candidate, strategy_key=strategy_key)
    row = candidate_row(candidate, trades, split_date, recent_start, args)
    row["strategy_key"] = strategy_key
    row["quota_per_day"] = quota
    row["score_floor"] = score_floor
    row["walkforward_target_auc_mean"] = round(auc_mean, 6)
    row["gate_count"] = len(gates)
    row["gate_spec"] = gate_name
    row["selected_fast_target_rate"] = round(target_rate, 6)
    add_time_exit_pcts(row)
    row.update(pass_flags(row, baseline, args.max_time_exit_pct))
    return row, trades


def add_time_exit_pcts(row: dict[str, Any]) -> None:
    for scope in ("all", "validation", "recent"):
        trades = float(row.get(f"{scope}_trades", 0) or 0)
        exits = float(row.get(f"{scope}_time_exits", 0) or 0)
        row[f"{scope}_time_exit_pct"] = exits / trades if trades > 0 else 0.0


def pass_flags(row: dict[str, Any], baseline: dict[str, Any], max_time_exit_pct: float) -> dict[str, Any]:
    flags: dict[str, bool] = {}
    for scope in ("all", "validation", "recent"):
        for metric in ("trades", "win_rate", "payoff_ratio", "total_net_pnl", "worst_day"):
            key = f"{scope}_{metric}"
            flags[f"pass_{key}"] = row.get(key, 0) >= baseline[key]
    pass_baseline = all(flags.values())
    low_time = row["all_time_exit_pct"] < max_time_exit_pct
    return {
        **flags,
        "pass_metric_count": sum(1 for value in flags.values() if value),
        "pass_baseline": pass_baseline,
        "low_time_exit": low_time,
        "goal_pass": pass_baseline and low_time,
    }


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("goal_pass")),
        bool(row.get("pass_baseline")),
        int(row.get("pass_metric_count", 0)),
        -float(row.get("all_time_exit_pct", 1.0)),
        float(row.get("all_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("all_win_rate", 0.0)),
        float(row.get("all_payoff_ratio", 0.0)),
        int(row.get("all_trades", 0)),
    )


def goal_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        float(row.get("all_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        -float(row.get("all_time_exit_pct", 1.0)),
    )


def strategy_key_for(candidate: dict[str, Any]) -> str:
    return (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|"
        f"{candidate['filter_spec']}|t={float(candidate['target_per_share']):.2f}|"
        f"s={float(candidate['stop_per_share']):.2f}|h={int(candidate['max_hold_minutes'])}"
    )


def load_baseline(path: Path, label: str) -> dict[str, Any]:
    frame = pd.read_csv(path)
    matches = frame[frame["label"].eq(label)]
    if matches.empty:
        raise RuntimeError(f"No baseline label {label} in {path}")
    row = matches.iloc[0].to_dict()
    baseline: dict[str, Any] = {}
    for scope in ("all", "validation", "recent"):
        for metric in ("trades", "win_rate", "payoff_ratio", "total_net_pnl", "worst_day"):
            baseline[f"{scope}_{metric}"] = float(row[f"{scope}_{metric}"])
        trades = float(row[f"{scope}_trades"])
        baseline[f"{scope}_time_exit_pct"] = float(row[f"{scope}_time_exits"]) / trades if trades > 0 else 0.0
        baseline[f"{scope}_time_exits"] = float(row[f"{scope}_time_exits"])
    return baseline


def parse_brackets(raw: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid bracket {item!r}; expected target:stop:hold")
        target, stop, hold = parts
        rows.append({"target": float(target), "stop": float(stop), "hold": int(hold)})
    return rows


def parse_csv_set(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Fast-Resolution ML Probe",
        "",
        "## Summary",
        "",
        f"- data: `{summary['data']}`",
        f"- feature cache: `{summary['feature_cache']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}; recent start: {summary['recent_start']}",
        f"- feature rows: {summary['feature_rows']}; model features: {summary['model_features']}",
        f"- tested candidates: {summary['tested_candidates']}",
        f"- low time-exit candidates: {summary['low_time_candidates']}",
        f"- pass-baseline candidates: {summary['pass_baseline_candidates']}",
        f"- goal candidates: {summary['goal_candidates']}",
        "",
        "## Baseline",
        "",
    ]
    baseline = summary["baseline"]
    lines.append("| scope | trades | win | payoff | net PnL | worst day | time exit |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for scope in ("all", "validation", "recent"):
        lines.append(
            f"| {scope} | {baseline[f'{scope}_trades']:.0f} | "
            f"{baseline[f'{scope}_win_rate']:.2%} | {baseline[f'{scope}_payoff_ratio']:.3f} | "
            f"${baseline[f'{scope}_total_net_pnl']:,.2f} | ${baseline[f'{scope}_worst_day']:,.2f} | "
            f"{baseline[f'{scope}_time_exit_pct']:.2%} |"
        )
    lines.extend(["", "## Top Candidates", ""])
    top = summary["top_candidates"][:20]
    if not top:
        lines.append("No candidates were evaluated.")
    else:
        lines.append(
            "| rank | goal | pass | pass metrics | side | bracket | time exit | trades | win | payoff | net | valid net | recent net | gate |"
        )
        lines.append("|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for index, row in enumerate(top, start=1):
            bracket = f"t{row['target_per_share']:.2f}/s{row['stop_per_share']:.2f}/h{int(row['max_hold_minutes'])}"
            lines.append(
                f"| {index} | {row['goal_pass']} | {row['pass_baseline']} | "
                f"{row['pass_metric_count']} | {row['side']} | {bracket} | "
                f"{row['all_time_exit_pct']:.2%} | {row['all_trades']} | "
                f"{row['all_win_rate']:.2%} | {row['all_payoff_ratio']:.3f} | "
                f"${row['all_total_net_pnl']:,.2f} | ${row['validation_total_net_pnl']:,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} | `{row['gate_spec']}` |"
            )
    lines.extend(
        [
            "",
            "## Method",
            "",
            "The model label is `target` as the first true path outcome, not generic positive PnL. Backtests still use true target/stop/time-exit fills with stop-first handling for ambiguous bars.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
