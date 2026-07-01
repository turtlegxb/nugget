from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_aux_ml import model_feature_columns  # noqa: E402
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
from mine_tqqq_tree_scalps import backtest_tree_candidate, label_probe_frame  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FEATURE_CACHE = ROOT_DIR / "data/research/tqqq_aux_ml_smoke/tqqq_aux_ml_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_quota_regime_ml_probe"

GATE_FEATURES = [
    "qqq_ret_std_30",
    "uvxy_ret_std_30",
    "distance_from_day_low_pct",
    "distance_from_day_high_pct",
    "range_pos_30",
    "vwap_distance_pct",
    "session_move_pct",
    "qqq_session_move_pct",
    "spy_session_move_pct",
    "uvxy_session_move_pct",
    "x_risk_on_session",
    "gap_pct",
    "prev_15_move_pct",
    "prev_30_move_pct",
    "volume_ratio",
    "minute",
]


@dataclass(frozen=True)
class Gate:
    feature: str
    op: str
    threshold: float
    source_quantile: float

    @property
    def name(self) -> str:
        sign = "le" if self.op == "<=" else "ge"
        return f"{self.feature}_{sign}_{self.threshold:.6g}_q{self.source_quantile:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward TQQQ quota ML probe with train-derived regime gates."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--side", default="long")
    parser.add_argument("--target-per-share", type=float, default=1.50)
    parser.add_argument("--stop-per-share", type=float, default=0.80)
    parser.add_argument("--max-hold-minutes", type=int, default=55)
    parser.add_argument("--quotas", default="1,2,3")
    parser.add_argument("--score-floors", default="0.0,0.5")
    parser.add_argument("--gate-quantiles", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--min-selected-signals", type=int, default=180)
    parser.add_argument("--pair-top-n", type=int, default=24)
    parser.add_argument("--disable-pairs", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.feature_cache)
    features = features[features["side"].eq(args.side)].reset_index(drop=True)
    features["date_ord"] = features["session_date"].map(date_ord)
    features = features.dropna(subset=["date_ord"]).reset_index(drop=True)
    features["date_ord"] = features["date_ord"].astype(int)
    feature_columns = model_feature_columns(features)

    quotas = parse_int_csv(args.quotas)
    score_floors = parse_float_csv(args.score_floors)
    gate_quantiles = parse_float_csv(args.gate_quantiles)

    labeled = label_probe_frame(
        features,
        sessions,
        target_per_share=args.target_per_share,
        stop_per_share=args.stop_per_share,
        max_hold_minutes=args.max_hold_minutes,
        commission_per_share_side=args.commission_per_share_side,
    )
    scored, auc_values = add_walk_forward_scores(labeled, feature_columns, dates, score_floors, args)
    auc_mean = float(np.nanmean(auc_values)) if auc_values else 0.0

    rows: list[dict[str, Any]] = []
    best_trades: list[Trade] = []
    best_key: tuple[Any, ...] | None = None
    selected_snapshots: list[pd.DataFrame] = []

    for quota in quotas:
        for score_floor in score_floors:
            selected = select_daily_quota(scored, quota=quota, score_floor=score_floor)
            selected_snapshots.append(
                selected.assign(selection=f"top{quota}_floor{score_floor:.2f}")
            )
            if len(selected) < args.min_selected_signals:
                continue
            single_gates = build_single_gates(selected, split_date, gate_quantiles)
            specs: list[tuple[Gate, ...]] = [tuple()]
            specs.extend((gate,) for gate in single_gates)
            single_rows: list[tuple[tuple[Any, ...], tuple[Gate, ...], dict[str, Any], list[Trade]]] = []

            for gates in specs:
                row, trades = evaluate_gates(
                    selected,
                    gates,
                    quota=quota,
                    score_floor=score_floor,
                    auc_mean=auc_mean,
                    sessions=sessions,
                    split_date=split_date,
                    recent_start=recent_start,
                    args=args,
                )
                if row is None:
                    continue
                rows.append(row)
                key = robust_sort_key(row)
                if gates:
                    single_rows.append((key, gates, row, trades))
                if best_key is None or key > best_key:
                    best_key = key
                    best_trades = trades

            if args.disable_pairs:
                continue
            single_rows.sort(key=lambda item: item[0], reverse=True)
            pair_seed_gates = [item[1][0] for item in single_rows[: args.pair_top_n]]
            seen_pairs: set[tuple[str, str]] = set()
            for gate_a, gate_b in combinations(pair_seed_gates, 2):
                pair_name = tuple(sorted((gate_a.name, gate_b.name)))
                if pair_name in seen_pairs:
                    continue
                seen_pairs.add(pair_name)
                row, trades = evaluate_gates(
                    selected,
                    (gate_a, gate_b),
                    quota=quota,
                    score_floor=score_floor,
                    auc_mean=auc_mean,
                    sessions=sessions,
                    split_date=split_date,
                    recent_start=recent_start,
                    args=args,
                )
                if row is None:
                    continue
                rows.append(row)
                key = robust_sort_key(row)
                if best_key is None or key > best_key:
                    best_key = key
                    best_trades = trades

    rows.sort(key=robust_sort_key, reverse=True)
    candidates_path = args.out_dir / "candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "top_trades.csv"
    if best_trades:
        write_trades(top_trades_path, best_trades)
    if selected_snapshots:
        pd.concat(selected_snapshots, ignore_index=True).to_csv(args.out_dir / "selected_signals.csv", index=False)

    hard_passes = [row for row in rows if hard_pass(row, args)]
    robust_passes = [row for row in hard_passes if row["recent_trades"] >= 10 and row["recent_total_net_pnl"] > 0]
    formal_passes = [row for row in rows if row["formal_pass"]]
    summary = {
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "feature_rows": len(features),
        "model_features": len(feature_columns),
        "side": args.side,
        "target_per_share": args.target_per_share,
        "stop_per_share": args.stop_per_share,
        "max_hold_minutes": args.max_hold_minutes,
        "daily_loss_limit": args.daily_loss_limit,
        "commission_per_share_side": args.commission_per_share_side,
        "walkforward_auc_mean": round(auc_mean, 6),
        "walkforward_blocks": len(auc_values),
        "tested_candidates": len(rows),
        "hard_passes": len(hard_passes),
        "robust_recent_positive_passes": len(robust_passes),
        "formal_passes": len(formal_passes),
        "top_candidates": rows[:30],
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "selected_signals": str(args.out_dir / "selected_signals.csv"),
            "summary": str(args.out_dir / "summary.json"),
        },
        "assumptions": {
            "entry": "next one-minute bar open after selected signal",
            "selection": "walk-forward HistGradientBoosting score, top N per session after train-quantile score floor",
            "gates": "thresholds derived from pre-validation selected signals only",
            "position_sizing": "full current equity, further capped by remaining daily loss budget",
            "daily_loss_control": "per-trade share cap sized from the configured stop and remaining daily budget",
            "slippage_per_share_side": 0.0,
            "overnight": "no overnight; max exit is same-session close path",
        },
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def add_walk_forward_scores(
    labeled: pd.DataFrame,
    feature_columns: list[str],
    dates: list[str],
    score_floors: list[float],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[float]]:
    scored = labeled.copy()
    scored["wf_prob"] = np.nan
    for score_floor in score_floors:
        scored[score_floor_column(score_floor)] = np.nan
    x_all = scored[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = scored["label_win"].astype(int).to_numpy()
    date_values = scored["date_ord"].to_numpy(dtype=int)
    auc_values: list[float] = []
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
        scored.loc[test_mask, "wf_prob"] = test_prob
        for score_floor in score_floors:
            scored.loc[test_mask, score_floor_column(score_floor)] = float(np.quantile(train_prob, score_floor))
        try:
            auc_values.append(float(roc_auc_score(y[test_mask], test_prob)))
        except ValueError:
            auc_values.append(math.nan)
    return scored, auc_values


def select_daily_quota(scored: pd.DataFrame, *, quota: int, score_floor: float) -> pd.DataFrame:
    eligible = scored[scored["wf_prob"].notna()].copy()
    if eligible.empty:
        return eligible
    floor_column = score_floor_column(score_floor)
    eligible = eligible[eligible["wf_prob"] >= eligible[floor_column]].copy()
    eligible = eligible.sort_values(["session_date", "wf_prob", "entry_index"], ascending=[True, False, True])
    selected = eligible.groupby("session_date", sort=False).head(quota).copy()
    selected = selected.sort_values(["session_date", "entry_index"]).reset_index(drop=True)
    selected["motif"] = "quota_regime_ml"
    selected["variant"] = "hgb_top_per_day"
    return selected


def score_floor_column(score_floor: float) -> str:
    return f"wf_floor_{score_floor:.4f}"


def build_single_gates(selected: pd.DataFrame, split_date: str, quantiles: list[float]) -> list[Gate]:
    train = selected[selected["session_date"] < split_date]
    gates: list[Gate] = []
    for feature in GATE_FEATURES:
        if feature not in train.columns:
            continue
        values = train[feature].replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < 80 or values.nunique() < 8:
            continue
        for quantile in quantiles:
            threshold = float(values.quantile(quantile))
            gates.append(Gate(feature=feature, op="<=", threshold=threshold, source_quantile=quantile))
            gates.append(Gate(feature=feature, op=">=", threshold=threshold, source_quantile=quantile))
    return gates


def evaluate_gates(
    selected: pd.DataFrame,
    gates: tuple[Gate, ...],
    *,
    quota: int,
    score_floor: float,
    auc_mean: float,
    sessions: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, list[Trade]]:
    filtered = apply_gates(selected, gates)
    if len(filtered) < args.min_selected_signals:
        return None, []
    grouped = group_signals(filtered)
    gate_name = "none" if not gates else "&".join(gate.name for gate in gates)
    candidate = {
        "motif": "quota_regime_ml",
        "side": args.side,
        "variant": "hgb_top_per_day",
        "filter_spec": f"top{quota}_floor{score_floor:.2f}_auc{auc_mean:.3f}|gate={gate_name}",
        "signal_count": len(filtered),
        "target_per_share": args.target_per_share,
        "stop_per_share": args.stop_per_share,
        "max_hold_minutes": args.max_hold_minutes,
        "initial_capital": args.initial_capital,
        "commission_per_share_side": args.commission_per_share_side,
        "round_trip_commission_per_share": 2 * args.commission_per_share_side,
        "daily_loss_limit": args.daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
    }
    strategy_key = (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|"
        f"{candidate['filter_spec']}|t={args.target_per_share:.2f}|s={args.stop_per_share:.2f}|"
        f"h={args.max_hold_minutes}"
    )
    trades = backtest_tree_candidate(grouped, sessions, candidate, strategy_key=strategy_key)
    row = candidate_row(candidate, trades, split_date, recent_start, args)
    row["strategy_key"] = strategy_key
    row["quota_per_day"] = quota
    row["score_floor"] = score_floor
    row["walkforward_auc_mean"] = round(auc_mean, 6)
    row["gate_count"] = len(gates)
    row["gate_spec"] = gate_name
    row["gate_train_rows"] = int((filtered["session_date"] < split_date).sum())
    row["hard_pass"] = hard_pass(row, args)
    row["recent_positive"] = row["recent_trades"] >= 10 and row["recent_total_net_pnl"] > 0
    return row, trades


def apply_gates(frame: pd.DataFrame, gates: tuple[Gate, ...]) -> pd.DataFrame:
    if not gates:
        return frame.copy()
    mask = pd.Series(True, index=frame.index)
    for gate in gates:
        if gate.feature not in frame.columns:
            return frame.iloc[0:0].copy()
        values = frame[gate.feature]
        if gate.op == "<=":
            mask &= values <= gate.threshold
        else:
            mask &= values >= gate.threshold
    return frame[mask].copy()


def hard_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        row["all_trades"] > args.min_all_trades
        and row["all_win_rate"] > args.target_win_rate
        and row["all_payoff_ratio"] > args.target_payoff_ratio
        and row["all_worst_day"] >= -500.0 - 1e-6
    )


def robust_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    hard = bool(row.get("hard_pass"))
    recent_positive = bool(row.get("recent_positive"))
    formal = bool(row.get("formal_pass"))
    validation_shape = (
        row["validation_trades"] >= 60
        and row["validation_win_rate"] > 0.58
        and row["validation_payoff_ratio"] > 1.0
        and row["validation_total_net_pnl"] > 0
    )
    return (
        formal,
        hard and recent_positive,
        hard,
        validation_shape,
        row["recent_total_net_pnl"],
        row["recent_win_rate"],
        row["recent_payoff_ratio"],
        row["validation_win_rate"],
        row["validation_payoff_ratio"],
        row["all_win_rate"],
        row["all_payoff_ratio"],
        row["all_trades"],
        row["all_total_net_pnl"],
        candidate_sort_key(row),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    top = summary["top_candidates"][:15]
    lines = [
        "# TQQQ Quota Regime ML Probe",
        "",
        "## Summary",
        "",
        f"- data: `{summary['data']}`",
        f"- feature cache: `{summary['feature_cache']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}; recent start: {summary['recent_start']}",
        f"- model AUC mean: {summary['walkforward_auc_mean']:.3f} across {summary['walkforward_blocks']} blocks",
        f"- tested candidates: {summary['tested_candidates']}",
        f"- hard passes: {summary['hard_passes']}; recent-positive hard passes: {summary['robust_recent_positive_passes']}; formal passes: {summary['formal_passes']}",
        "",
        "## Top Candidates",
        "",
    ]
    if top:
        lines.append("| rank | hard | formal | recent+ | gate | trades | win | payoff | net | worst day | valid win | valid payoff | valid net | recent trades | recent win | recent payoff | recent net |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                "| "
                f"{index} | {row['hard_pass']} | {row['formal_pass']} | {row['recent_positive']} | "
                f"`{row['gate_spec']}` | {row['all_trades']} | {row['all_win_rate']:.2%} | "
                f"{row['all_payoff_ratio']:.3f} | ${row['all_total_net_pnl']:.0f} | "
                f"${row['all_worst_day']:.0f} | {row['validation_win_rate']:.2%} | "
                f"{row['validation_payoff_ratio']:.3f} | ${row['validation_total_net_pnl']:.0f} | "
                f"{row['recent_trades']} | {row['recent_win_rate']:.2%} | "
                f"{row['recent_payoff_ratio']:.3f} | ${row['recent_total_net_pnl']:.0f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
