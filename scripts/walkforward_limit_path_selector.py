from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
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

from mine_tqqq_limit_regime_filters import FilterSpec, apply_filter, resolve_filter  # noqa: E402
from mine_tqqq_limit_scalps import apply_base_spec, group_orders  # noqa: E402
from mine_tqqq_scalps import Trade, round_cent, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/sqqq_1m_730d_polygon.csv"
DEFAULT_CANDIDATES = ROOT_DIR / "data/research/sqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_candidates.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/sqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_orders.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/sqqq_walkforward_limit_path_selector"

ORDER_COLS = (
    "session_date",
    "signal_index",
    "signal_time",
    "minute",
    "motif",
    "side",
    "variant",
    "base_key",
    "limit_price",
    "entry_timeout_bars",
    "vwap_distance_pct",
    "ema_diff_pct",
    "volume_ratio",
    "session_move_pct",
    "prev_5_move_pct",
    "qqq_session_move_pct",
    "x_risk_on_session",
    "uvxy_session_move_pct",
    "qqq_asof_lag_seconds",
    "spy_asof_lag_seconds",
    "uvxy_asof_lag_seconds",
)

CANDIDATE_COLS = (
    "base_key",
    "motif",
    "side",
    "variant",
    "window_name",
    "entry_start_minute",
    "entry_cutoff_minute",
    "base_train_signal_count",
    "filter_key",
    "filter_feature",
    "filter_op",
    "filter_quantile",
    "threshold_train_count",
    "signal_count",
)

ACTIVATION_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "name": "always_on_train_best",
        "min_train_trades": 0,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 0.0,
        "min_train_total_net_pnl": -999999.0,
    },
    {
        "name": "train_positive_min15",
        "min_train_trades": 15,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_positive_min25",
        "min_train_trades": 25,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_win55_pf105_min20",
        "min_train_trades": 20,
        "min_train_win_rate": 0.55,
        "min_train_profit_factor": 1.05,
        "min_train_total_net_pnl": 0.0,
    },
    {
        "name": "train_win58_pf110_min20",
        "min_train_trades": 20,
        "min_train_win_rate": 0.58,
        "min_train_profit_factor": 1.10,
        "min_train_total_net_pnl": 0.0,
    },
)


@dataclass(frozen=True)
class ExitSpec:
    target_per_share: float
    stop_per_share: float
    max_hold_minutes: int
    failure_exit_minutes: int
    failure_min_favorable: float
    lock_trigger: float
    lock_profit: float
    trail_start: float
    trail_distance: float

    @property
    def key(self) -> str:
        return (
            f"t{self.target_per_share:.2f}_s{self.stop_per_share:.2f}_h{self.max_hold_minutes}_"
            f"fail{self.failure_exit_minutes}:{self.failure_min_favorable:.2f}_"
            f"lock{self.lock_trigger:.2f}:{self.lock_profit:.2f}_"
            f"trail{self.trail_start:.2f}:{self.trail_distance:.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward selector for causal limit entries plus post-fill path-managed exits."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed-top-n", type=int, default=24)
    parser.add_argument(
        "--seed-rank-mode",
        choices=("signal_count", "diverse", "stratified", "base_stratified"),
        default="signal_count",
    )
    parser.add_argument("--include-sides", default="")
    parser.add_argument("--include-motifs", default="snapback_limit")
    parser.add_argument("--include-windows", default="morning,midday")
    parser.add_argument("--include-filter-keys", default="")
    parser.add_argument("--include-variant-contains", default="")
    parser.add_argument("--exit-set", choices=("tight", "targeted", "wide"), default="targeted")
    parser.add_argument("--limit-exits", type=int, default=160)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument(
        "--fill-through-cents",
        type=float,
        default=0.0,
        help="Require the bar to trade this many cents through the limit before assuming a limit fill.",
    )
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-train-trades-for-score", type=int, default=15)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--selection-entry-adverse-per-share", type=float, default=0.0)
    parser.add_argument("--selection-exit-adverse-per-share", type=float, default=0.0)
    parser.add_argument("--selection-commission-per-share-side", type=float)
    parser.add_argument("--candidate-min-selection-trades", type=int, default=0)
    parser.add_argument("--candidate-min-selection-win-rate", type=float, default=0.0)
    parser.add_argument("--candidate-min-selection-profit-factor", type=float, default=0.0)
    parser.add_argument("--candidate-min-selection-total-net-pnl", type=float, default=-999999.0)
    parser.add_argument("--candidate-min-selection-worst-day", type=float, default=-999999.0)
    parser.add_argument(
        "--activation-uses-selection-stress",
        action="store_true",
        help="Use stressed train metrics, not raw train metrics, for rolling on/off activation.",
    )
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seeds = load_seed_specs(args)
    if not seeds:
        raise RuntimeError("No structural seed specs selected.")
    exit_specs = build_exit_specs(args.exit_set)
    if args.limit_exits > 0:
        exit_specs = evenly_sample(exit_specs, args.limit_exits)

    candidate_filter_columns = sorted(
        {
            str(seed.get("filter_feature", ""))
            for seed in seeds
            if str(seed.get("filter_feature", "")) not in {"", "all"}
        }
    )
    usecols = [column for column in ORDER_COLS if column_in_csv(args.orders, column)]
    for column in candidate_filter_columns:
        if column not in usecols and column_in_csv(args.orders, column):
            usecols.append(column)
    missing_filter_columns = [column for column in candidate_filter_columns if column not in usecols]
    if missing_filter_columns:
        raise RuntimeError(
            "Candidate filters require columns missing from orders CSV: "
            + ", ".join(missing_filter_columns[:20])
        )
    orders = pd.read_csv(args.orders, usecols=usecols)
    orders["session_date"] = orders["session_date"].astype(str)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)

    audit = build_audit(args, orders, dates)
    if not audit["overall_pass"]:
        raise RuntimeError(f"No-leak audit failed before validation: {audit}")

    base_cache: dict[tuple[str, int, int], pd.DataFrame] = {}
    fold_best: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for fold_index, test_start in enumerate(range(args.warmup_sessions, len(dates), args.test_sessions), start=1):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_dates = dates[train_start:test_start]
        test_dates = dates[test_start:test_end]
        if not train_dates or not test_dates:
            continue
        if args.progress:
            print(f"fold {fold_index}: train {train_dates[0]}->{train_dates[-1]} test {test_dates[0]}->{test_dates[-1]}", flush=True)
        best: dict[str, Any] | None = None

        for seed_index, seed in enumerate(seeds, start=1):
            base_key = (
                str(seed["base_key"]),
                int(seed["entry_start_minute"]),
                int(seed["entry_cutoff_minute"]),
            )
            if base_key not in base_cache:
                base_cache[base_key] = apply_base_spec(orders, seed)
            base_orders = base_cache[base_key]
            train_orders = base_orders[
                (base_orders["date_ord"] >= train_start) & (base_orders["date_ord"] < test_start)
            ].copy()
            test_orders = base_orders[
                (base_orders["date_ord"] >= test_start) & (base_orders["date_ord"] < test_end)
            ].copy()
            if train_orders.empty or test_orders.empty:
                continue
            filter_spec = filter_spec_from_seed(seed)
            resolved = resolve_filter(train_orders, filter_spec)
            if resolved is None:
                continue
            threshold, threshold_train_count = resolved
            train_filtered = apply_filter(train_orders, filter_spec, threshold)
            test_filtered = apply_filter(test_orders, filter_spec, threshold)
            if train_filtered.empty or test_filtered.empty:
                continue
            grouped_train = group_orders(train_filtered)
            for exit_index, exit_spec in enumerate(exit_specs, start=1):
                candidate = candidate_from_seed_exit(seed, exit_spec, args)
                strategy_key = strategy_key_for(seed, filter_spec, exit_spec)
                train_trades = backtest_limit_path_candidate(grouped_train, sessions, candidate, strategy_key=strategy_key)
                train_metrics = summarize(train_trades)
                selection_metrics = stress_metrics_for_selection(train_trades, args)
                if not candidate_selection_pass(selection_metrics, args):
                    continue
                current = {
                    "fold": fold_index,
                    "seed_index": seed_index,
                    "exit_index": exit_index,
                    "seed": seed,
                    "filter_spec": filter_spec,
                    "filter_threshold": threshold,
                    "threshold_train_count": threshold_train_count,
                    "exit_spec": exit_spec,
                    "train_metrics": train_metrics,
                    "selection_metrics": selection_metrics,
                    "train_orders": len(train_orders),
                    "train_filtered_orders": len(train_filtered),
                    "test_orders": len(test_orders),
                    "test_filtered_orders": len(test_filtered),
                    "test_frame": test_filtered,
                    "train_start": train_dates[0],
                    "train_end": train_dates[-1],
                    "test_start": test_dates[0],
                    "test_end": test_dates[-1],
                    "chronological_train_before_test": max(train_dates) < min(test_dates),
                }
                if best is None or train_selection_key(current, args) > train_selection_key(best, args):
                    best = current

        if best is None:
            fold_rows.append(
                {
                    "fold": fold_index,
                    "train_start": train_dates[0],
                    "train_end": train_dates[-1],
                    "test_start": test_dates[0],
                    "test_end": test_dates[-1],
                    "selected": False,
                    "no_leak_pass": max(train_dates) < min(test_dates),
                }
            )
            continue

        fold_best.append(best)
        row = fold_audit_row(best)
        fold_rows.append(row)

    summary_rows: list[dict[str, Any]] = []
    top_profile_trades: list[Trade] = []
    top_profile_orders: pd.DataFrame | None = None
    top_profile_key: tuple[Any, ...] | None = None
    for profile in ACTIVATION_PROFILES:
        selected_frames: list[pd.DataFrame] = []
        active_folds = 0
        for best in fold_best:
            if activation_pass(activation_metrics_for(best, args), profile):
                active_folds += 1
                frame = best["test_frame"].copy()
                add_fold_spec_columns(frame, best, profile)
                selected_frames.append(frame)
        selected_orders = pd.concat(selected_frames, ignore_index=True) if selected_frames else orders.head(0).copy()
        strategy_key = f"wf_limit_path_selector|{profile['name']}"
        trades = backtest_variable_limit_path_orders(group_orders(selected_orders), sessions, args, strategy_key=strategy_key)
        all_metrics = summarize(trades)
        validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
        recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
        row = {
            "strategy_key": strategy_key,
            "activation_profile": profile["name"],
            "active_folds": active_folds,
            "folds": len(fold_rows),
            "selected_folds": len(fold_best),
            "selected_orders": len(selected_orders),
            "seed_top_n": args.seed_top_n,
            "exit_specs": len(exit_specs),
            "train_sessions": args.train_sessions,
            "test_sessions": args.test_sessions,
            "warmup_sessions": args.warmup_sessions,
            **prefix_metrics("all", all_metrics),
            **prefix_metrics("validation", validation_metrics),
            **prefix_metrics("recent", recent_metrics),
            "fold_no_leak_all_pass": all(bool(row.get("no_leak_pass", False)) for row in fold_rows),
        }
        row["hard_pass"] = hard_pass(row, args)
        row["research_pass"] = research_pass(row, args)
        summary_rows.append(row)
        key = summary_sort_key(row)
        if top_profile_key is None or key > top_profile_key:
            top_profile_key = key
            top_profile_trades = trades
            top_profile_orders = selected_orders.copy()

    summary_rows.sort(key=summary_sort_key, reverse=True)
    summary_csv = args.out_dir / "walkforward_selector_summary.csv"
    fold_csv = args.out_dir / "walkforward_selector_fold_audit.csv"
    trades_csv = args.out_dir / "walkforward_selector_top_trades.csv"
    orders_csv = args.out_dir / "walkforward_selector_top_orders.csv"
    seed_csv = args.out_dir / "walkforward_selector_seed_universe.csv"
    write_rows(summary_csv, summary_rows)
    write_rows(fold_csv, fold_rows)
    write_rows(seed_csv, [seed_for_write(seed) for seed in seeds])
    if top_profile_trades:
        write_rows(trades_csv, [asdict(trade) for trade in top_profile_trades])
    if top_profile_orders is not None and not top_profile_orders.empty:
        top_profile_orders.to_csv(orders_csv, index=False)

    summary = {
        "data": str(args.data),
        "candidates": str(args.candidates),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "seed_top_n": args.seed_top_n,
        "seed_rank_mode": args.seed_rank_mode,
        "seed_specs": len(seeds),
        "exit_specs": len(exit_specs),
        "folds": len(fold_rows),
        "selected_folds": len(fold_best),
        "train_sessions": args.train_sessions,
        "test_sessions": args.test_sessions,
        "activation_profiles": [profile["name"] for profile in ACTIVATION_PROFILES],
        "selection_stress": {
            "entry_adverse_per_share": args.selection_entry_adverse_per_share,
            "exit_adverse_per_share": args.selection_exit_adverse_per_share,
            "commission_per_share_side": selection_commission_side(args),
            "activation_uses_selection_stress": args.activation_uses_selection_stress,
        },
        "candidate_filter_columns_loaded": candidate_filter_columns,
        "candidate_selection_gate": {
            "min_trades": args.candidate_min_selection_trades,
            "min_win_rate": args.candidate_min_selection_win_rate,
            "min_profit_factor": args.candidate_min_selection_profit_factor,
            "min_total_net_pnl": args.candidate_min_selection_total_net_pnl,
            "min_worst_day": args.candidate_min_selection_worst_day,
            "source": "rolling_train_selection_metrics_only",
        },
        "execution_assumption": {
            "fill_through_cents": args.fill_through_cents,
            "fill_price": "limit_price",
        },
        "audit": audit,
        "fold_no_leak_all_pass": all(bool(row.get("no_leak_pass", False)) for row in fold_rows),
        "hard_passes": sum(1 for row in summary_rows if row["hard_pass"]),
        "research_passes": sum(1 for row in summary_rows if row["research_pass"]),
        "top_rows": summary_rows[:20],
        "outputs": {
            "summary_csv": str(summary_csv),
            "fold_audit_csv": str(fold_csv),
            "top_trades_csv": str(trades_csv),
            "top_orders_csv": str(orders_csv),
            "seed_universe_csv": str(seed_csv),
            "report": str(args.out_dir / "walkforward_selector_report.md"),
        },
    }
    (args.out_dir / "walkforward_selector_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "walkforward_selector_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def column_in_csv(path: Path, column: str) -> bool:
    header = pd.read_csv(path, nrows=0)
    return column in header.columns


def load_seed_specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    usecols = [column for column in CANDIDATE_COLS if column_in_csv(args.candidates, column)]
    frame = pd.read_csv(args.candidates, usecols=usecols)
    if "base_train_signal_count" not in frame and "signal_count" in frame:
        frame["base_train_signal_count"] = frame["signal_count"]
    if "threshold_train_count" not in frame:
        frame["threshold_train_count"] = frame.get("base_train_signal_count", 0)
    frame = frame.drop_duplicates(["base_key", "window_name", "filter_key"]).copy()
    sides = parse_csv_arg(args.include_sides)
    motifs = parse_csv_arg(args.include_motifs)
    windows = parse_csv_arg(args.include_windows)
    filter_keys = parse_csv_arg(args.include_filter_keys)
    variant_needles = parse_csv_arg(args.include_variant_contains)
    if sides:
        frame = frame[frame["side"].isin(sides)]
    if motifs:
        frame = frame[frame["motif"].isin(motifs)]
    if windows:
        frame = frame[frame["window_name"].isin(windows)]
    if filter_keys:
        frame = frame[frame["filter_key"].isin(filter_keys)]
    if variant_needles:
        mask = frame["variant"].astype(str).apply(lambda value: any(needle in value for needle in variant_needles))
        frame = frame[mask]
    sort_cols = ["base_train_signal_count", "threshold_train_count", "base_key", "window_name", "filter_key"]
    frame = frame.sort_values(sort_cols, ascending=[False, False, True, True, True])
    if args.seed_rank_mode == "diverse":
        frame = diverse_seed_order(frame)
    elif args.seed_rank_mode == "stratified":
        frame = stratified_seed_order(frame)
    elif args.seed_rank_mode == "base_stratified":
        frame = base_stratified_seed_order(frame)
    if args.seed_top_n > 0:
        frame = frame.head(args.seed_top_n)
    return [seed_from_row(row) for row in frame.to_dict("records")]


def diverse_seed_order(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    group_cols = ["motif", "side", "window_name"]
    groups = [
        group.reset_index(drop=True)
        for _, group in frame.groupby(group_cols, sort=True, dropna=False)
    ]
    ordered_rows: list[pd.Series] = []
    depth = 0
    while True:
        appended = False
        for group in groups:
            if depth < len(group):
                ordered_rows.append(group.iloc[depth])
                appended = True
        if not appended:
            break
        depth += 1
    return pd.DataFrame(ordered_rows).reset_index(drop=True)


def stratified_seed_order(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    group_cols = ["motif", "side", "window_name", "filter_key"]
    groups = [
        group.reset_index(drop=True)
        for _, group in frame.groupby(group_cols, sort=True, dropna=False)
    ]
    ordered_rows: list[pd.Series] = []
    depth = 0
    while True:
        appended = False
        for group in groups:
            if depth < len(group):
                ordered_rows.append(group.iloc[depth])
                appended = True
        if not appended:
            break
        depth += 1
    return pd.DataFrame(ordered_rows).reset_index(drop=True)


def base_stratified_seed_order(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    group_cols = ["motif", "side", "window_name", "base_key"]
    groups = [
        group.reset_index(drop=True)
        for _, group in frame.groupby(group_cols, sort=False, dropna=False)
    ]
    ordered_rows: list[pd.Series] = []
    depth = 0
    while True:
        appended = False
        for group in groups:
            if depth < len(group):
                ordered_rows.append(group.iloc[depth])
                appended = True
        if not appended:
            break
        depth += 1
    return pd.DataFrame(ordered_rows).reset_index(drop=True)


def seed_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_key": str(row["base_key"]),
        "motif": str(row["motif"]),
        "side": str(row["side"]),
        "variant": str(row["variant"]),
        "window_name": str(row["window_name"]),
        "entry_start_minute": int(row["entry_start_minute"]),
        "entry_cutoff_minute": int(row["entry_cutoff_minute"]),
        "signal_count": int(row.get("base_train_signal_count", 0)),
        "filter_key": str(row["filter_key"]),
        "filter_feature": str(row["filter_feature"]),
        "filter_op": str(row["filter_op"]),
        "filter_quantile": float(row["filter_quantile"]),
        "threshold_train_count": int(row.get("threshold_train_count", 0)),
    }


def seed_for_write(seed: dict[str, Any]) -> dict[str, Any]:
    return {
        "base_key": seed["base_key"],
        "motif": seed["motif"],
        "side": seed["side"],
        "variant": seed["variant"],
        "window_name": seed["window_name"],
        "entry_start_minute": seed["entry_start_minute"],
        "entry_cutoff_minute": seed["entry_cutoff_minute"],
        "filter_key": seed["filter_key"],
        "filter_feature": seed["filter_feature"],
        "filter_op": seed["filter_op"],
        "filter_quantile": seed["filter_quantile"],
        "signal_count_rank_source": "base_train_signal_count_only_not_pnl",
        "signal_count": seed["signal_count"],
    }


def filter_spec_from_seed(seed: dict[str, Any]) -> FilterSpec:
    return FilterSpec(
        feature=str(seed["filter_feature"]),
        op=str(seed["filter_op"]),
        quantile=float(seed["filter_quantile"]),
    )


def build_exit_specs(exit_set: str) -> list[ExitSpec]:
    if exit_set == "tight":
        targets = (0.25, 0.35, 0.50, 0.65)
        stops = (0.12, 0.18, 0.25, 0.30)
        holds = (3, 5, 8)
        fail_specs = ((0, 0.0), (2, 0.06), (3, 0.08))
        lock_specs = ((0.0, 0.0), (0.25, 0.04))
        trail_specs = ((0.0, 0.0), (0.35, 0.18))
    elif exit_set == "wide":
        targets = (0.25, 0.35, 0.50, 0.65, 0.80, 1.00)
        stops = (0.12, 0.18, 0.25, 0.30, 0.40, 0.50)
        holds = (3, 5, 8, 13, 21)
        fail_specs = ((0, 0.0), (2, 0.06), (3, 0.08), (5, 0.12), (8, 0.18))
        lock_specs = ((0.0, 0.0), (0.20, 0.03), (0.30, 0.06), (0.45, 0.10))
        trail_specs = ((0.0, 0.0), (0.35, 0.18), (0.50, 0.25), (0.70, 0.35))
    else:
        targets = (0.35, 0.50, 0.65, 0.80)
        stops = (0.15, 0.20, 0.25, 0.30, 0.40)
        holds = (3, 5, 8, 13)
        fail_specs = ((0, 0.0), (2, 0.06), (3, 0.08), (5, 0.12))
        lock_specs = ((0.0, 0.0), (0.25, 0.04), (0.35, 0.08))
        trail_specs = ((0.0, 0.0), (0.45, 0.22), (0.60, 0.30))

    rows: list[ExitSpec] = []
    for target in targets:
        for stop in stops:
            for hold in holds:
                for fail_minutes, fail_favorable in fail_specs:
                    for lock_trigger, lock_profit in lock_specs:
                        if lock_trigger and lock_profit + 0.02 >= lock_trigger:
                            continue
                        for trail_start, trail_distance in trail_specs:
                            if trail_start and trail_distance >= trail_start:
                                continue
                            rows.append(
                                ExitSpec(
                                    target_per_share=target,
                                    stop_per_share=stop,
                                    max_hold_minutes=hold,
                                    failure_exit_minutes=fail_minutes,
                                    failure_min_favorable=fail_favorable,
                                    lock_trigger=lock_trigger,
                                    lock_profit=lock_profit,
                                    trail_start=trail_start,
                                    trail_distance=trail_distance,
                                )
                            )
    rows.sort(
        key=lambda spec: (
            (spec.target_per_share - 0.06) / max(spec.stop_per_share + 0.06, 1e-9),
            -spec.stop_per_share,
            spec.max_hold_minutes,
            spec.failure_exit_minutes,
            spec.lock_trigger,
            spec.trail_start,
        ),
        reverse=True,
    )
    return rows


def evenly_sample(rows: list[ExitSpec], limit: int) -> list[ExitSpec]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    if limit == 1:
        return [rows[0]]
    last = len(rows) - 1
    sampled: list[ExitSpec] = []
    used: set[int] = set()
    for item in range(limit):
        index = round(item * last / (limit - 1))
        if index in used:
            continue
        used.add(index)
        sampled.append(rows[index])
    return sampled


def candidate_from_seed_exit(seed: dict[str, Any], exit_spec: ExitSpec, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "base_key": seed["base_key"],
        "motif": seed["motif"],
        "side": seed["side"],
        "variant": seed["variant"],
        "window_name": seed["window_name"],
        "entry_start_minute": seed["entry_start_minute"],
        "entry_cutoff_minute": seed["entry_cutoff_minute"],
        "target_per_share": exit_spec.target_per_share,
        "stop_per_share": exit_spec.stop_per_share,
        "max_hold_minutes": exit_spec.max_hold_minutes,
        "failure_exit_minutes": exit_spec.failure_exit_minutes,
        "failure_min_favorable": exit_spec.failure_min_favorable,
        "lock_trigger": exit_spec.lock_trigger,
        "lock_profit": exit_spec.lock_profit,
        "trail_start": exit_spec.trail_start,
        "trail_distance": exit_spec.trail_distance,
        "initial_capital": args.initial_capital,
        "daily_loss_limit": args.daily_loss_limit,
        "commission_per_share_side": args.commission_per_share_side,
        "max_trades_per_day": args.max_trades_per_day,
        "fill_through_per_share": fill_through_per_share(args),
    }


def backtest_limit_path_candidate(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    candidate: dict[str, Any],
    *,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(candidate["initial_capital"])
    max_trades_per_day = int(candidate["max_trades_per_day"])
    daily_loss_limit = float(candidate["daily_loss_limit"])
    for session_date in sorted(grouped):
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in grouped[session_date]:
            if daily_count >= max_trades_per_day or daily_net <= -daily_loss_limit:
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                continue
            trade = simulate_limit_path_trade(
                session,
                order,
                candidate,
                equity_before=equity,
                daily_net=daily_net,
                strategy_key=strategy_key,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            daily_count += 1
            last_exit = trade.exit_index
    return trades


def backtest_variable_limit_path_orders(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    args: argparse.Namespace,
    *,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    equity = float(args.initial_capital)
    for session_date in sorted(grouped):
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in grouped[session_date]:
            if daily_count >= args.max_trades_per_day or daily_net <= -args.daily_loss_limit:
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                continue
            candidate = candidate_from_order(order, args)
            trade = simulate_limit_path_trade(
                session,
                order,
                candidate,
                equity_before=equity,
                daily_net=daily_net,
                strategy_key=strategy_key,
            )
            if trade is None:
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            daily_count += 1
            last_exit = trade.exit_index
    return trades


def simulate_limit_path_trade(
    session: Any,
    order: dict[str, Any],
    candidate: dict[str, Any],
    *,
    equity_before: float,
    daily_net: float,
    strategy_key: str,
) -> Trade | None:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    fill_through = float(candidate.get("fill_through_per_share", 0.0))
    fill_index: int | None = None
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        if side == "long" and float(session.low[index]) <= limit_price - fill_through:
            fill_index = index
            break
        if side == "short" and float(session.high[index]) >= limit_price + fill_through:
            fill_index = index
            break
    if fill_index is None:
        return None

    commission_side = float(candidate["commission_per_share_side"])
    commission_per_share = 2 * commission_side
    stop_distance = float(candidate["stop_per_share"])
    remaining_daily_loss = max(0.0, float(candidate["daily_loss_limit"]) + daily_net)
    max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
    max_capital_shares = math.floor(equity_before / max(limit_price + commission_side, 1e-9))
    position_scale = float(order.get("wf_position_scale", order.get("position_scale", 1.0)))
    if not math.isfinite(position_scale):
        position_scale = 1.0
    position_scale = max(0.0, position_scale)
    shares = math.floor(max(0, min(max_risk_shares, max_capital_shares)) * position_scale)
    if shares <= 0:
        return None

    target_distance = float(candidate["target_per_share"])
    max_exit_index = min(len(session) - 1, fill_index + int(candidate["max_hold_minutes"]))
    failure_minutes = int(candidate["failure_exit_minutes"])
    failure_min_favorable = float(candidate["failure_min_favorable"])
    lock_trigger = float(candidate["lock_trigger"])
    lock_profit = float(candidate["lock_profit"])
    trail_start = float(candidate["trail_start"])
    trail_distance = float(candidate["trail_distance"])

    if side == "long":
        initial_stop = round_cent(limit_price - stop_distance)
        target = round_cent(limit_price + target_distance)
    else:
        initial_stop = round_cent(limit_price + stop_distance)
        target = round_cent(limit_price - target_distance)

    active_stop = initial_stop
    best_favorable = 0.0
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"

    for index in range(fill_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if index > fill_index:
            if side == "long" and open_price <= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= active_stop:
                exit_index = index
                exit_price = open_price
                outcome = "stop_gap_open"
                break

        if side == "long":
            stop_hit = float(session.low[index]) <= active_stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= active_stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = active_stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = active_stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break

        if side == "long":
            favorable = max(0.0, float(session.high[index]) - limit_price)
        else:
            favorable = max(0.0, limit_price - float(session.low[index]))
        best_favorable = max(best_favorable, favorable)

        if failure_minutes and index >= fill_index + failure_minutes and best_favorable < failure_min_favorable:
            exit_index = index
            exit_price = float(session.close[index])
            outcome = "failure_time_exit"
            break

        next_stop = active_stop
        if lock_trigger and best_favorable >= lock_trigger:
            if side == "long":
                next_stop = max(next_stop, round_cent(limit_price + lock_profit))
            else:
                next_stop = min(next_stop, round_cent(limit_price - lock_profit))
        if trail_start and best_favorable >= trail_start:
            if side == "long":
                next_stop = max(next_stop, round_cent(limit_price + best_favorable - trail_distance))
            else:
                next_stop = min(next_stop, round_cent(limit_price - best_favorable + trail_distance))
        active_stop = next_stop

    gross_per_share = exit_price - limit_price if side == "long" else limit_price - exit_price
    net_per_share = gross_per_share - commission_per_share
    net_pnl = net_per_share * shares
    equity_after = equity_before + net_pnl
    return Trade(
        strategy_key=strategy_key,
        session_date=str(order["session_date"]),
        motif=str(order["motif"]),
        side=side,
        entry_index=fill_index,
        exit_index=exit_index,
        entry_time=session.timestamp[fill_index],
        exit_time=session.timestamp[exit_index],
        entry=round(limit_price, 6),
        exit=round(exit_price, 6),
        stop=round(active_stop, 6),
        target=round(target, 6),
        gross_per_share=round(gross_per_share, 6),
        commission_per_share=round(commission_per_share, 6),
        net_per_share=round(net_per_share, 6),
        shares=shares,
        notional=round(limit_price * shares, 2),
        equity_before=round(equity_before, 6),
        equity_after=round(equity_after, 6),
        net_pnl=round(net_pnl, 6),
        outcome=outcome,
        hold_minutes=max(0, exit_index - fill_index),
    )


def candidate_from_order(order: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(order["wf_target_per_share"]),
        "stop_per_share": float(order["wf_stop_per_share"]),
        "max_hold_minutes": int(order["wf_max_hold_minutes"]),
        "failure_exit_minutes": int(order["wf_failure_exit_minutes"]),
        "failure_min_favorable": float(order["wf_failure_min_favorable"]),
        "lock_trigger": float(order["wf_lock_trigger"]),
        "lock_profit": float(order["wf_lock_profit"]),
        "trail_start": float(order["wf_trail_start"]),
        "trail_distance": float(order["wf_trail_distance"]),
        "initial_capital": args.initial_capital,
        "daily_loss_limit": args.daily_loss_limit,
        "commission_per_share_side": args.commission_per_share_side,
        "max_trades_per_day": args.max_trades_per_day,
        "fill_through_per_share": fill_through_per_share(args),
    }


def fill_through_per_share(args: argparse.Namespace) -> float:
    return float(args.fill_through_cents) / 100.0


def train_selection_key(item: dict[str, Any], args: argparse.Namespace) -> tuple[Any, ...]:
    metrics = item.get("selection_metrics", item["train_metrics"])
    trades = int(metrics["trades"])
    enough = trades >= args.min_train_trades_for_score
    positive = float(metrics["total_net_pnl"]) > 0.0
    viable = enough and positive and float(metrics["profit_factor"]) >= 1.0
    return (
        viable,
        enough,
        float(metrics["win_rate"]),
        float(metrics["profit_factor"]),
        float(metrics["avg_net_per_share"]),
        float(metrics["total_net_pnl"]),
        -float(metrics["max_drawdown"]),
        trades,
        -int(item["seed_index"]),
        -int(item["exit_index"]),
    )


def candidate_selection_pass(metrics: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(metrics["trades"]) >= int(args.candidate_min_selection_trades)
        and float(metrics["win_rate"]) >= float(args.candidate_min_selection_win_rate)
        and float(metrics["profit_factor"]) >= float(args.candidate_min_selection_profit_factor)
        and float(metrics["total_net_pnl"]) >= float(args.candidate_min_selection_total_net_pnl)
        and float(metrics["worst_day"]) >= float(args.candidate_min_selection_worst_day)
    )


def selection_commission_side(args: argparse.Namespace) -> float:
    if args.selection_commission_per_share_side is not None:
        return float(args.selection_commission_per_share_side)
    return float(args.commission_per_share_side)


def stress_metrics_for_selection(trades: list[Trade], args: argparse.Namespace) -> dict[str, Any]:
    entry_adverse = float(args.selection_entry_adverse_per_share)
    exit_adverse = float(args.selection_exit_adverse_per_share)
    commission_side = selection_commission_side(args)
    if entry_adverse == 0.0 and exit_adverse == 0.0 and commission_side == float(args.commission_per_share_side):
        return summarize(trades)
    stressed: list[Trade] = []
    for trade in trades:
        entry = float(trade.entry)
        exit_price = float(trade.exit)
        if trade.side == "long":
            stressed_entry = entry + entry_adverse
            stressed_exit = exit_price - exit_adverse
            gross = stressed_exit - stressed_entry
        elif trade.side == "short":
            stressed_entry = entry - entry_adverse
            stressed_exit = exit_price + exit_adverse
            gross = stressed_entry - stressed_exit
        else:
            raise ValueError(f"Unknown side {trade.side}")
        commission = 2.0 * commission_side
        net_per_share = gross - commission
        net_pnl = net_per_share * int(trade.shares)
        stressed.append(
            Trade(
                strategy_key=trade.strategy_key,
                session_date=trade.session_date,
                motif=trade.motif,
                side=trade.side,
                entry_index=trade.entry_index,
                exit_index=trade.exit_index,
                entry_time=trade.entry_time,
                exit_time=trade.exit_time,
                entry=round(stressed_entry, 6),
                exit=round(stressed_exit, 6),
                stop=trade.stop,
                target=trade.target,
                gross_per_share=round(gross, 6),
                commission_per_share=round(commission, 6),
                net_per_share=round(net_per_share, 6),
                shares=trade.shares,
                notional=trade.notional,
                equity_before=trade.equity_before,
                equity_after=round(trade.equity_before + net_pnl, 6),
                net_pnl=round(net_pnl, 6),
                outcome=trade.outcome,
                hold_minutes=trade.hold_minutes,
            )
        )
    return summarize(stressed)


def activation_metrics_for(best: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.activation_uses_selection_stress:
        return best.get("selection_metrics", best["train_metrics"])
    return best["train_metrics"]


def activation_pass(metrics: dict[str, Any], profile: dict[str, Any]) -> bool:
    return (
        int(metrics["trades"]) >= int(profile["min_train_trades"])
        and float(metrics["win_rate"]) >= float(profile["min_train_win_rate"])
        and float(metrics["profit_factor"]) >= float(profile["min_train_profit_factor"])
        and float(metrics["total_net_pnl"]) >= float(profile["min_train_total_net_pnl"])
    )


def fold_audit_row(best: dict[str, Any]) -> dict[str, Any]:
    seed = best["seed"]
    exit_spec = best["exit_spec"]
    metrics = best["train_metrics"]
    row = {
        "fold": best["fold"],
        "train_start": best["train_start"],
        "train_end": best["train_end"],
        "test_start": best["test_start"],
        "test_end": best["test_end"],
        "selected": True,
        "selection_source": "rolling_train_window_only",
        "threshold_source": "rolling_train_orders_only",
        "activation_source": "rolling_train_trades_only",
        "base_key": seed["base_key"],
        "side": seed["side"],
        "motif": seed["motif"],
        "variant": seed["variant"],
        "window_name": seed["window_name"],
        "filter_key": seed["filter_key"],
        "filter_threshold": best["filter_threshold"],
        "threshold_train_count": best["threshold_train_count"],
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "train_orders": best["train_orders"],
        "train_filtered_orders": best["train_filtered_orders"],
        "test_orders": best["test_orders"],
        "test_filtered_orders": best["test_filtered_orders"],
        **prefix_metrics("train", metrics),
        **prefix_metrics("selection", best.get("selection_metrics", metrics)),
        "chronological_train_before_test": best["chronological_train_before_test"],
        "no_leak_pass": bool(best["chronological_train_before_test"]),
    }
    return row


def add_fold_spec_columns(frame: pd.DataFrame, best: dict[str, Any], profile: dict[str, Any]) -> None:
    seed = best["seed"]
    exit_spec = best["exit_spec"]
    frame["wf_fold"] = int(best["fold"])
    frame["wf_train_start"] = best["train_start"]
    frame["wf_train_end"] = best["train_end"]
    frame["wf_test_start"] = best["test_start"]
    frame["wf_test_end"] = best["test_end"]
    frame["wf_activation_profile"] = profile["name"]
    frame["wf_selection_source"] = "rolling_train_window_only"
    frame["wf_filter_threshold"] = float(best["filter_threshold"])
    frame["wf_exit_key"] = exit_spec.key
    frame["wf_seed_key"] = f"{seed['base_key']}|{seed['window_name']}|{seed['filter_key']}"
    frame["wf_target_per_share"] = exit_spec.target_per_share
    frame["wf_stop_per_share"] = exit_spec.stop_per_share
    frame["wf_max_hold_minutes"] = exit_spec.max_hold_minutes
    frame["wf_failure_exit_minutes"] = exit_spec.failure_exit_minutes
    frame["wf_failure_min_favorable"] = exit_spec.failure_min_favorable
    frame["wf_lock_trigger"] = exit_spec.lock_trigger
    frame["wf_lock_profit"] = exit_spec.lock_profit
    frame["wf_trail_start"] = exit_spec.trail_start
    frame["wf_trail_distance"] = exit_spec.trail_distance


def hard_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["all_trades"]) >= args.min_validation_trades
        and int(row["validation_trades"]) >= args.min_validation_trades
        and float(row["all_win_rate"]) >= args.target_win_rate
        and float(row["validation_win_rate"]) >= args.target_win_rate
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_worst_day"]) >= -args.daily_loss_limit - 1e-6
        and bool(row["fold_no_leak_all_pass"])
    )


def research_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["validation_trades"]) >= args.min_validation_trades
        and float(row["validation_win_rate"]) >= args.target_win_rate
        and float(row["validation_total_net_pnl"]) > 0.0
        and bool(row["fold_no_leak_all_pass"])
    )


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["all_win_rate"]),
        float(row["all_total_net_pnl"]),
        int(row["all_trades"]),
    )


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def strategy_key_for(seed: dict[str, Any], filter_spec: FilterSpec, exit_spec: ExitSpec) -> str:
    return (
        f"wf_train_choice|{seed['motif']}|{seed['side']}|{seed['variant']}|{seed['window_name']}|"
        f"{filter_spec.key}|{exit_spec.key}"
    )


def build_audit(args: argparse.Namespace, orders: pd.DataFrame, dates: list[str]) -> dict[str, Any]:
    aux_ok = True
    for column in orders.columns:
        if column.endswith("_asof_lag_seconds"):
            values = pd.to_numeric(orders[column], errors="coerce")
            aux_ok = aux_ok and bool(((values >= 0) | values.isna()).all())
    chronological_windows = args.warmup_sessions >= 1 and args.train_sessions >= 1 and args.test_sessions >= 1
    return {
        "seed_universe_rank_source": "structural_signal_count_only_not_trade_pnl",
        "seed_rank_mode": args.seed_rank_mode,
        "fold_seed_exit_selection_train_only": True,
        "selection_stress_applied_to_train_trades_only": True,
        "rolling_threshold_train_only": True,
        "rolling_activation_train_only": True,
        "limit_fill_search_starts_signal_index_plus_one": True,
        "limit_fill_through_cents": args.fill_through_cents,
        "limit_fill_price": "limit_price",
        "path_exit_uses_post_fill_bars_only": True,
        "signal_features_asof_signal_time": True,
        "aux_asof_lags_nonnegative": aux_ok,
        "chronological_windows_configured": chronological_windows,
        "enough_sessions_for_warmup": len(dates) > args.warmup_sessions,
        "overall_pass": aux_ok and chronological_windows and len(dates) > args.warmup_sessions,
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Walk-Forward Limit Path Selector",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- seed specs: {summary['seed_specs']}; exit specs: {summary['exit_specs']}; "
        f"folds: {summary['folds']}; selected folds: {summary['selected_folds']}",
        f"- seed rank mode: `{summary['seed_rank_mode']}`",
        f"- train/test: {summary['train_sessions']}/{summary['test_sessions']} sessions",
        f"- limit fill: require through `{summary['execution_assumption']['fill_through_cents']:.2f}` cents; "
        f"fill at `{summary['execution_assumption']['fill_price']}`",
        f"- selection stress: entry adverse ${summary['selection_stress']['entry_adverse_per_share']:.2f}/share; "
        f"exit adverse ${summary['selection_stress']['exit_adverse_per_share']:.2f}/share; "
        f"commission side ${summary['selection_stress']['commission_per_share_side']:.2f}; "
        f"activation uses stress `{summary['selection_stress']['activation_uses_selection_stress']}`",
        f"- hard passes: {summary['hard_passes']}; research passes: {summary['research_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`; fold pass: `{summary['fold_no_leak_all_pass']}`",
        "",
        "## Top Rows",
        "",
    ]
    top_rows = summary["top_rows"][:12]
    if top_rows:
        lines.append("| rank | hard | research | profile | trades | win | net | valid trades | valid win | valid net | recent net | active folds |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top_rows, start=1):
            lines.append(
                f"| {index} | {row['hard_pass']} | {row['research_pass']} | `{row['activation_profile']}` | "
                f"{row['all_trades']} | {row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | {row['active_folds']} |"
            )
    else:
        lines.append("No rows were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "The seed universe is ranked by structural signal count rather than PnL. For each fold, the seed, filter threshold, exit spec, optional selection stress, and activation decision are computed from the rolling train window only, then applied to later test sessions. Limit fills start at signal_index + 1, and path exits only inspect bars after the fill.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- fold audit CSV: `{summary['outputs']['fold_audit_csv']}`",
            f"- top trades CSV: `{summary['outputs']['top_trades_csv']}`",
            f"- seed universe CSV: `{summary['outputs']['seed_universe_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


if __name__ == "__main__":
    raise SystemExit(main())
