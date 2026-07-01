from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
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

from build_tqqq_leak_safe_dataset_v2 import add_cross_features, build_symbol_features  # noqa: E402
from mine_tqqq_limit_scalps import (  # noqa: E402
    apply_base_spec,
    backtest_limit_candidate,
    build_base_specs,
    build_brackets,
    build_limit_orders,
    group_orders,
    rank_base_specs,
)
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv"
DEFAULT_SPY = ROOT_DIR / "data/training/spy_1m_730d_polygon.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_regime_filters"


@dataclass(frozen=True)
class FilterSpec:
    feature: str
    op: str
    quantile: float

    @property
    def key(self) -> str:
        if self.op == "all":
            return "all"
        direction = "ge" if self.op == ">=" else "le"
        return f"{self.feature}_{direction}_q{self.quantile:.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine causal TQQQ limit-entry scalp rules with train-only regime thresholds."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse-orders", action="store_true")
    parser.add_argument("--orders-path", type=Path)
    parser.add_argument(
        "--reuse-enriched-orders",
        action="store_true",
        help="Treat --orders-path as an already enriched orders file and skip auxiliary feature merging.",
    )
    parser.add_argument("--event-library", choices=("base", "expanded", "all"), default="base")
    parser.add_argument(
        "--orders-only",
        action="store_true",
        help="Only build the causal limit-order file with auxiliary features, then exit before candidate ranking.",
    )
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-train-signals", type=int, default=180)
    parser.add_argument("--min-all-trades", type=int, default=120)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument(
        "--min-static-payoff-ratio",
        type=float,
        default=1.0,
        help="Minimum static net target/stop ratio kept in the bracket grid.",
    )
    parser.add_argument("--top-bases", type=int, default=80)
    parser.add_argument("--limit-brackets", type=int, default=80)
    parser.add_argument("--motif-filter", default="")
    parser.add_argument("--side-filter", default="")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw_orders_path = args.orders_path or args.out_dir / "tqqq_limit_regime_raw_orders.csv"
    if args.reuse_enriched_orders:
        if args.orders_path is None:
            raise ValueError("--reuse-enriched-orders requires --orders-path")
        orders = pd.read_csv(args.orders_path)
        orders["session_date"] = orders["session_date"].astype(str)
        raw_orders = pd.DataFrame()
        orders_path = args.orders_path
    elif args.reuse_orders and raw_orders_path.exists():
        raw_orders = pd.read_csv(raw_orders_path)
        orders = merge_aux_features(raw_orders, sessions, args)
        orders_path = args.out_dir / "tqqq_limit_regime_orders.csv"
        orders.to_csv(orders_path, index=False)
    else:
        raw_orders = build_limit_orders(sessions, event_library=args.event_library)
        raw_orders.to_csv(raw_orders_path, index=False)
        orders = merge_aux_features(raw_orders, sessions, args)
        orders_path = args.out_dir / "tqqq_limit_regime_orders.csv"
        orders.to_csv(orders_path, index=False)
    if args.orders_only:
        summary = {
            "data": str(args.data),
            "orders_raw": str(raw_orders_path),
            "orders": str(orders_path),
            "event_library": args.event_library,
            "sessions": len(sessions),
            "first_session": min(sessions),
            "last_session": max(sessions),
            "split_date": split_date,
            "orders_count": int(len(orders)),
            "motif_counts": value_counts(orders, "motif"),
            "side_counts": value_counts(orders, "side"),
            "audit": {
                "signal_features_known_at_signal_time": True,
                "aux_asof_lags_nonnegative": aux_asof_lags_nonnegative(orders),
                "limit_fill_search_not_run_in_orders_only": True,
                "overall_pass": aux_asof_lags_nonnegative(orders),
            },
            "output_files": {
                "orders": str(orders_path),
                "raw_orders": str(raw_orders_path),
                "report": str(args.out_dir / "tqqq_limit_regime_orders_only_report.md"),
            },
        }
        (args.out_dir / "tqqq_limit_regime_orders_only_summary.json").write_text(
            json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        write_orders_only_report(args.out_dir / "tqqq_limit_regime_orders_only_report.md", summary)
        print(json.dumps(to_native(summary), indent=2, sort_keys=True))
        return 0

    train_orders = orders[orders["session_date"].astype(str) < split_date].copy()
    base_specs = rank_base_specs(build_base_specs(train_orders, min_signals=args.min_train_signals))
    if args.motif_filter:
        allowed = parse_csv_arg(args.motif_filter)
        base_specs = [spec for spec in base_specs if spec["motif"] in allowed]
    if args.side_filter:
        allowed = parse_csv_arg(args.side_filter)
        base_specs = [spec for spec in base_specs if spec["side"] in allowed]
    if args.top_bases > 0:
        base_specs = base_specs[: args.top_bases]

    filters = build_filter_specs(orders)
    brackets = build_brackets(args.commission_per_share_side, min_static_payoff_ratio=args.min_static_payoff_ratio)
    if args.limit_brackets > 0:
        brackets = evenly_sample(brackets, args.limit_brackets)

    rows: list[dict[str, Any]] = []
    best_trades: list[Any] = []
    best_key: tuple[Any, ...] | None = None
    total = max(1, len(base_specs) * len(filters) * len(brackets))
    evaluated = 0
    skipped_thin = 0
    for base_index, base in enumerate(base_specs, start=1):
        base_all = apply_base_spec(orders, base)
        base_train = base_all[base_all["session_date"].astype(str) < split_date].copy()
        for filter_spec in filters:
            resolved = resolve_filter(base_train, filter_spec)
            if resolved is None:
                skipped_thin += len(brackets)
                continue
            threshold, threshold_train_count = resolved
            filtered_all = apply_filter(base_all, filter_spec, threshold)
            filtered_train = filtered_all[filtered_all["session_date"].astype(str) < split_date]
            if len(filtered_train) < args.min_train_signals:
                skipped_thin += len(brackets)
                continue
            grouped = group_orders(filtered_all)
            for bracket in brackets:
                evaluated += 1
                if evaluated == 1 or evaluated % 5000 == 0:
                    print(
                        f"TQQQ limit-regime {evaluated}/{total} "
                        f"base {base_index}/{len(base_specs)} orders={len(filtered_all)}",
                        flush=True,
                    )
                candidate = {
                    **base,
                    **bracket,
                    "initial_capital": args.initial_capital,
                    "daily_loss_limit": args.daily_loss_limit,
                    "commission_per_share_side": args.commission_per_share_side,
                    "max_trades_per_day": args.max_trades_per_day,
                }
                trades = backtest_limit_candidate(grouped, sessions, candidate)
                row = candidate_row(
                    candidate,
                    filter_spec,
                    threshold,
                    threshold_train_count,
                    len(filtered_all),
                    len(filtered_train),
                    trades,
                    split_date,
                    recent_start,
                    args,
                )
                rows.append(row)
                key = sort_key(row)
                if best_key is None or key > best_key:
                    best_key = key
                    best_trades = trades

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_limit_regime_candidates.csv"
    write_rows(candidates_path, rows)
    top_trades_path = args.out_dir / "tqqq_limit_regime_top_trades.csv"
    if best_trades:
        write_rows(top_trades_path, [trade.__dict__ for trade in best_trades])

    audit = {
        "threshold_source_train_only_before_split": True,
        "split_date": split_date,
        "signal_index_before_fill_search": True,
        "limit_fill_search_starts_signal_index_plus_one": True,
        "aux_asof_lags_nonnegative": aux_asof_lags_nonnegative(orders),
        "base_specs_from_train_orders_only": True,
        "overall_pass": aux_asof_lags_nonnegative(orders),
    }
    summary = {
        "data": str(args.data),
        "orders_raw": str(raw_orders_path),
        "orders": str(orders_path),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "event_library": args.event_library,
        "recent_start": recent_start.isoformat(),
        "base_specs": len(base_specs),
        "filters": len(filters),
        "brackets": len(brackets),
        "tested_candidates": len(rows),
        "skipped_thin": skipped_thin,
        "formal_passes": sum(1 for row in rows if row["formal_pass"]),
        "research_passes": sum(1 for row in rows if row["research_pass"]),
        "audit": audit,
        "target": {
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "commission_per_share_side": args.commission_per_share_side,
            "max_trades_per_day": args.max_trades_per_day,
            "min_train_signals": args.min_train_signals,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_payoff_ratio": args.target_payoff_ratio,
            "min_static_payoff_ratio": args.min_static_payoff_ratio,
        },
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "report": str(args.out_dir / "tqqq_limit_regime_report.md"),
        },
        "top_candidates": rows[:20],
    }
    (args.out_dir / "tqqq_limit_regime_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "tqqq_limit_regime_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def merge_aux_features(orders: pd.DataFrame, sessions: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    merged = add_tqqq_context_features(orders, sessions)
    merged["_dt"] = pd.to_datetime(merged["signal_time"], utc=True)
    for symbol, path in (("qqq", args.qqq), ("spy", args.spy), ("uvxy", args.uvxy)):
        aux = build_symbol_features(symbol, path)
        merged = pd.merge_asof(
            merged.sort_values("_dt"),
            aux.sort_values("_dt"),
            on="_dt",
            direction="backward",
            tolerance=pd.Timedelta(seconds=120),
        )
        asof_col = f"{symbol}_asof_time"
        merged[f"{symbol}_asof_lag_seconds"] = (
            merged["_dt"] - pd.to_datetime(merged[asof_col], utc=True)
        ).dt.total_seconds()
    merged = add_cross_features(merged)
    aux_columns = [
        column
        for column in merged.columns
        if column.startswith(("qqq_", "spy_", "uvxy_", "x_"))
        and not column.endswith("_asof_time")
        and not column.endswith("_asof_lag_seconds")
    ]
    return merged.dropna(subset=aux_columns).drop(columns=["_dt"]).reset_index(drop=True)


def add_tqqq_context_features(orders: pd.DataFrame, sessions: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for row in orders.to_dict("records"):
        session = sessions[str(row["session_date"])]
        index = int(row["signal_index"])
        close = float(session.close[index])
        session_open = float(session.open[0])
        prev_5_index = max(0, index - 5)
        prev_5_close = float(session.close[prev_5_index])
        rows.append(
            {
                "session_move_pct": (close - session_open) / max(session_open, 1e-9),
                "prev_5_move_pct": (close - prev_5_close) / max(prev_5_close, 1e-9),
            }
        )
    context = pd.DataFrame(rows, index=orders.index)
    return pd.concat([orders.copy(), context], axis=1)


def build_filter_specs(orders: pd.DataFrame) -> list[FilterSpec]:
    raw = [
        FilterSpec("all", "all", 0.50),
        FilterSpec("qqq_session_move_pct", ">=", 0.60),
        FilterSpec("qqq_session_move_pct", ">=", 0.70),
        FilterSpec("qqq_session_move_pct", "<=", 0.30),
        FilterSpec("x_risk_on_session", ">=", 0.60),
        FilterSpec("x_risk_on_session", ">=", 0.70),
        FilterSpec("uvxy_session_move_pct", "<=", 0.30),
        FilterSpec("uvxy_session_move_pct", "<=", 0.40),
        FilterSpec("uvxy_session_move_pct", ">=", 0.60),
        FilterSpec("vwap_distance_pct", ">=", 0.60),
        FilterSpec("vwap_distance_pct", "<=", 0.40),
        FilterSpec("ema_diff_pct", ">=", 0.60),
        FilterSpec("ema_diff_pct", "<=", 0.40),
        FilterSpec("volume_ratio", ">=", 0.60),
        FilterSpec("volume_ratio", ">=", 0.75),
    ]
    columns = set(orders.columns)
    return [spec for spec in raw if spec.op == "all" or spec.feature in columns]


def resolve_filter(train: pd.DataFrame, spec: FilterSpec) -> tuple[float, int] | None:
    if spec.op == "all":
        return math.nan, len(train)
    values = pd.to_numeric(train[spec.feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    return float(values.quantile(spec.quantile)), int(len(values))


def apply_filter(frame: pd.DataFrame, spec: FilterSpec, threshold: float) -> pd.DataFrame:
    if spec.op == "all":
        return frame.copy()
    values = pd.to_numeric(frame[spec.feature], errors="coerce")
    if spec.op == ">=":
        return frame[values >= threshold].copy()
    if spec.op == "<=":
        return frame[values <= threshold].copy()
    raise ValueError(f"Unknown filter op: {spec.op}")


def candidate_row(
    candidate: dict[str, Any],
    filter_spec: FilterSpec,
    threshold: float,
    threshold_train_count: int,
    filtered_order_count: int,
    filtered_train_order_count: int,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_metrics = summarize(trades)
    validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
    recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
    formal_pass = (
        all_metrics["trades"] >= args.min_all_trades
        and validation_metrics["trades"] >= args.min_validation_trades
        and all_metrics["win_rate"] >= args.target_win_rate
        and validation_metrics["win_rate"] >= args.target_win_rate
        and all_metrics["payoff_ratio"] >= args.target_payoff_ratio
        and validation_metrics["payoff_ratio"] >= args.target_payoff_ratio
        and all_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and validation_metrics["worst_day"] >= -args.daily_loss_limit - 1e-6
        and all_metrics["total_net_pnl"] > 0
        and validation_metrics["total_net_pnl"] > 0
    )
    research_pass = (
        validation_metrics["trades"] >= args.min_validation_trades
        and validation_metrics["win_rate"] >= args.target_win_rate
        and validation_metrics["total_net_pnl"] > 0
        and all_metrics["total_net_pnl"] > 0
    )
    strategy_key = (
        f"{candidate['motif']}|{candidate['side']}|{candidate['variant']}|{candidate['window_name']}|"
        f"{filter_spec.key}|t={float(candidate['target_per_share']):.2f}|"
        f"s={float(candidate['stop_per_share']):.2f}|h={int(candidate['max_hold_minutes'])}"
    )
    row = {
        "strategy_key": strategy_key,
        "formal_pass": formal_pass,
        "research_pass": research_pass,
        "base_key": candidate["base_key"],
        "motif": candidate["motif"],
        "side": candidate["side"],
        "variant": candidate["variant"],
        "window_name": candidate["window_name"],
        "entry_start_minute": candidate["entry_start_minute"],
        "entry_cutoff_minute": candidate["entry_cutoff_minute"],
        "base_train_signal_count": candidate["signal_count"],
        "filter_key": filter_spec.key,
        "filter_feature": filter_spec.feature,
        "filter_op": filter_spec.op,
        "filter_quantile": filter_spec.quantile,
        "filter_threshold": threshold,
        "threshold_source": "train_orders_before_split_only",
        "threshold_train_count": threshold_train_count,
        "filtered_order_count": filtered_order_count,
        "filtered_train_order_count": filtered_train_order_count,
        "target_per_share": candidate["target_per_share"],
        "stop_per_share": candidate["stop_per_share"],
        "max_hold_minutes": candidate["max_hold_minutes"],
        "static_net_payoff_ratio": candidate["static_net_payoff_ratio"],
        "initial_capital": candidate["initial_capital"],
        "daily_loss_limit": candidate["daily_loss_limit"],
        "commission_per_share_side": candidate["commission_per_share_side"],
        "max_trades_per_day": candidate["max_trades_per_day"],
    }
    row.update(prefix_metrics("all", all_metrics))
    row.update(prefix_metrics("validation", validation_metrics))
    row.update(prefix_metrics("recent", recent_metrics))
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    enough = row["all_trades"] >= 120 and row["validation_trades"] >= 50
    return (
        bool(row["formal_pass"]),
        bool(row["research_pass"]),
        enough,
        row["validation_win_rate"],
        row["validation_total_net_pnl"],
        row["all_win_rate"],
        row["all_total_net_pnl"],
        row["validation_trades"],
        row["all_trades"],
    )


def evenly_sample(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    if limit == 1:
        return [rows[0]]
    last = len(rows) - 1
    out: list[dict[str, Any]] = []
    used: set[int] = set()
    for item in range(limit):
        index = round(item * last / (limit - 1))
        if index in used:
            continue
        used.add(index)
        out.append(rows[index])
    return out


def aux_asof_lags_nonnegative(frame: pd.DataFrame) -> bool:
    for column in frame.columns:
        if column.endswith("_asof_lag_seconds"):
            values = pd.to_numeric(frame[column], errors="coerce")
            if not bool(((values >= 0) | values.isna()).all()):
                return False
    return True


def value_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    if frame.empty or column not in frame:
        return {}
    return {str(key): int(value) for key, value in frame[column].value_counts().sort_index().items()}


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Limit Regime Filter Research",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- base specs: {summary['base_specs']}; filters: {summary['filters']}; brackets: {summary['brackets']}",
        f"- candidates: {summary['tested_candidates']}; formal passes: {summary['formal_passes']}; research passes: {summary['research_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Candidates",
        "",
    ]
    top = summary["top_candidates"][:15]
    if top:
        lines.append("| rank | pass | strategy | trades | win | payoff | net | valid trades | valid win | valid net | recent net |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['formal_pass']} | `{row['strategy_key']}` | "
                f"{row['all_trades']} | {row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
                f"${row['all_total_net_pnl']:,.2f} | {row['validation_trades']} | "
                f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
                f"${row['recent_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Base specs and filter thresholds are resolved from pre-split train orders only. Signal features are known at signal_time, auxiliary features are backward as-of merged, and limit fill search starts on signal_index + 1.",
            "",
            "## Files",
            "",
            f"- candidates: `{summary['output_files']['candidates']}`",
            f"- top trades: `{summary['output_files']['top_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_orders_only_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Limit Regime Orders Only",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- event library: `{summary['event_library']}`",
        f"- orders: {summary['orders_count']}",
        f"- motif counts: `{summary['motif_counts']}`",
        f"- side counts: `{summary['side_counts']}`",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## No-Leak Rule",
        "",
        "Orders are generated from signal-time TQQQ bars and backward as-of auxiliary features only. This mode does not evaluate PnL, choose thresholds, or inspect future fill/exit paths.",
        "",
        "## Files",
        "",
        f"- orders: `{summary['output_files']['orders']}`",
        f"- raw orders: `{summary['output_files']['raw_orders']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
