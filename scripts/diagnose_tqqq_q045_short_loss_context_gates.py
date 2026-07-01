from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_extended_context_inputs_20260628_v1"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_goal_probe_20260629_v1"
    / "tqqq_action_policy_goal_trades.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_short_loss_context_gate_diagnostic_20260629_v1"
)

EXCLUDE_PREFIXES = (
    "label_",
    "wf_train_",
    "wf_test_",
    "ml_",
)
EXCLUDE_EXACT = {
    "date_ord",
    "entry",
    "close",
    "limit_price",
    "position_scale",
    "wf_position_scale",
    "action_threshold",
    "side_is_long",
    "side_is_short",
    "motif_is_snapback",
    "motif_is_trend_pullback",
}
EXCLUDE_SUFFIXES = (
    "_open",
    "_high",
    "_low",
    "_close",
    "_volume",
    "_dollar_volume",
    "_rows",
    "_complete_ratio",
)
ALLOW_EXACT = {
    "minute",
    "signal_index",
    "volume_ratio",
    "vwap_distance_pct",
    "ema_diff_pct",
    "session_move_pct",
    "prev_5_move_pct",
    "prev_15_move_pct",
    "range_pos_30",
    "distance_from_day_high_pct",
    "distance_from_day_low_pct",
    "wf_prob",
    "action_score",
    "action_fill_probability",
    "action_edge_score",
    "limit_offset_cents",
    "limit_distance_from_signal_close",
    "limit_distance_from_signal_close_cents",
    "limit_distance_from_signal_close_pct",
    "limit_distance_to_signal_bar_range",
    "limit_distance_pct_to_pre60_range",
    "timeout_x_offset_cents",
}
ALLOW_PREFIXES = (
    "qqq_",
    "spy_",
    "uvxy_",
    "x_",
    "tqqq_pre",
    "tqqq_open_930",
    "tqqq_prior_after",
    "tqqq_path_",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose q0.45 action-policy short-hold loss months with causal single-feature gates. "
            "Thresholds are computed from each selected order's walk-forward train window only. "
            "This script is diagnostic; generated order files must be replayed by the goal verifier "
            "before any gate can be considered."
        )
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--validation-start", default="2025-10-27")
    parser.add_argument("--recent-start", default="2026-05-27")
    parser.add_argument("--failed-months", default="2025-12,2026-02,2026-03")
    parser.add_argument("--short-hold-lt", type=int, default=31)
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--min-train-orders", type=int, default=30)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--max-order-files", type=int, default=20)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orders = load_orders(args.orders)
    trades = load_trades(args.trades)
    failed_months = {item.strip() for item in args.failed_months.split(",") if item.strip()}
    quantiles = [float(item.strip()) for item in args.quantiles.split(",") if item.strip()]
    directions = [item.strip() for item in args.directions.split(",") if item.strip()]

    merged = merge_trade_context(orders, trades, args, failed_months)
    feature_rows = candidate_features(orders)
    features = [row["feature"] for row in feature_rows]
    baseline = metric_row(
        name="baseline",
        feature="none",
        direction="all",
        quantile=math.nan,
        pass_sessions=set(orders["session_date"]),
        trades=merged,
        args=args,
    )

    threshold_cache: dict[tuple[str, str, str, float], float | None] = {}
    gate_rows: list[dict[str, Any]] = []
    pass_sessions_by_name: dict[str, set[str]] = {}
    for feature in features:
        for direction in directions:
            if direction not in {"high", "low"}:
                raise ValueError(f"Unknown direction: {direction}")
            for quantile in quantiles:
                pass_sessions, threshold_missing = apply_gate(
                    orders=orders,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    min_train_orders=int(args.min_train_orders),
                    cache=threshold_cache,
                )
                name = f"{feature}|{direction}|q{quantile:.2f}|drop"
                row = metric_row(
                    name=name,
                    feature=feature,
                    direction=direction,
                    quantile=quantile,
                    pass_sessions=pass_sessions,
                    trades=merged,
                    args=args,
                )
                row["source_orders"] = int(len(orders))
                row["pass_orders"] = int(orders["session_date"].isin(pass_sessions).sum())
                row["fail_orders"] = int(len(orders) - row["pass_orders"])
                row["threshold_missing_orders"] = int(threshold_missing)
                add_deltas(row, baseline)
                gate_rows.append(row)
                pass_sessions_by_name[name] = pass_sessions

    gate_rows.sort(key=gate_sort_key, reverse=True)
    top_rows = gate_rows[: int(args.max_order_files)]

    order_files: dict[str, str] = {}
    for index, row in enumerate(top_rows, start=1):
        name = str(row["name"])
        filtered = orders.loc[orders["session_date"].isin(pass_sessions_by_name[name])].copy()
        path = args.out_dir / f"top{index:02d}_{safe_name(name)}_orders.csv"
        filtered.to_csv(path, index=False)
        row["order_file"] = str(path)
        order_files[name] = str(path)

    feature_path = args.out_dir / "q045_short_loss_candidate_features.csv"
    context_path = args.out_dir / "q045_trade_context_rows.csv"
    gate_path = args.out_dir / "q045_short_loss_gate_scan.csv"
    top_path = args.out_dir / "q045_short_loss_top_gates.csv"
    report_path = args.out_dir / "q045_short_loss_context_gate_report.md"
    summary_path = args.out_dir / "q045_short_loss_context_gate_summary.json"

    pd.DataFrame(feature_rows).to_csv(feature_path, index=False)
    merged.to_csv(context_path, index=False)
    pd.DataFrame(gate_rows).to_csv(gate_path, index=False)
    pd.DataFrame(top_rows).to_csv(top_path, index=False)

    summary = {
        "orders": str(args.orders),
        "trades": str(args.trades),
        "out_dir": str(args.out_dir),
        "validation_start": args.validation_start,
        "recent_start": args.recent_start,
        "failed_months": sorted(failed_months),
        "short_hold_lt": int(args.short_hold_lt),
        "candidate_feature_count": len(features),
        "gate_count": len(gate_rows),
        "baseline": baseline,
        "top_gates": top_rows[:30],
        "audit": {
            "one_order_per_session": bool(int(orders.groupby("session_date").size().max()) == 1),
            "thresholds_from_selected_order_wf_train_window_only": True,
            "drop_only_no_entry_reselection": True,
            "future_label_columns_excluded": True,
            "generated_order_files_require_goal_verifier_replay": True,
        },
        "outputs": {
            "features": str(feature_path),
            "trade_context": str(context_path),
            "gate_scan": str(gate_path),
            "top_gates": str(top_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
            "order_files": order_files,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    required = {"session_date", "wf_train_start", "wf_train_end"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Orders missing required columns: {missing}")
    max_per_session = int(frame.groupby("session_date").size().max()) if len(frame) else 0
    if max_per_session > 1:
        raise RuntimeError("This diagnostic expects at most one selected order per session.")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["hold_minutes"] = pd.to_numeric(frame["hold_minutes"], errors="coerce").fillna(0).astype(int)
    return frame.sort_values(["session_date", "entry_index", "exit_index"]).reset_index(drop=True)


def merge_trade_context(
    orders: pd.DataFrame,
    trades: pd.DataFrame,
    args: argparse.Namespace,
    failed_months: set[str],
) -> pd.DataFrame:
    order_cols = ["session_date"] + candidate_feature_names(orders)
    merged = trades.merge(orders[order_cols], on="session_date", how="left", validate="many_to_one").copy()
    merged["month"] = merged["session_date"].str[:7]
    merged["is_validation"] = merged["session_date"] >= str(args.validation_start)
    merged["is_recent"] = merged["session_date"] >= str(args.recent_start)
    merged["is_short_hold"] = merged["hold_minutes"] < int(args.short_hold_lt)
    merged["is_failed_month"] = merged["month"].isin(failed_months)
    merged["is_short_failed_month"] = merged["is_short_hold"] & merged["is_failed_month"] & merged["is_validation"]
    merged["is_win"] = merged["net_pnl"] > 0.0
    return merged


def candidate_feature_names(frame: pd.DataFrame) -> list[str]:
    return [row["feature"] for row in candidate_features(frame)]


def candidate_features(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for column in frame.columns:
        if not feature_allowed(column):
            continue
        values = pd.to_numeric(frame[column], errors="coerce").replace([math.inf, -math.inf], math.nan)
        non_null = int(values.notna().sum())
        if non_null < 80:
            continue
        unique = int(values.nunique(dropna=True))
        if unique < 5:
            continue
        rows.append(
            {
                "feature": column,
                "non_null": non_null,
                "unique": unique,
                "median": float(values.median()),
                "p20": float(values.quantile(0.20)),
                "p80": float(values.quantile(0.80)),
            }
        )
    return sorted(rows, key=lambda row: str(row["feature"]))


def feature_allowed(column: str) -> bool:
    if column in EXCLUDE_EXACT:
        return False
    if column.startswith(EXCLUDE_PREFIXES):
        return False
    if column.endswith(EXCLUDE_SUFFIXES) and column not in ALLOW_EXACT:
        return False
    if column in ALLOW_EXACT:
        return True
    return column.startswith(ALLOW_PREFIXES) and any(
        token in column
        for token in (
            "_pct",
            "_pos",
            "_ratio",
            "_spread",
            "realized_vol",
            "net_vs_range",
            "high_before_low",
        )
    )


def apply_gate(
    *,
    orders: pd.DataFrame,
    feature: str,
    direction: str,
    quantile: float,
    min_train_orders: int,
    cache: dict[tuple[str, str, str, float], float | None],
) -> tuple[set[str], int]:
    pass_sessions: set[str] = set()
    threshold_missing = 0
    for row in orders[["session_date", "wf_train_start", "wf_train_end", feature]].to_dict("records"):
        threshold = threshold_for_window(
            orders=orders,
            feature=feature,
            train_start=str(row["wf_train_start"]),
            train_end=str(row["wf_train_end"]),
            quantile=quantile,
            min_train_orders=min_train_orders,
            cache=cache,
        )
        if threshold is None:
            threshold_missing += 1
            pass_sessions.add(str(row["session_date"]))
            continue
        value = finite_float(row.get(feature))
        if value is None:
            continue
        if direction == "high" and value >= threshold:
            pass_sessions.add(str(row["session_date"]))
        if direction == "low" and value <= threshold:
            pass_sessions.add(str(row["session_date"]))
    return pass_sessions, threshold_missing


def threshold_for_window(
    *,
    orders: pd.DataFrame,
    feature: str,
    train_start: str,
    train_end: str,
    quantile: float,
    min_train_orders: int,
    cache: dict[tuple[str, str, str, float], float | None],
) -> float | None:
    key = (feature, train_start, train_end, quantile)
    if key in cache:
        return cache[key]
    values = pd.to_numeric(
        orders.loc[orders["session_date"].between(train_start, train_end), feature],
        errors="coerce",
    ).replace([math.inf, -math.inf], math.nan)
    values = values.dropna()
    if len(values) < min_train_orders:
        cache[key] = None
    else:
        cache[key] = float(values.quantile(quantile))
    return cache[key]


def metric_row(
    *,
    name: str,
    feature: str,
    direction: str,
    quantile: float,
    pass_sessions: set[str],
    trades: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, Any]:
    kept = trades.loc[trades["session_date"].isin(pass_sessions)].copy()
    removed = trades.loc[~trades["session_date"].isin(pass_sessions)].copy()
    validation = kept.loc[kept["is_validation"]]
    recent = kept.loc[kept["is_recent"]]
    short_failed = kept.loc[kept["is_short_failed_month"]]
    removed_short_failed = removed.loc[removed["is_short_failed_month"]]
    row = {
        "name": name,
        "feature": feature,
        "direction": direction,
        "quantile": quantile,
        **prefix_metrics("validation", metrics(validation, float(args.initial_capital))),
        **prefix_metrics("recent", metrics(recent, float(args.initial_capital))),
        **prefix_metrics("short_failed_month", metrics(short_failed, float(args.initial_capital))),
        "removed_trades": int(len(removed)),
        "removed_validation_trades": int(removed["is_validation"].sum()),
        "removed_short_failed_month_trades": int(removed_short_failed.shape[0]),
        "removed_short_failed_month_losers": int((removed_short_failed["net_pnl"] <= 0.0).sum()),
        "removed_short_failed_month_winners": int((removed_short_failed["net_pnl"] > 0.0).sum()),
        "removed_short_failed_month_net": float(removed_short_failed["net_pnl"].sum()),
    }
    row["primary_pass_approx"] = bool(
        int(row["validation_trades"]) >= int(args.min_validation_trades)
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["recent_total_net_pnl"]) > 0.0
        and float(row["validation_worst_day"]) >= -500.0
    )
    return row


def metrics(frame: pd.DataFrame, initial_capital: float) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "max_drawdown": 0.0,
        }
    pnl = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    equity = initial_capital
    peak = equity
    max_dd = 0.0
    for value in pnl.tolist():
        equity += float(value)
        peak = max(peak, equity)
        max_dd = min(max_dd, equity - peak)
    daily = pnl.groupby(frame["session_date"]).sum()
    return {
        "trades": int(len(frame)),
        "win_rate": float((pnl > 0.0).mean()),
        "total_net_pnl": float(pnl.sum()),
        "worst_day": float(min(0.0, daily.min())),
        "max_drawdown": float(max_dd),
    }


def prefix_metrics(prefix: str, row: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in row.items()}


def add_deltas(row: dict[str, Any], baseline: dict[str, Any]) -> None:
    for key in (
        "validation_trades",
        "validation_win_rate",
        "validation_total_net_pnl",
        "validation_max_drawdown",
        "recent_total_net_pnl",
        "short_failed_month_total_net_pnl",
    ):
        row[f"delta_{key}"] = float(row[key]) - float(baseline[key])


def gate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("primary_pass_approx", False)),
        float(row.get("delta_validation_total_net_pnl", 0.0)),
        float(row.get("short_failed_month_total_net_pnl", 0.0)),
        int(row.get("removed_short_failed_month_losers", 0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        -int(row.get("removed_validation_trades", 0)),
    )


def write_report(summary: dict[str, Any]) -> str:
    lines = [
        "# TQQQ q0.45 Short-Loss Context Gate Diagnostic",
        "",
        "## Summary",
        "",
        f"- orders: `{summary['orders']}`",
        f"- trades: `{summary['trades']}`",
        f"- candidate features: `{summary['candidate_feature_count']}`",
        f"- gates scanned: `{summary['gate_count']}`",
        f"- failed months focus: `{', '.join(summary['failed_months'])}`",
        f"- short hold: `< {summary['short_hold_lt']} minutes`",
        "",
        "## Baseline",
        "",
        "| validation trades | validation win | validation net | recent net | short failed-month net |",
        "|---:|---:|---:|---:|---:|",
    ]
    base = summary["baseline"]
    lines.append(
        f"| {base['validation_trades']} | {base['validation_win_rate']:.1%} | "
        f"${base['validation_total_net_pnl']:,.2f} | ${base['recent_total_net_pnl']:,.2f} | "
        f"${base['short_failed_month_total_net_pnl']:,.2f} |"
    )
    lines.extend(
        [
            "",
            "## Top Gates",
            "",
            "| rank | feature | dir | q | valid trades | valid win | valid net | delta valid net | recent net | short failed-month net | removed short losers/winners | order file |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for index, row in enumerate(summary["top_gates"][:20], start=1):
        order_file = row.get("order_file", "")
        lines.append(
            f"| {index} | `{row['feature']}` | `{row['direction']}` | {row['quantile']:.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['delta_validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | ${row['short_failed_month_total_net_pnl']:,.2f} | "
            f"{row['removed_short_failed_month_losers']}/{row['removed_short_failed_month_winners']} | "
            f"`{order_file}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Feature values are from q0.45 selected orders and exclude future label columns.",
            "- Gate thresholds are computed from each order's selected-order walk-forward train window only.",
            "- This scan is diagnostic and uses filled-trade rows for fast scoring; generated order files must be replayed with the goal verifier before promotion.",
            "- No daily best-score, daily quota, entry reselection, or same-day ranking is used.",
            "",
            "## Files",
            "",
            f"- feature list: `{summary['outputs']['features']}`",
            f"- trade context: `{summary['outputs']['trade_context']}`",
            f"- gate scan: `{summary['outputs']['gate_scan']}`",
            f"- top gates: `{summary['outputs']['top_gates']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def safe_name(value: str) -> str:
    out = []
    for char in value:
        if char.isalnum():
            out.append(char)
        else:
            out.append("_")
    return "_".join("".join(out).split("_"))[:180]


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
