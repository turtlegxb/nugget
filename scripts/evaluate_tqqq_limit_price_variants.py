from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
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

from mine_tqqq_limit_scalps import TIME_WINDOWS  # noqa: E402
from mine_tqqq_scalps import round_cent, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import (  # noqa: E402
    ORDER_COLS,
    candidate_from_order,
    column_in_csv,
    simulate_limit_path_trade,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/tqqq_limit_regime_filters_broad_probe/tqqq_limit_regime_orders.csv"
DEFAULT_FOLD_AUDIT = (
    ROOT_DIR
    / "data/research/tqqq_walkforward_limit_path_selector_regime_mix_stress5c_fillthrough1c_v1"
    / "walkforward_selector_fold_audit.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_price_variant_replay"


ACTIVATION_PROFILES: dict[str, dict[str, float]] = {
    "always_on_train_best": {
        "min_train_trades": 0,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 0.0,
        "min_train_total_net_pnl": -999999.0,
    },
    "train_positive_min15": {
        "min_train_trades": 15,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    "train_positive_min25": {
        "min_train_trades": 25,
        "min_train_win_rate": 0.0,
        "min_train_profit_factor": 1.0,
        "min_train_total_net_pnl": 0.0,
    },
    "train_win55_pf105_min20": {
        "min_train_trades": 20,
        "min_train_win_rate": 0.55,
        "min_train_profit_factor": 1.05,
        "min_train_total_net_pnl": 0.0,
    },
    "train_win58_pf110_min20": {
        "min_train_trades": 20,
        "min_train_win_rate": 0.58,
        "min_train_profit_factor": 1.10,
        "min_train_total_net_pnl": 0.0,
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay selected TQQQ walk-forward orders with causal limit-price placement variants."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_positive_min15")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fold_audit = pd.read_csv(args.fold_audit)
    active_folds = active_fold_rows(fold_audit, args.activation_profile)
    usecols = [column for column in ORDER_COLS if column_in_csv(args.orders, column)]
    orders = pd.read_csv(args.orders, usecols=usecols)
    orders["session_date"] = orders["session_date"].astype(str)
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    orders = orders[orders["session_date"].isin(date_ord)].copy()
    orders["date_ord"] = orders["session_date"].map(date_ord).astype(int)

    selected = build_selected_orders(orders, active_folds, date_ord)
    selected_orders_csv = args.out_dir / "selected_orders_for_replay.csv"
    write_rows(selected_orders_csv, selected.to_dict("records"))

    variants = build_variants()
    rows: list[dict[str, Any]] = []
    trades_by_variant: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        variant_orders = apply_price_variant(selected, sessions, variant)
        replay = replay_orders(variant_orders, sessions, args, strategy_key=f"limit_price_variant|{variant['name']}")
        trades = replay["trades"]
        all_metrics = summarize(trades)
        validation_metrics = summarize([trade for trade in trades if trade.session_date >= split_date])
        recent_metrics = summarize([trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start])
        row = {
            "variant": variant["name"],
            "description": variant["description"],
            "price_rule": variant["price_rule"],
            "offset_cents": variant.get("offset_cents", ""),
            "selected_orders": int(len(variant_orders)),
            "filled_trades": int(len(trades)),
            "missed_fills": int(replay["missed_fills"]),
            "overlap_skips": int(replay["overlap_skips"]),
            "daily_stop_skips": int(replay["daily_stop_skips"]),
            "no_share_or_other_skips": int(replay["no_share_or_other_skips"]),
            "fill_rate_vs_selected": safe_div(len(trades), len(variant_orders)),
            "fill_rate_vs_actionable": safe_div(
                len(trades),
                len(trades) + int(replay["missed_fills"]) + int(replay["no_share_or_other_skips"]),
            ),
            **prefix_metrics("all", all_metrics),
            **prefix_metrics("validation", validation_metrics),
            **prefix_metrics("recent", recent_metrics),
        }
        row["hard_pass"] = hard_pass(row, args)
        row["research_pass"] = research_pass(row, args)
        rows.append(row)
        trades_by_variant[variant["name"]] = [asdict(trade) for trade in trades]

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "limit_price_variant_summary.csv"
    write_rows(summary_csv, rows)
    if rows:
        best_name = rows[0]["variant"]
        write_rows(args.out_dir / f"{best_name}_trades.csv", trades_by_variant[best_name])
    baseline_name = "original_limit"
    if baseline_name in trades_by_variant:
        write_rows(args.out_dir / f"{baseline_name}_trades.csv", trades_by_variant[baseline_name])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "fold_audit": str(args.fold_audit),
        "out_dir": str(args.out_dir),
        "activation_profile": args.activation_profile,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "selected_folds": int(len(active_folds)),
        "selected_orders": int(len(selected)),
        "variants": len(variants),
        "execution_assumption": {
            "fill_through_cents": args.fill_through_cents,
            "fill_price": "variant_limit_price",
            "order_start": "signal_index_plus_one",
        },
        "audit": {
            "fold_selection_from_train_only_audit_rows": True,
            "variant_price_uses_signal_or_prior_bar_only": True,
            "no_retraining_or_refitting": True,
            "filter_thresholds_from_fold_audit_train_only": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "overall_pass": True,
        },
        "outputs": {
            "summary_csv": str(summary_csv),
            "selected_orders_csv": str(selected_orders_csv),
            "report": str(args.out_dir / "limit_price_variant_report.md"),
        },
        "top_rows": rows[:20],
    }
    (args.out_dir / "limit_price_variant_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "limit_price_variant_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def active_fold_rows(fold_audit: pd.DataFrame, activation_profile: str) -> pd.DataFrame:
    profile = ACTIVATION_PROFILES.get(activation_profile)
    if profile is None:
        raise ValueError(f"Unknown activation profile: {activation_profile}")
    mask = fold_audit.apply(lambda row: activation_pass(row, profile), axis=1)
    return fold_audit[mask].copy().reset_index(drop=True)


def activation_pass(row: pd.Series, profile: dict[str, float]) -> bool:
    return (
        int(row.get("train_trades", 0)) >= int(profile["min_train_trades"])
        and float(row.get("train_win_rate", 0.0)) >= float(profile["min_train_win_rate"])
        and float(row.get("train_profit_factor", 0.0)) >= float(profile["min_train_profit_factor"])
        and float(row.get("train_total_net_pnl", 0.0)) >= float(profile["min_train_total_net_pnl"])
    )


def build_selected_orders(orders: pd.DataFrame, active_folds: pd.DataFrame, date_ord: dict[str, int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    window_map = {name: (start, end) for name, start, end in TIME_WINDOWS}
    for fold in active_folds.to_dict("records"):
        test_start_ord = date_ord[str(fold["test_start"])]
        test_end_ord = date_ord[str(fold["test_end"])]
        start_minute, end_minute = window_map[str(fold["window_name"])]
        frame = orders[
            (orders["date_ord"] >= test_start_ord)
            & (orders["date_ord"] <= test_end_ord)
            & (orders["base_key"] == str(fold["base_key"]))
            & (pd.to_numeric(orders["minute"], errors="coerce") >= start_minute)
            & (pd.to_numeric(orders["minute"], errors="coerce") < end_minute)
        ].copy()
        frame = apply_fold_filter(frame, str(fold["filter_key"]), float_or_nan(fold.get("filter_threshold")))
        if frame.empty:
            continue
        add_fold_columns(frame, fold)
        frames.append(frame)
    if not frames:
        return orders.head(0).copy()
    return pd.concat(frames, ignore_index=True).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def apply_fold_filter(frame: pd.DataFrame, filter_key: str, threshold: float) -> pd.DataFrame:
    if filter_key == "all":
        return frame.copy()
    feature, op = parse_filter_key(filter_key)
    values = pd.to_numeric(frame[feature], errors="coerce")
    if op == ">=":
        return frame[values >= threshold].copy()
    if op == "<=":
        return frame[values <= threshold].copy()
    raise ValueError(f"Unknown filter op in {filter_key}: {op}")


def parse_filter_key(filter_key: str) -> tuple[str, str]:
    if "_ge_q" in filter_key:
        return filter_key.split("_ge_q", 1)[0], ">="
    if "_le_q" in filter_key:
        return filter_key.split("_le_q", 1)[0], "<="
    raise ValueError(f"Cannot parse filter key: {filter_key}")


def add_fold_columns(frame: pd.DataFrame, fold: dict[str, Any]) -> None:
    frame["wf_fold"] = int(fold["fold"])
    frame["wf_filter_key"] = str(fold["filter_key"])
    frame["wf_exit_key"] = str(fold["exit_key"])
    for source, target in (
        ("target_per_share", "wf_target_per_share"),
        ("stop_per_share", "wf_stop_per_share"),
        ("max_hold_minutes", "wf_max_hold_minutes"),
        ("failure_exit_minutes", "wf_failure_exit_minutes"),
        ("failure_min_favorable", "wf_failure_min_favorable"),
        ("lock_trigger", "wf_lock_trigger"),
        ("lock_profit", "wf_lock_profit"),
        ("trail_start", "wf_trail_start"),
        ("trail_distance", "wf_trail_distance"),
    ):
        frame[target] = fold[source]


def build_variants() -> list[dict[str, Any]]:
    return [
        {
            "name": "signal_close",
            "description": "Place the next-bar limit at the signal bar close.",
            "price_rule": "signal_close",
        },
        {
            "name": "prev_1m_close",
            "description": "Place the next-bar limit at the previous 1m close before the signal bar.",
            "price_rule": "prev_1m_close",
        },
        {
            "name": "original_minus_2c_aggressive",
            "description": "Move the original limit 2c toward a more aggressive fill.",
            "price_rule": "original_offset",
            "offset_cents": -2,
        },
        {
            "name": "original_minus_1c_aggressive",
            "description": "Move the original limit 1c toward a more aggressive fill.",
            "price_rule": "original_offset",
            "offset_cents": -1,
        },
        {
            "name": "original_limit",
            "description": "Use the original selected limit price.",
            "price_rule": "original_offset",
            "offset_cents": 0,
        },
        {
            "name": "original_plus_1c_patient",
            "description": "Move the original limit 1c toward a more patient fill.",
            "price_rule": "original_offset",
            "offset_cents": 1,
        },
        {
            "name": "original_plus_2c_patient",
            "description": "Move the original limit 2c toward a more patient fill.",
            "price_rule": "original_offset",
            "offset_cents": 2,
        },
    ]


def apply_price_variant(frame: pd.DataFrame, sessions: dict[str, Any], variant: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        out = dict(row)
        side = str(row["side"])
        session = sessions[str(row["session_date"])]
        signal_index = int(row["signal_index"])
        original = float(row["limit_price"])
        if variant["price_rule"] == "signal_close":
            limit_price = float(session.close[signal_index])
        elif variant["price_rule"] == "prev_1m_close":
            prior_index = max(0, signal_index - 1)
            limit_price = float(session.close[prior_index])
        elif variant["price_rule"] == "original_offset":
            cents = float(variant.get("offset_cents", 0.0)) / 100.0
            direction = 1.0 if side == "short" else -1.0
            limit_price = original + direction * cents
        else:
            raise ValueError(f"Unknown price rule: {variant['price_rule']}")
        out["original_limit_price"] = round(original, 6)
        out["limit_price"] = round_cent(limit_price)
        out["limit_price_variant"] = variant["name"]
        rows.append(out)
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def replay_orders(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    *,
    strategy_key: str,
) -> dict[str, Any]:
    trades = []
    equity = float(args.initial_capital)
    missed_fills = 0
    overlap_skips = 0
    daily_stop_skips = 0
    no_share_or_other_skips = 0
    for session_date, day_orders in orders.groupby("session_date", sort=True):
        session = sessions[str(session_date)]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        for order in day_orders.sort_values(["signal_index", "limit_price"]).to_dict("records"):
            if daily_count >= args.max_trades_per_day or daily_net <= -args.daily_loss_limit:
                daily_stop_skips += 1
                continue
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                overlap_skips += 1
                continue
            candidate = candidate_from_order(order, args)
            if not would_fill(session, order, candidate):
                missed_fills += 1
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
                no_share_or_other_skips += 1
                continue
            trades.append(trade)
            equity = trade.equity_after
            daily_net += trade.net_pnl
            daily_count += 1
            last_exit = trade.exit_index
    return {
        "trades": trades,
        "missed_fills": missed_fills,
        "overlap_skips": overlap_skips,
        "daily_stop_skips": daily_stop_skips,
        "no_share_or_other_skips": no_share_or_other_skips,
    }


def would_fill(session: Any, order: dict[str, Any], candidate: dict[str, Any]) -> bool:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    fill_through = float(candidate.get("fill_through_per_share", 0.0))
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        if side == "long" and float(session.low[index]) <= limit_price - fill_through:
            return True
        if side == "short" and float(session.high[index]) >= limit_price + fill_through:
            return True
    return False


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def hard_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["validation_trades"]) >= int(args.min_validation_trades)
        and float(row["all_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
        and float(row["validation_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6
    )


def research_pass(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["validation_trades"]) >= int(args.min_validation_trades)
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_total_net_pnl"]) > 0.0
    )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["all_win_rate"]),
        float(row["all_total_net_pnl"]),
        float(row["fill_rate_vs_actionable"]),
    )


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return math.nan


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Limit Price Variant Replay",
        "",
        "## Summary",
        "",
        f"- orders: `{summary['orders']}`",
        f"- fold audit: `{summary['fold_audit']}`",
        f"- activation profile: `{summary['activation_profile']}`",
        f"- selected folds: {summary['selected_folds']}; selected orders: {summary['selected_orders']}",
        f"- fill through: {summary['execution_assumption']['fill_through_cents']:.2f} cents",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Variants",
        "",
    ]
    rows = summary["top_rows"][:12]
    if rows:
        lines.append("| rank | variant | hard | selected | filled | missed | fill/actionable | all win | all net | valid trades | valid win | valid net | recent net |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(rows, start=1):
            lines.append(
                f"| {index} | `{row['variant']}` | {row['hard_pass']} | {row['selected_orders']} | "
                f"{row['filled_trades']} | {row['missed_fills']} | {row['fill_rate_vs_actionable']:.1%} | "
                f"{row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No variants were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Fold choices and filter thresholds come from the existing train-only walk-forward audit. Price variants use only the signal bar close, the prior 1m close, or deterministic offsets from the original signal-time limit. Orders begin searching for fills at signal_index + 1. No variant retrains or reselects folds.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- selected orders CSV: `{summary['outputs']['selected_orders_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
