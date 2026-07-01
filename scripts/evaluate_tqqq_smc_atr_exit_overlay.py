from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import date, timedelta
from itertools import product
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

from mine_tqqq_scalps import Trade, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from walkforward_limit_path_selector import simulate_limit_path_trade  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_snapback_smc_mae_bridge_refine_20260629_v1"
    / "multiobjective_top_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_smc_atr_exit_overlay_20260629_v1"
DEFAULT_VALIDATION_SPLITS = "2025-09-29,2025-10-27,2025-12-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay the fixed TQQQ SMC snapback order stream with signal-time ATR "
            "target/stop overlays. This is an exit overlay only; entries and selected "
            "orders are not retrained."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--fallback-fill-through-cents", type=float, default=1.0)
    parser.add_argument(
        "--override-fill-through-cents",
        type=float,
        default=-1.0,
        help="If >= 0, force this fill-through cents value even when orders carry ml_fill_through_cents.",
    )
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fixed-target-per-share", type=float, default=0.60)
    parser.add_argument("--fixed-stop-per-share", type=float, default=0.35)
    parser.add_argument("--max-hold-minutes", type=int, default=8)
    parser.add_argument("--atr-windows", default="10,14,20,30")
    parser.add_argument("--atr-lag-bars", type=int, default=0)
    parser.add_argument("--target-atr-mults", default="2.50,2.75,3.00,3.25,3.50,3.75")
    parser.add_argument("--stop-atr-mults", default="1.50,1.75,2.00,2.25")
    parser.add_argument("--target-pcts", default="0.008,0.009,0.010,0.011,0.012,0.014")
    parser.add_argument("--stop-pcts", default="0.0045,0.0055,0.0060,0.0065,0.0075")
    parser.add_argument("--price-scale-gammas", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--price-anchor", type=float, default=60.0)
    parser.add_argument("--target-min", type=float, default=0.40)
    parser.add_argument("--target-max", type=float, default=0.85)
    parser.add_argument("--stop-min", type=float, default=0.25)
    parser.add_argument("--stop-max", type=float, default=0.55)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--stress-adverse-cents", default="1,3,5,8")
    parser.add_argument(
        "--validation-split-date",
        default="",
        help="Primary YYYY-MM-DD split date. Defaults to project validation_split_date(data).",
    )
    parser.add_argument(
        "--validation-splits",
        default=DEFAULT_VALIDATION_SPLITS,
        help="Comma-separated split dates for split robustness diagnostics.",
    )
    parser.add_argument("--diagnostic-atr-window", type=int, default=14)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    primary_split = str(args.validation_split_date or "").strip() or validation_split_date(sessions)
    split_dates = unique_preserve([*parse_str_csv(args.validation_splits), primary_split])
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    stress_values = [value / 100.0 for value in parse_float_csv(args.stress_adverse_cents)]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_orders = load_orders(args.orders, sessions)
    source_orders = add_atr_columns(
        source_orders,
        sessions,
        windows=unique_preserve(parse_int_csv(args.atr_windows) + [int(args.diagnostic_atr_window)]),
        lag_bars=int(args.atr_lag_bars),
    )

    atr_diagnostics = build_atr_diagnostics(
        source_orders,
        window=int(args.diagnostic_atr_window),
        fixed_target=float(args.fixed_target_per_share),
        fixed_stop=float(args.fixed_stop_per_share),
    )
    atr_diagnostics_path = args.out_dir / "atr_fixed_bracket_diagnostics.csv"
    pd.DataFrame(atr_diagnostics).to_csv(atr_diagnostics_path, index=False)

    candidate_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    best_orders: pd.DataFrame | None = None
    best_trades: list[Trade] = []
    best_sort_key: tuple[Any, ...] | None = None

    configs = build_exit_configs(args)
    for index, config in enumerate(configs, start=1):
        if index == 1 or index % 16 == 0:
            print(f"replaying exit overlay {index}/{len(configs)} {config['config_key']}", flush=True)
        orders, overlay_audit = apply_exit_config(source_orders, config, args)
        trades, execution_audit = backtest_orders(orders, sessions, args, config["config_key"])

        primary = summarize_for_split(
            args=args,
            dates=dates,
            split_date=primary_split,
            recent_start=recent_start,
            orders=orders,
            trades=trades,
            stress_values=stress_values,
        )
        row = candidate_row(config, overlay_audit, execution_audit, primary, args)
        candidate_rows.append(row)

        for split_date in split_dates:
            split_summary = summarize_for_split(
                args=args,
                dates=dates,
                split_date=split_date,
                recent_start=recent_start,
                orders=orders,
                trades=trades,
                stress_values=stress_values,
            )
            split_rows.append(split_row(config, split_summary, args))

        sort_key = candidate_sort_key(row)
        if best_sort_key is None or sort_key > best_sort_key:
            best_sort_key = sort_key
            best_orders = orders
            best_trades = trades

    candidate_rows.sort(key=candidate_sort_key, reverse=True)
    split_rows.sort(key=lambda row: (row["config_rank_key"], row["split_date"]), reverse=True)

    candidates_path = args.out_dir / "atr_exit_overlay_candidates.csv"
    split_summary_path = args.out_dir / "atr_exit_overlay_split_summary.csv"
    best_orders_path = args.out_dir / "atr_exit_overlay_best_orders.csv"
    best_trades_path = args.out_dir / "atr_exit_overlay_best_trades.csv"
    summary_path = args.out_dir / "atr_exit_overlay_summary.json"
    report_path = args.out_dir / "atr_exit_overlay_report.md"

    write_rows(candidates_path, candidate_rows)
    write_rows(split_summary_path, split_rows)
    if best_orders is not None:
        best_orders.to_csv(best_orders_path, index=False)
    write_rows(best_trades_path, [asdict(trade) for trade in best_trades])

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": dates[0],
        "last_session": dates[-1],
        "primary_split_date": primary_split,
        "split_dates": split_dates,
        "recent_start": recent_start.isoformat(),
        "source_orders": int(len(source_orders)),
        "tested_configs": len(configs),
        "goal_passes": int(sum(bool(row["primary_goal_pass"]) for row in candidate_rows)),
        "top_candidates": candidate_rows[:12],
        "atr_diagnostics": atr_diagnostics,
        "outputs": {
            "candidates_csv": str(candidates_path),
            "split_summary_csv": str(split_summary_path),
            "best_orders_csv": str(best_orders_path),
            "best_trades_csv": str(best_trades_path),
            "atr_diagnostics_csv": str(atr_diagnostics_path),
            "summary_json": str(summary_path),
            "report": str(report_path),
        },
        "assumptions": {
            "overlay_only_no_retrain": True,
            "atr_source": "RTH rolling true range through signal bar only",
            "atr_lag_bars": int(args.atr_lag_bars),
            "fill_search_starts_after_signal_bar": True,
            "limit_entry_fill_through": "per order ml_fill_through_cents unless overridden",
            "position_sizing": "full notional integer shares constrained by daily loss stop",
            "commission_per_share_side": float(args.commission_per_share_side),
            "daily_loss_limit": float(args.daily_loss_limit),
            "max_trades_per_day": int(args.max_trades_per_day),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(write_report(summary, candidate_rows, split_rows), encoding="utf-8")
    print(json.dumps(to_native(summary), indent=2, ensure_ascii=False))
    return 0


def load_orders(path: Path, sessions: dict[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "session_date",
        "signal_index",
        "signal_time",
        "motif",
        "side",
        "limit_price",
        "entry_timeout_bars",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Orders CSV is missing required columns: {', '.join(missing)}")
    frame["session_date"] = frame["session_date"].astype(str)
    frame["signal_index"] = pd.to_numeric(frame["signal_index"], errors="raise").astype(int)
    frame["limit_price"] = pd.to_numeric(frame["limit_price"], errors="raise")
    frame = frame[frame["session_date"].isin(set(sessions))].copy()
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def add_atr_columns(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    *,
    windows: list[int],
    lag_bars: int,
) -> pd.DataFrame:
    out = orders.copy()
    for window in windows:
        values: list[float] = []
        for row in out.itertuples(index=False):
            session = sessions.get(str(row.session_date))
            index = int(row.signal_index) - int(lag_bars)
            value = float("nan")
            if session is not None and window in session.atr and 0 <= index < len(session):
                value = float(session.atr[window][index])
            values.append(value)
        out[f"signal_atr_{window}"] = values
    return out


def build_atr_diagnostics(
    orders: pd.DataFrame,
    *,
    window: int,
    fixed_target: float,
    fixed_stop: float,
) -> list[dict[str, Any]]:
    column = f"signal_atr_{window}"
    if column not in orders:
        return []
    atr = pd.to_numeric(orders[column], errors="coerce")
    valid = atr[(atr > 0) & atr.map(math.isfinite)]
    if valid.empty:
        return [{"atr_window": window, "orders_with_valid_atr": 0}]
    return [
        {
            "atr_window": window,
            "orders": int(len(orders)),
            "orders_with_valid_atr": int(len(valid)),
            "atr_mean": round(float(valid.mean()), 6),
            "atr_p10": round(float(valid.quantile(0.10)), 6),
            "atr_p25": round(float(valid.quantile(0.25)), 6),
            "atr_p50": round(float(valid.quantile(0.50)), 6),
            "atr_p75": round(float(valid.quantile(0.75)), 6),
            "atr_p90": round(float(valid.quantile(0.90)), 6),
            "fixed_target_atr_mult_mean": round(float((fixed_target / valid).mean()), 6),
            "fixed_target_atr_mult_p50": round(float((fixed_target / valid).quantile(0.50)), 6),
            "fixed_stop_atr_mult_mean": round(float((fixed_stop / valid).mean()), 6),
            "fixed_stop_atr_mult_p50": round(float((fixed_stop / valid).quantile(0.50)), 6),
        }
    ]


def build_exit_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        {
            "config_type": "fixed_baseline",
            "config_key": (
                f"fixed_t{float(args.fixed_target_per_share):.2f}_"
                f"s{float(args.fixed_stop_per_share):.2f}_h{int(args.max_hold_minutes)}"
            ),
            "atr_window": 0,
            "target_atr_mult": 0.0,
            "stop_atr_mult": 0.0,
            "target_pct": 0.0,
            "stop_pct": 0.0,
            "price_scale_gamma": 0.0,
            "price_anchor": float(args.price_anchor),
            "clip_enabled": False,
        }
    ]
    for window, target_mult, stop_mult in product(
        parse_int_csv(args.atr_windows),
        parse_float_csv(args.target_atr_mults),
        parse_float_csv(args.stop_atr_mults),
    ):
        configs.append(
            {
                "config_type": "atr_overlay",
                "config_key": (
                    f"atr{window}_tm{target_mult:.2f}_sm{stop_mult:.2f}_"
                    f"tclip{float(args.target_min):.2f}-{float(args.target_max):.2f}_"
                    f"sclip{float(args.stop_min):.2f}-{float(args.stop_max):.2f}_h{int(args.max_hold_minutes)}"
                ),
                "atr_window": int(window),
                "target_atr_mult": float(target_mult),
                "stop_atr_mult": float(stop_mult),
                "target_pct": 0.0,
                "stop_pct": 0.0,
                "price_scale_gamma": 0.0,
                "price_anchor": float(args.price_anchor),
                "clip_enabled": True,
            }
        )
    for target_pct, stop_pct in product(parse_float_csv(args.target_pcts), parse_float_csv(args.stop_pcts)):
        for clip_enabled in (False, True):
            clip_label = "_clip" if clip_enabled else ""
            configs.append(
                {
                    "config_type": "fixed_pct_clip" if clip_enabled else "fixed_pct",
                    "config_key": (
                        f"pct{clip_label}_tp{target_pct:.4f}_sp{stop_pct:.4f}_"
                        f"h{int(args.max_hold_minutes)}"
                    ),
                    "atr_window": 0,
                    "target_atr_mult": 0.0,
                    "stop_atr_mult": 0.0,
                    "target_pct": float(target_pct),
                    "stop_pct": float(stop_pct),
                    "price_scale_gamma": 0.0,
                    "price_anchor": float(args.price_anchor),
                    "clip_enabled": bool(clip_enabled),
                }
            )
    for gamma in parse_float_csv(args.price_scale_gammas):
        for clip_enabled in (False, True):
            clip_label = "_clip" if clip_enabled else ""
            configs.append(
                {
                    "config_type": "price_scaled_clip" if clip_enabled else "price_scaled",
                    "config_key": (
                        f"price{clip_label}_gamma{gamma:.2f}_anchor{float(args.price_anchor):.0f}_"
                        f"h{int(args.max_hold_minutes)}"
                    ),
                    "atr_window": 0,
                    "target_atr_mult": 0.0,
                    "stop_atr_mult": 0.0,
                    "target_pct": 0.0,
                    "stop_pct": 0.0,
                    "price_scale_gamma": float(gamma),
                    "price_anchor": float(args.price_anchor),
                    "clip_enabled": bool(clip_enabled),
                }
            )
    return configs


def apply_exit_config(
    source_orders: pd.DataFrame,
    config: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    orders = source_orders.copy()
    if config["config_type"] == "fixed_baseline":
        orders["signal_atr_used"] = float("nan")
        orders["wf_target_per_share"] = round_cent(float(args.fixed_target_per_share))
        orders["wf_stop_per_share"] = round_cent(float(args.fixed_stop_per_share))
    elif config["config_type"] == "atr_overlay":
        atr_column = f"signal_atr_{int(config['atr_window'])}"
        atr = pd.to_numeric(orders[atr_column], errors="coerce")
        valid = (atr > 0) & atr.map(math.isfinite)
        orders = orders[valid].copy()
        atr = pd.to_numeric(orders[atr_column], errors="coerce")
        target = (atr * float(config["target_atr_mult"])).clip(
            lower=float(args.target_min),
            upper=float(args.target_max),
        )
        stop = (atr * float(config["stop_atr_mult"])).clip(
            lower=float(args.stop_min),
            upper=float(args.stop_max),
        )
        orders["signal_atr_used"] = atr
        orders["wf_target_per_share"] = target.map(round_cent)
        orders["wf_stop_per_share"] = stop.map(round_cent)
    elif config["config_type"] in {"fixed_pct", "fixed_pct_clip"}:
        limit_price = pd.to_numeric(orders["limit_price"], errors="coerce")
        valid = (limit_price > 0) & limit_price.map(math.isfinite)
        orders = orders[valid].copy()
        limit_price = pd.to_numeric(orders["limit_price"], errors="coerce")
        target = limit_price * float(config["target_pct"])
        stop = limit_price * float(config["stop_pct"])
        if bool(config["clip_enabled"]):
            target = target.clip(lower=float(args.target_min), upper=float(args.target_max))
            stop = stop.clip(lower=float(args.stop_min), upper=float(args.stop_max))
        orders["signal_atr_used"] = float("nan")
        orders["wf_target_per_share"] = target.map(round_cent)
        orders["wf_stop_per_share"] = stop.map(round_cent)
    elif config["config_type"] in {"price_scaled", "price_scaled_clip"}:
        limit_price = pd.to_numeric(orders["limit_price"], errors="coerce")
        valid = (limit_price > 0) & limit_price.map(math.isfinite)
        orders = orders[valid].copy()
        limit_price = pd.to_numeric(orders["limit_price"], errors="coerce")
        scale = (limit_price / float(config["price_anchor"])).pow(float(config["price_scale_gamma"]))
        target = float(args.fixed_target_per_share) * scale
        stop = float(args.fixed_stop_per_share) * scale
        if bool(config["clip_enabled"]):
            target = target.clip(lower=float(args.target_min), upper=float(args.target_max))
            stop = stop.clip(lower=float(args.stop_min), upper=float(args.stop_max))
        orders["signal_atr_used"] = float("nan")
        orders["wf_target_per_share"] = target.map(round_cent)
        orders["wf_stop_per_share"] = stop.map(round_cent)
    else:
        raise ValueError(f"Unsupported config_type: {config['config_type']}")

    orders["wf_max_hold_minutes"] = int(args.max_hold_minutes)
    for column, default in (
        ("wf_failure_exit_minutes", 0),
        ("wf_failure_min_favorable", 0.0),
        ("wf_lock_trigger", 0.0),
        ("wf_lock_profit", 0.0),
        ("wf_trail_start", 0.0),
        ("wf_trail_distance", 0.0),
        ("position_scale", 1.0),
    ):
        if column not in orders:
            orders[column] = default
        else:
            orders[column] = pd.to_numeric(orders[column], errors="coerce").fillna(default)

    target_series = pd.to_numeric(orders["wf_target_per_share"], errors="coerce")
    stop_series = pd.to_numeric(orders["wf_stop_per_share"], errors="coerce")
    audit = {
        "input_source_orders": int(len(source_orders)),
        "overlay_orders": int(len(orders)),
        "dropped_missing_atr": int(len(source_orders) - len(orders)),
        "target_mean": round(float(target_series.mean()), 6) if len(orders) else 0.0,
        "target_p10": round(float(target_series.quantile(0.10)), 6) if len(orders) else 0.0,
        "target_p50": round(float(target_series.quantile(0.50)), 6) if len(orders) else 0.0,
        "target_p90": round(float(target_series.quantile(0.90)), 6) if len(orders) else 0.0,
        "stop_mean": round(float(stop_series.mean()), 6) if len(orders) else 0.0,
        "stop_p10": round(float(stop_series.quantile(0.10)), 6) if len(orders) else 0.0,
        "stop_p50": round(float(stop_series.quantile(0.50)), 6) if len(orders) else 0.0,
        "stop_p90": round(float(stop_series.quantile(0.90)), 6) if len(orders) else 0.0,
    }
    return orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True), audit


def backtest_orders(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
    strategy_key: str,
) -> tuple[list[Trade], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in orders.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(key=lambda row: (int(row["signal_index"]), float(row["limit_price"])))

    trades: list[Trade] = []
    equity = float(args.initial_capital)
    audit = {
        "selected_orders": int(len(orders)),
        "selected_sessions": int(orders["session_date"].nunique()) if len(orders) else 0,
        "max_orders_per_session": int(orders.groupby("session_date").size().max()) if len(orders) else 0,
        "attempted_after_priority": 0,
        "missed_no_fill": 0,
        "filled_trades": 0,
        "blocked_overlap_orders": 0,
        "blocked_daily_loss_or_count_orders": 0,
        "daily_loss_stop_days": 0,
        "main_priority_sort": "session_date, signal_index, limit_price",
    }
    for session_date in sorted(grouped):
        if session_date not in sessions:
            continue
        session = sessions[session_date]
        daily_net = 0.0
        daily_count = 0
        last_exit = -1
        day_stopped = False
        rows = grouped[session_date]
        for order_index, order in enumerate(rows):
            if daily_count >= int(args.max_trades_per_day) or daily_net <= -float(args.daily_loss_limit):
                audit["blocked_daily_loss_or_count_orders"] += len(rows) - order_index
                day_stopped = True
                break
            signal_index = int(order["signal_index"])
            if signal_index <= last_exit:
                audit["blocked_overlap_orders"] += 1
                continue
            audit["attempted_after_priority"] += 1
            trade = simulate_limit_path_trade(
                session,
                order,
                candidate_from_order(order, args),
                equity_before=equity,
                daily_net=daily_net,
                strategy_key=strategy_key,
            )
            if trade is None:
                audit["missed_no_fill"] += 1
                continue
            trades.append(trade)
            equity = float(trade.equity_after)
            daily_net += float(trade.net_pnl)
            daily_count += 1
            last_exit = int(trade.exit_index)
            audit["filled_trades"] += 1
        if day_stopped:
            audit["daily_loss_stop_days"] += 1
    audit["ending_equity"] = round(equity, 6)
    return trades, audit


def candidate_from_order(order: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(order["wf_target_per_share"]),
        "stop_per_share": float(order["wf_stop_per_share"]),
        "max_hold_minutes": int(order["wf_max_hold_minutes"]),
        "failure_exit_minutes": int(order.get("wf_failure_exit_minutes", 0)),
        "failure_min_favorable": float(order.get("wf_failure_min_favorable", 0.0)),
        "lock_trigger": float(order.get("wf_lock_trigger", 0.0)),
        "lock_profit": float(order.get("wf_lock_profit", 0.0)),
        "trail_start": float(order.get("wf_trail_start", 0.0)),
        "trail_distance": float(order.get("wf_trail_distance", 0.0)),
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": fill_through_per_share(order, args),
    }


def fill_through_per_share(order: dict[str, Any], args: argparse.Namespace) -> float:
    if float(args.override_fill_through_cents) >= 0.0:
        return float(args.override_fill_through_cents) / 100.0
    value = order.get("ml_fill_through_cents", args.fallback_fill_through_cents)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(args.fallback_fill_through_cents)
    if not math.isfinite(parsed):
        parsed = float(args.fallback_fill_through_cents)
    return parsed / 100.0


def summarize_for_split(
    *,
    args: argparse.Namespace,
    dates: list[str],
    split_date: str,
    recent_start: date,
    orders: pd.DataFrame,
    trades: list[Trade],
    stress_values: list[float],
) -> dict[str, Any]:
    recent_start_str = recent_start.isoformat()
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    pre_validation_trades = [trade for trade in trades if trade.session_date < split_date]
    recent_trades = [trade for trade in trades if trade.session_date >= recent_start_str]
    daily_rows = daily_pnl_rows_for_split(trades, dates, args.initial_capital, split_date)
    monthly_rows = monthly_pnl_rows_for_split(trades, dates, args.initial_capital, split_date)
    validation_monthly = [row for row in monthly_rows if row["period"] == "validation"]
    validation_avg_monthly_net = (
        sum(float(row["net_pnl"]) for row in validation_monthly) / len(validation_monthly)
        if validation_monthly
        else 0.0
    )
    daily_validation = [row for row in daily_rows if row["period"] == "validation"]
    validation_worst_day = min((float(row["net_pnl"]) for row in daily_validation), default=0.0)
    monthly_target_net = float(args.initial_capital) * float(args.target_monthly_return_pct)

    summary = {
        "split_date": split_date,
        "orders": int(len(orders)),
        "selected_sessions": int(orders["session_date"].nunique()) if len(orders) else 0,
        "all": summarize(trades),
        "pre_validation": summarize(pre_validation_trades),
        "validation": summarize(validation_trades),
        "recent": summarize(recent_trades),
        "validation_avg_monthly_net_pnl": round(validation_avg_monthly_net, 6),
        "validation_avg_monthly_return_pct": round(
            validation_avg_monthly_net / float(args.initial_capital), 6
        ),
        "validation_worst_day": round(validation_worst_day, 6),
        "monthly_target_net": monthly_target_net,
        "daily_rows": daily_rows,
        "monthly_rows": monthly_rows,
    }
    for stress in stress_values:
        key = f"stress{int(round(stress * 100)):02d}c"
        summary[key] = {
            "all": summarize(stress_trades(trades, stress)),
            "validation": summarize(stress_trades(validation_trades, stress)),
            "recent": summarize(stress_trades(recent_trades, stress)),
        }
    summary["goal_pass"] = goal_pass(summary, args)
    return summary


def goal_pass(summary: dict[str, Any], args: argparse.Namespace) -> bool:
    validation = summary["validation"]
    stress01 = summary.get("stress01c", {}).get("validation", {})
    return (
        int(validation["trades"]) >= int(args.min_validation_trades)
        and float(validation["win_rate"]) >= float(args.target_win_rate)
        and float(summary["validation_avg_monthly_net_pnl"]) >= float(summary["monthly_target_net"])
        and float(summary["validation_worst_day"]) >= -float(args.daily_loss_limit)
        and float(summary["recent"]["total_net_pnl"]) > 0.0
        and float(stress01.get("total_net_pnl", 0.0)) > 0.0
    )


def candidate_row(
    config: dict[str, Any],
    overlay_audit: dict[str, Any],
    execution_audit: dict[str, Any],
    summary: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    validation = summary["validation"]
    recent = summary["recent"]
    stress = {
        key: summary[key]["validation"]["total_net_pnl"]
        for key in sorted(summary)
        if key.startswith("stress") and key.endswith("c")
    }
    row = {
        "config_key": config["config_key"],
        "config_type": config["config_type"],
        "atr_window": int(config["atr_window"]),
        "target_atr_mult": float(config["target_atr_mult"]),
        "stop_atr_mult": float(config["stop_atr_mult"]),
        "target_pct": float(config.get("target_pct", 0.0)),
        "stop_pct": float(config.get("stop_pct", 0.0)),
        "price_scale_gamma": float(config.get("price_scale_gamma", 0.0)),
        "price_anchor": float(config.get("price_anchor", 0.0)),
        "clip_enabled": bool(config.get("clip_enabled", False)),
        "primary_split_date": summary["split_date"],
        "primary_goal_pass": bool(summary["goal_pass"]),
        "primary_validation_trades": int(validation["trades"]),
        "primary_validation_win_rate": round(float(validation["win_rate"]), 6),
        "primary_validation_net_pnl": round(float(validation["total_net_pnl"]), 6),
        "primary_validation_avg_monthly_net_pnl": round(float(summary["validation_avg_monthly_net_pnl"]), 6),
        "primary_validation_worst_day": round(float(summary["validation_worst_day"]), 6),
        "primary_validation_max_drawdown": round(float(validation["max_drawdown"]), 6),
        "primary_validation_profit_factor": round(float(validation["profit_factor"]), 6),
        "recent_trades": int(recent["trades"]),
        "recent_win_rate": round(float(recent["win_rate"]), 6),
        "recent_net_pnl": round(float(recent["total_net_pnl"]), 6),
        "all_trades": int(summary["all"]["trades"]),
        "all_net_pnl": round(float(summary["all"]["total_net_pnl"]), 6),
        "all_win_rate": round(float(summary["all"]["win_rate"]), 6),
        "fill_through_cents": (
            float(args.override_fill_through_cents)
            if float(args.override_fill_through_cents) >= 0.0
            else "per_order"
        ),
        **overlay_audit,
        **{f"execution_{key}": value for key, value in execution_audit.items()},
    }
    for key, value in stress.items():
        row[f"primary_{key}_validation_net_pnl"] = round(float(value), 6)
    row["config_rank_key"] = repr(candidate_sort_key(row))
    return row


def split_row(config: dict[str, Any], summary: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    validation = summary["validation"]
    recent = summary["recent"]
    out = {
        "config_key": config["config_key"],
        "config_type": config["config_type"],
        "atr_window": int(config["atr_window"]),
        "target_atr_mult": float(config["target_atr_mult"]),
        "stop_atr_mult": float(config["stop_atr_mult"]),
        "target_pct": float(config.get("target_pct", 0.0)),
        "stop_pct": float(config.get("stop_pct", 0.0)),
        "price_scale_gamma": float(config.get("price_scale_gamma", 0.0)),
        "price_anchor": float(config.get("price_anchor", 0.0)),
        "clip_enabled": bool(config.get("clip_enabled", False)),
        "split_date": summary["split_date"],
        "goal_pass": bool(summary["goal_pass"]),
        "validation_trades": int(validation["trades"]),
        "validation_win_rate": round(float(validation["win_rate"]), 6),
        "validation_net_pnl": round(float(validation["total_net_pnl"]), 6),
        "validation_avg_monthly_net_pnl": round(float(summary["validation_avg_monthly_net_pnl"]), 6),
        "validation_worst_day": round(float(summary["validation_worst_day"]), 6),
        "validation_max_drawdown": round(float(validation["max_drawdown"]), 6),
        "recent_net_pnl": round(float(recent["total_net_pnl"]), 6),
        "recent_trades": int(recent["trades"]),
    }
    for key in sorted(summary):
        if key.startswith("stress") and key.endswith("c"):
            out[f"{key}_validation_net_pnl"] = round(
                float(summary[key]["validation"]["total_net_pnl"]), 6
            )
    out["config_rank_key"] = repr(candidate_sort_key(candidate_row(config, {}, {}, summary, args)))
    return out


def candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("primary_goal_pass", False)),
        int(row.get("primary_validation_trades", 0)) >= 50,
        float(row.get("primary_validation_win_rate", 0.0)) >= 0.60,
        float(row.get("primary_validation_avg_monthly_net_pnl", 0.0)),
        float(row.get("primary_stress01c_validation_net_pnl", 0.0)),
        float(row.get("recent_net_pnl", 0.0)),
        -abs(float(row.get("primary_validation_win_rate", 0.0)) - 0.62),
        -abs(float(row.get("primary_validation_trades", 0.0)) - 80.0),
        float(row.get("primary_validation_net_pnl", 0.0)),
        float(row.get("primary_validation_max_drawdown", 0.0)),
    )


def stress_trades(trades: list[Trade], adverse_per_share: float) -> list[Trade]:
    out: list[Trade] = []
    for trade in trades:
        net_per_share = float(trade.net_per_share) - float(adverse_per_share)
        net_pnl = net_per_share * int(trade.shares)
        out.append(
            replace(
                trade,
                net_per_share=round(net_per_share, 6),
                net_pnl=round(net_pnl, 6),
                equity_after=round(float(trade.equity_before) + net_pnl, 6),
            )
        )
    return out


def daily_pnl_rows_for_split(
    trades: list[Trade],
    dates: list[str],
    initial_capital: float,
    split_date: str,
) -> list[dict[str, Any]]:
    by_day: dict[str, list[Trade]] = defaultdict(list)
    for trade in trades:
        by_day[trade.session_date].append(trade)
    recent_start = (date.fromisoformat(max(dates)) - timedelta(days=30)).isoformat()
    rows: list[dict[str, Any]] = []
    equity = float(initial_capital)
    peak = equity
    for session_date in dates:
        day_trades = by_day.get(session_date, [])
        net = sum(float(trade.net_pnl) for trade in day_trades)
        equity += net
        peak = max(peak, equity)
        if session_date >= split_date:
            period = "validation"
        elif session_date >= recent_start:
            period = "recent"
        else:
            period = "pre_validation"
        rows.append(
            {
                "session_date": session_date,
                "month": session_date[:7],
                "period": period,
                "trades": len(day_trades),
                "net_pnl": round(net, 6),
                "return_pct_initial": round(net / float(initial_capital), 6),
                "equity_after": round(equity, 6),
                "drawdown": round(equity - peak, 6),
            }
        )
    return rows


def monthly_pnl_rows_for_split(
    trades: list[Trade],
    dates: list[str],
    initial_capital: float,
    split_date: str,
) -> list[dict[str, Any]]:
    daily = pd.DataFrame(daily_pnl_rows_for_split(trades, dates, initial_capital, split_date))
    if daily.empty:
        return []
    monthly = (
        daily.groupby("month", as_index=False)
        .agg(
            start_date=("session_date", "min"),
            end_date=("session_date", "max"),
            trading_days=("session_date", "count"),
            active_days=("trades", lambda value: int((value > 0).sum())),
            trades=("trades", "sum"),
            net_pnl=("net_pnl", "sum"),
            worst_day=("net_pnl", "min"),
        )
        .sort_values("month")
    )
    rows: list[dict[str, Any]] = []
    monthly_target = float(initial_capital) * 0.01
    for row in monthly.to_dict("records"):
        period = "validation" if str(row["end_date"]) >= split_date else "pre_validation"
        net = float(row["net_pnl"])
        rows.append(
            {
                "month": str(row["month"]),
                "period": period,
                "start_date": str(row["start_date"]),
                "end_date": str(row["end_date"]),
                "trading_days": int(row["trading_days"]),
                "active_days": int(row["active_days"]),
                "trades": int(row["trades"]),
                "net_pnl": round(net, 6),
                "return_pct_initial": round(net / float(initial_capital), 6),
                "worst_day": round(float(row["worst_day"]), 6),
                "pass_1pct_month": bool(net >= monthly_target),
            }
        )
    return rows


def write_report(
    summary: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    split_rows: list[dict[str, Any]],
) -> str:
    top = candidate_rows[:10]
    top_key = top[0]["config_key"] if top else ""
    top_split_rows = [row for row in split_rows if row["config_key"] == top_key]
    lines = [
        "# TQQQ SMC Exit Overlay",
        "",
        "## Scope",
        "",
        "- Instrument: TQQQ long-only fixed SMC snapback order stream.",
        "- This run changes only target/stop distances; it does not retrain entry models.",
        "- ATR overlays use RTH rolling true range through the signal bar.",
        "- Price/pct overlays use the submitted limit price, which is known at order time.",
        "",
        "## Data",
        "",
        f"- data: `{summary['data']}`",
        f"- orders: `{summary['orders']}`",
        f"- sessions: {summary['first_session']} -> {summary['last_session']}",
        f"- primary split: {summary['primary_split_date']}",
        f"- source orders: {summary['source_orders']}",
        f"- tested configs: {summary['tested_configs']}",
        f"- goal passes: {summary['goal_passes']}",
        "",
        "## ATR Diagnostics",
        "",
    ]
    if summary["atr_diagnostics"]:
        diag = summary["atr_diagnostics"][0]
        lines.extend(
            [
                f"- ATR window: {diag.get('atr_window')}",
                f"- valid ATR orders: {diag.get('orders_with_valid_atr')}/{diag.get('orders')}",
                f"- ATR p50: `${float(diag.get('atr_p50', 0.0)):.4f}`",
                f"- fixed `$0.60` target median ATR multiple: {float(diag.get('fixed_target_atr_mult_p50', 0.0)):.2f}x",
                f"- fixed `$0.35` stop median ATR multiple: {float(diag.get('fixed_stop_atr_mult_p50', 0.0)):.2f}x",
                "",
            ]
        )
    lines.extend(
        [
            "## Top Candidates",
            "",
            "| Rank | Config | Pass | Val Trades | Win | Val Net | Avg Month | Recent | Stress1c | Target p50 | Stop p50 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, row in enumerate(top, start=1):
        lines.append(
            f"| {rank} | `{row['config_key']}` | {row['primary_goal_pass']} | "
            f"{row['primary_validation_trades']} | {float(row['primary_validation_win_rate']):.1%} | "
            f"${float(row['primary_validation_net_pnl']):,.2f} | "
            f"${float(row['primary_validation_avg_monthly_net_pnl']):,.2f} | "
            f"${float(row['recent_net_pnl']):,.2f} | "
            f"${float(row.get('primary_stress01c_validation_net_pnl', 0.0)):,.2f} | "
            f"${float(row.get('target_p50', 0.0)):.2f} | ${float(row.get('stop_p50', 0.0)):.2f} |"
        )
    lines.extend(["", "## Best Split Robustness", ""])
    lines.extend(
        [
            "| Split | Pass | Val Trades | Win | Val Net | Avg Month | Recent | Stress1c |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(top_split_rows, key=lambda item: item["split_date"]):
        lines.append(
            f"| {row['split_date']} | {row['goal_pass']} | {row['validation_trades']} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_net_pnl']):,.2f} | "
            f"${float(row['validation_avg_monthly_net_pnl']):,.2f} | "
            f"${float(row['recent_net_pnl']):,.2f} | "
            f"${float(row.get('stress01c_validation_net_pnl', 0.0)):,.2f} |"
        )
    lines.extend(["", "## Outputs", ""])
    for label, path in summary["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    lines.append("")
    return "\n".join(lines)


def round_cent(value: float) -> float:
    return round(float(value) + 1e-9, 2)


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_str_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def unique_preserve(values: list[Any]) -> list[Any]:
    out: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
