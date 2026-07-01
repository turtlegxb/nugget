from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/scalp_prior_level_breakdown_short_prevlow12_depth2_daily65/mnq_prior_level_sweep_top_trades.csv"
)
DEFAULT_CANDLES = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_intratrade_overlays"
POINT_VALUE = 2.0
ROUND_TRIP_COMMISSION = 5.3
SPLIT_AT = "2026-01-01"


@dataclass(frozen=True)
class IntratradeOverlay:
    name: str
    breakeven_trigger_points: float = 0.0
    lock_points: float = 0.0
    trail_trigger_points: float = 0.0
    trail_distance_points: float = 0.0
    time_cut_minutes: int = 0
    time_cut_min_progress_points: float = -999999.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay emitted scalp trades with intratrade management overlays."
    )
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--candles", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--label", default="mnq_intratrade")
    parser.add_argument("--scenario", action="append", help="Scenario(s) to evaluate. Defaults to all.")
    parser.add_argument("--split-date", default=SPLIT_AT)
    parser.add_argument("--window-days", type=int, default=30)
    parser.add_argument(
        "--max-hold-minutes",
        type=int,
        default=0,
        help="Override max hold. Defaults to parsing hold= from the trade file name/filter key, then max observed hold.",
    )
    parser.add_argument("--exit-slippage-points", type=float, default=0.25)
    parser.add_argument("--allow-same-bar-exit", action="store_true")
    parser.add_argument("--no-stop-gap-to-open", action="store_true")
    args = parser.parse_args(argv)

    trades = load_trades(args.trades)
    if args.scenario:
        trades = trades[trades["scenario"].isin(args.scenario)].copy()
    if trades.empty:
        raise ValueError("No trades left after scenario filtering.")

    candles = load_candles(args.candles)
    max_hold = args.max_hold_minutes or infer_max_hold_minutes(args.trades, trades)
    recent_start = (candles["timestamp"].max().to_pydatetime() - timedelta(days=args.window_days)).date()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overlays = build_overlays()
    rows, replayed = evaluate_overlays(
        trades,
        candles,
        overlays,
        max_hold_minutes=max_hold,
        split_date=args.split_date,
        recent_start=recent_start,
        exit_slippage_points=args.exit_slippage_points,
        no_same_bar_exit=not args.allow_same_bar_exit,
        stop_gap_to_open=not args.no_stop_gap_to_open,
    )
    add_baseline_deltas(rows)
    rows.sort(key=sort_key, reverse=True)

    metrics_path = args.out_dir / f"{args.label}_intratrade_overlay_metrics.csv"
    trades_path = args.out_dir / f"{args.label}_intratrade_overlay_trades.csv"
    report_path = args.out_dir / f"{args.label}_intratrade_overlay_report.md"
    summary_path = args.out_dir / f"{args.label}_intratrade_overlay_summary.json"

    write_rows(metrics_path, rows)
    write_replayed_trades(trades_path, replayed)
    summary = {
        "trades": str(args.trades),
        "candles": str(args.candles),
        "data_end": candles["timestamp"].max().isoformat(),
        "recent_start": recent_start.isoformat(),
        "split_date": args.split_date,
        "max_hold_minutes": max_hold,
        "exit_slippage_points": args.exit_slippage_points,
        "no_same_bar_exit": not args.allow_same_bar_exit,
        "stop_gap_to_open": not args.no_stop_gap_to_open,
        "scenarios": sorted(trades["scenario"].dropna().unique().tolist()),
        "overlays": [asdict(overlay) for overlay in overlays],
        "metrics": str(metrics_path),
        "replayed_trades": str(trades_path),
        "report": str(report_path),
        "top_rows": rows[:20],
    }
    summary_path.write_text(json.dumps(to_jsonable(summary), indent=2, sort_keys=True) + "\n")
    write_report(report_path, summary, rows)
    print(json.dumps(to_jsonable(summary), indent=2, sort_keys=True))
    return 0


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["entry_time", "exit_time"])
    required = {
        "scenario",
        "session_date",
        "entry_time",
        "exit_time",
        "side",
        "entry",
        "stop",
        "target",
        "net_pnl",
        "outcome",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    frame = frame.copy()
    frame["session_date"] = frame["session_date"].astype(str)
    for column in ("entry", "stop", "target", "net_pnl"):
        frame[column] = frame[column].astype(float)
    return frame.sort_values(["scenario", "session_date", "entry_time", "exit_time"]).reset_index(drop=True)


def load_candles(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column].astype(float)
    return frame


def infer_max_hold_minutes(trades_path: Path, trades: pd.DataFrame) -> int:
    match = re.search(r"_([0-9]+)_([0-9]+)_([0-9]+)_", trades_path.name)
    if match:
        return int(match.group(3))
    match = re.search(r"hold=([0-9]+)", trades_path.name)
    if match:
        return int(match.group(1))
    if "hold_minutes" in trades.columns and not trades["hold_minutes"].empty:
        return max(1, int(trades["hold_minutes"].max()))
    return 5


def build_overlays() -> list[IntratradeOverlay]:
    return [
        IntratradeOverlay("no_overlay"),
        IntratradeOverlay("breakeven_12_lock0", breakeven_trigger_points=12.0, lock_points=0.0),
        IntratradeOverlay("breakeven_16_lock0", breakeven_trigger_points=16.0, lock_points=0.0),
        IntratradeOverlay("lock_16_4", breakeven_trigger_points=16.0, lock_points=4.0),
        IntratradeOverlay("lock_20_8", breakeven_trigger_points=20.0, lock_points=8.0),
        IntratradeOverlay("trail_16_8_lock0", trail_trigger_points=16.0, trail_distance_points=8.0),
        IntratradeOverlay("trail_20_12_lock4", trail_trigger_points=20.0, trail_distance_points=12.0, lock_points=4.0),
        IntratradeOverlay("timecut_2m_flat", time_cut_minutes=2, time_cut_min_progress_points=0.0),
        IntratradeOverlay("timecut_2m_plus4", time_cut_minutes=2, time_cut_min_progress_points=4.0),
        IntratradeOverlay("timecut_3m_flat", time_cut_minutes=3, time_cut_min_progress_points=0.0),
        IntratradeOverlay("be12_timecut2_flat", breakeven_trigger_points=12.0, time_cut_minutes=2, time_cut_min_progress_points=0.0),
        IntratradeOverlay("lock16_timecut2_flat", breakeven_trigger_points=16.0, lock_points=4.0, time_cut_minutes=2, time_cut_min_progress_points=0.0),
    ]


def evaluate_overlays(
    trades: pd.DataFrame,
    candles: pd.DataFrame,
    overlays: list[IntratradeOverlay],
    *,
    max_hold_minutes: int,
    split_date: str,
    recent_start: date,
    exit_slippage_points: float,
    no_same_bar_exit: bool,
    stop_gap_to_open: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candle_by_timestamp = {row.timestamp: row for row in candles.itertuples(index=True)}
    rows: list[dict[str, Any]] = []
    replayed_rows: list[dict[str, Any]] = []
    for scenario, scenario_trades in trades.groupby("scenario", sort=True):
        scenario_trades = scenario_trades.sort_values(["session_date", "entry_time", "exit_time"])
        for overlay in overlays:
            replayed = [
                replay_trade(
                    trade,
                    candles,
                    candle_by_timestamp,
                    overlay,
                    max_hold_minutes=max_hold_minutes,
                    exit_slippage_points=exit_slippage_points,
                    no_same_bar_exit=no_same_bar_exit,
                    stop_gap_to_open=stop_gap_to_open,
                )
                for trade in scenario_trades.to_dict("records")
            ]
            replayed = [row for row in replayed if row is not None]
            replayed_frame = pd.DataFrame(replayed)
            row: dict[str, Any] = {
                "scenario": scenario,
                "overlay": overlay.name,
                **asdict(overlay),
                "source_trades": int(len(scenario_trades)),
                "replayed_trades": int(len(replayed_frame)),
                "missing_trades": int(len(scenario_trades) - len(replayed_frame)),
            }
            prefix_metrics(row, "all", summarize(replayed_frame))
            prefix_metrics(row, "validation", summarize(replayed_frame[replayed_frame["session_date"] >= split_date]))
            prefix_metrics(
                row,
                "recent",
                summarize(replayed_frame[replayed_frame["session_date"].map(date.fromisoformat) >= recent_start]),
            )
            rows.append(row)
            for replayed_trade in replayed:
                replayed_rows.append({"scenario": scenario, "overlay": overlay.name, **replayed_trade})
    return rows, replayed_rows


def replay_trade(
    trade: dict[str, Any],
    candles: pd.DataFrame,
    candle_by_timestamp: dict[pd.Timestamp, Any],
    overlay: IntratradeOverlay,
    *,
    max_hold_minutes: int,
    exit_slippage_points: float,
    no_same_bar_exit: bool,
    stop_gap_to_open: bool,
) -> dict[str, Any] | None:
    entry_time = pd.Timestamp(trade["entry_time"])
    entry_bar = candle_by_timestamp.get(entry_time)
    if entry_bar is None:
        return None
    entry_index = int(entry_bar.Index)
    max_exit_index = min(len(candles) - 1, entry_index + max_hold_minutes)
    first_check_index = min(max_exit_index, entry_index + 1 if no_same_bar_exit else entry_index)

    side = str(trade["side"])
    entry = float(trade["entry"])
    initial_stop = float(trade["stop"])
    target = float(trade["target"])
    active_stop = initial_stop
    high_water = entry
    low_water = entry
    exit_index = max_exit_index
    exit_price = apply_exit_slippage(float(candles.iloc[max_exit_index]["close"]), side, exit_slippage_points)
    outcome = "time_exit"

    for index in range(first_check_index, max_exit_index + 1):
        bar = candles.iloc[index]
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])

        if stop_gap_to_open and index > entry_index:
            if side == "long" and open_price <= active_stop:
                exit_index = index
                exit_price = open_price - exit_slippage_points
                outcome = "stop_gap_open" if active_stop == initial_stop else "managed_stop_gap_open"
                break
            if side == "short" and open_price >= active_stop:
                exit_index = index
                exit_price = open_price + exit_slippage_points
                outcome = "stop_gap_open" if active_stop == initial_stop else "managed_stop_gap_open"
                break

        if side == "long":
            high_water = max(high_water, high)
            if overlay.breakeven_trigger_points > 0 and high_water - entry >= overlay.breakeven_trigger_points:
                active_stop = max(active_stop, round_to_tick(entry + overlay.lock_points))
            if overlay.trail_trigger_points > 0 and high_water - entry >= overlay.trail_trigger_points:
                active_stop = max(
                    active_stop,
                    round_to_tick(entry + overlay.lock_points),
                    round_to_tick(high_water - overlay.trail_distance_points),
                )
            active_stop = min(active_stop, target)
            stop_hit = low <= active_stop
            target_hit = high >= target
            close_progress = close - entry
        else:
            low_water = min(low_water, low)
            if overlay.breakeven_trigger_points > 0 and entry - low_water >= overlay.breakeven_trigger_points:
                active_stop = min(active_stop, round_to_tick(entry - overlay.lock_points))
            if overlay.trail_trigger_points > 0 and entry - low_water >= overlay.trail_trigger_points:
                active_stop = min(
                    active_stop,
                    round_to_tick(entry - overlay.lock_points),
                    round_to_tick(low_water + overlay.trail_distance_points),
                )
            active_stop = max(active_stop, target)
            stop_hit = high >= active_stop
            target_hit = low <= target
            close_progress = entry - close

        if stop_hit and target_hit:
            exit_index = index
            exit_price = apply_exit_slippage(active_stop, side, exit_slippage_points)
            outcome = "ambiguous_stop" if active_stop == initial_stop else "managed_ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = apply_exit_slippage(active_stop, side, exit_slippage_points)
            outcome = "stop" if active_stop == initial_stop else "managed_stop"
            break
        if target_hit:
            exit_index = index
            exit_price = apply_exit_slippage(target, side, exit_slippage_points)
            outcome = "target"
            break
        if (
            overlay.time_cut_minutes > 0
            and index - entry_index >= overlay.time_cut_minutes
            and close_progress < overlay.time_cut_min_progress_points
        ):
            exit_index = index
            exit_price = apply_exit_slippage(close, side, exit_slippage_points)
            outcome = "time_cut"
            break

    points = exit_price - entry if side == "long" else entry - exit_price
    net = points * POINT_VALUE - ROUND_TRIP_COMMISSION
    return {
        "session_date": str(trade["session_date"]),
        "entry_time": entry_time.isoformat(),
        "exit_time": candles.iloc[exit_index]["timestamp"].isoformat(),
        "side": side,
        "entry": round(entry, 10),
        "exit": round(exit_price, 10),
        "stop": round(initial_stop, 10),
        "managed_stop": round(active_stop, 10),
        "target": round(target, 10),
        "points": round(points, 10),
        "net_pnl": round(net, 10),
        "outcome": outcome,
        "hold_minutes": max(0, exit_index - entry_index),
        "source_outcome": trade.get("outcome", ""),
        "source_net_pnl": round(float(trade.get("net_pnl", 0.0)), 10),
    }


def apply_exit_slippage(price: float, side: str, slippage_points: float) -> float:
    if side == "long":
        return price - slippage_points
    return price + slippage_points


def round_to_tick(value: float, tick_size: float = 0.25) -> float:
    return round(round(value / tick_size) * tick_size, 10)


def summarize(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "avg_net_pnl": 0.0,
            "profit_factor": 0.0,
            "avg_hold_minutes": 0.0,
            "max_drawdown": 0.0,
            "worst_trade": 0.0,
            "best_trade": 0.0,
            "worst_day": 0.0,
            "best_day": 0.0,
            "positive_days": 0,
            "negative_days": 0,
            "target_trades": 0,
            "stop_trades": 0,
            "managed_stop_trades": 0,
            "time_cut_trades": 0,
            "time_exit_trades": 0,
        }
    pnl = trades["net_pnl"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    daily = trades.groupby("session_date")["net_pnl"].sum().sort_index()
    return {
        "trades": int(len(trades)),
        "win_rate": round(float((pnl > 0).mean()), 6),
        "total_net_pnl": round(float(pnl.sum()), 4),
        "avg_net_pnl": round(float(pnl.mean()), 6),
        "profit_factor": round(profit_factor(wins, losses), 6),
        "avg_hold_minutes": round(float(trades["hold_minutes"].mean()), 4),
        "max_drawdown": round(max_drawdown(pnl.tolist()), 4),
        "worst_trade": round(float(pnl.min()), 4),
        "best_trade": round(float(pnl.max()), 4),
        "worst_day": round(float(min([0.0, *daily.tolist()])), 4),
        "best_day": round(float(max([0.0, *daily.tolist()])), 4),
        "positive_days": int((daily > 0).sum()),
        "negative_days": int((daily < 0).sum()),
        "target_trades": int((trades["outcome"] == "target").sum()),
        "stop_trades": int(trades["outcome"].isin({"stop", "stop_gap_open", "ambiguous_stop"}).sum()),
        "managed_stop_trades": int(trades["outcome"].str.startswith("managed_").sum()),
        "time_cut_trades": int((trades["outcome"] == "time_cut").sum()),
        "time_exit_trades": int((trades["outcome"] == "time_exit").sum()),
    }


def profit_factor(wins: pd.Series, losses: pd.Series) -> float:
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses.sum())) if len(losses) else 0.0
    if gross_loss == 0.0:
        return math.inf if gross_win > 0 else 0.0
    return gross_win / gross_loss


def max_drawdown(values: list[float]) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return abs(worst)


def prefix_metrics(row: dict[str, Any], prefix: str, metrics: dict[str, Any]) -> None:
    for key, value in metrics.items():
        row[f"{prefix}_{key}"] = value


def add_baseline_deltas(rows: list[dict[str, Any]]) -> None:
    baseline_by_scenario = {
        row["scenario"]: row for row in rows if row["overlay"] == "no_overlay"
    }
    for row in rows:
        baseline = baseline_by_scenario[row["scenario"]]
        for scope in ("all", "validation", "recent"):
            row[f"{scope}_total_delta_vs_no_overlay"] = round(
                float(row[f"{scope}_total_net_pnl"]) - float(baseline[f"{scope}_total_net_pnl"]),
                4,
            )
            row[f"{scope}_avg_delta_vs_no_overlay"] = round(
                float(row[f"{scope}_avg_net_pnl"]) - float(baseline[f"{scope}_avg_net_pnl"]),
                6,
            )
            row[f"{scope}_win_rate_delta_vs_no_overlay"] = round(
                float(row[f"{scope}_win_rate"]) - float(baseline[f"{scope}_win_rate"]),
                6,
            )
            row[f"{scope}_max_drawdown_delta_vs_no_overlay"] = round(
                float(row[f"{scope}_max_drawdown"]) - float(baseline[f"{scope}_max_drawdown"]),
                4,
            )


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["scenario"] == "full_conservative",
        row["overlay"] != "no_overlay",
        row.get("validation_total_delta_vs_no_overlay", -999999.0) > 0,
        row.get("all_total_delta_vs_no_overlay", -999999.0) > 0,
        row.get("recent_total_delta_vs_no_overlay", -999999.0) > 0,
        row.get("all_avg_net_pnl", -999999.0),
        row.get("validation_avg_net_pnl", -999999.0),
        -row.get("all_max_drawdown", 999999.0),
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(to_jsonable(row))


def write_replayed_trades(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    write_rows(path, rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    full_rows = [row for row in rows if row["scenario"] == "full_conservative"]
    top_full = full_rows[:10]
    lines = [
        "# MNQ Intratrade Scalp Overlay Report",
        "",
        "## Conclusion",
        "",
        conclusion(top_full),
        "",
        "This replays already-emitted scalp trades with intratrade management overlays. It is a conditional path test, not a full signal replay: if an overlay changes realized PnL, trades skipped by the original daily stop cannot be recovered from the trade CSV alone.",
        "",
        "## Setup",
        "",
        f"- Source trades: `{summary['trades']}`",
        f"- Max hold minutes: {summary['max_hold_minutes']}",
        f"- Exit slippage points: {summary['exit_slippage_points']}",
        f"- No same-bar exit: {summary['no_same_bar_exit']}",
        f"- Stop gap to open: {summary['stop_gap_to_open']}",
        f"- Scenarios: {', '.join(summary['scenarios'])}",
        "",
        "## Top Full-Conservative Rows",
        "",
    ]
    for row in top_full:
        lines.append(format_row(row))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. Breakeven and trailing stops change the stopping time: they can cut left-tail losses, but they can also turn noisy pullbacks into repeated small paid commissions.",
            "",
            "What can break: 1-minute bars cannot prove whether the trigger or stop came first inside the same bar, and the replay assumes conservative stop-first ordering when both are touched.",
            "",
            "## Artifacts",
            "",
            f"- Metrics: `{summary['metrics']}`",
            f"- Replayed trades: `{summary['replayed_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "No full-conservative rows were replayed."
    best = rows[0]
    if best["overlay"] == "no_overlay":
        return "No intratrade overlay improved the full-conservative replay enough to outrank the original path."
    if best.get("all_total_delta_vs_no_overlay", 0.0) > 0 and best.get("validation_total_delta_vs_no_overlay", 0.0) > 0:
        return (
            f"The best conditional intratrade overlay is `{best['overlay']}`: "
            f"all-sample delta ${best['all_total_delta_vs_no_overlay']:.2f}, "
            f"validation delta ${best['validation_total_delta_vs_no_overlay']:.2f}."
        )
    return (
        f"The best overlay by sort is `{best['overlay']}`, but it does not improve both all-sample and validation totals."
    )


def format_row(row: dict[str, Any]) -> str:
    return (
        f"- `{row['overlay']}`: all {int(row['all_trades'])} trades, "
        f"{row['all_win_rate']:.2%} win, ${row['all_avg_net_pnl']:.2f}/trade, "
        f"total ${row['all_total_net_pnl']:.2f} "
        f"(delta ${row['all_total_delta_vs_no_overlay']:.2f}); "
        f"validation {int(row['validation_trades'])} trades, "
        f"{row['validation_win_rate']:.2%}, ${row['validation_total_net_pnl']:.2f} "
        f"(delta ${row['validation_total_delta_vs_no_overlay']:.2f}); "
        f"recent ${row['recent_total_net_pnl']:.2f} "
        f"(delta ${row['recent_total_delta_vs_no_overlay']:.2f}); "
        f"DD ${row['all_max_drawdown']:.2f}"
    )


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return to_jsonable(value.item())
    if isinstance(value, float) and math.isinf(value):
        return "Infinity"
    return value


if __name__ == "__main__":
    raise SystemExit(main())
