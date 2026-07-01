from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/scalp_liquidity_sweep_refine_or120_stop32_depth2/mnq_liquidity_sweep_refine_top_trades.csv"
)
DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_trade_management_overlays"
SPLIT_AT = "2026-01-01"
STOP_OUTCOMES = {"stop", "stop_gap_open", "ambiguous_stop"}


@dataclass(frozen=True)
class OverlayRule:
    name: str
    max_trades_per_day: int = 0
    stop_after_first_loss: bool = False
    stop_after_first_stop: bool = False
    cooldown_after_loss_minutes: int = 0
    cooldown_after_stop_minutes: int = 0
    daily_realized_loss_limit: float = 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate causal trade-management overlays on scenario trade CSVs."
    )
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--label", default="mnq")
    parser.add_argument("--split-date", default=SPLIT_AT)
    parser.add_argument("--window-days", type=int, default=30)
    args = parser.parse_args(argv)

    trades = load_trades(args.trades)
    data_end = read_last_timestamp(args.data)
    recent_start = (data_end - timedelta(days=args.window_days)).date()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overlays = build_overlays()
    rows = evaluate_overlays(
        trades,
        overlays,
        split_date=args.split_date,
        recent_start=recent_start,
    )
    add_baseline_deltas(rows)
    rows.sort(key=sort_key, reverse=True)

    metrics_path = args.out_dir / f"{args.label}_trade_management_overlay_metrics.csv"
    report_path = args.out_dir / f"{args.label}_trade_management_overlay_report.md"
    summary_path = args.out_dir / f"{args.label}_trade_management_overlay_summary.json"

    write_rows(metrics_path, rows)
    summary = {
        "trades": str(args.trades),
        "data": str(args.data),
        "data_end": data_end.isoformat(),
        "recent_start": recent_start.isoformat(),
        "split_date": args.split_date,
        "scenarios": sorted(trades["scenario"].dropna().unique().tolist()),
        "overlays": [asdict(overlay) for overlay in overlays],
        "metrics": str(metrics_path),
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
        "net_pnl",
        "outcome",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    frame = frame.copy()
    frame["session_date"] = frame["session_date"].astype(str)
    frame["net_pnl"] = frame["net_pnl"].astype(float)
    return frame.sort_values(["scenario", "session_date", "entry_time", "exit_time"]).reset_index(drop=True)


def read_last_timestamp(candles_path: Path) -> datetime:
    last_line = ""
    with candles_path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        buffer = bytearray()
        while position > 0:
            position -= 1
            handle.seek(position)
            char = handle.read(1)
            if char == b"\n" and buffer:
                break
            buffer.extend(char)
        last_line = bytes(reversed(buffer)).decode("utf-8").strip()
    if not last_line:
        raise ValueError(f"No candle rows found in {candles_path}")
    timestamp = last_line.split(",", 1)[0]
    return datetime.fromisoformat(timestamp.replace("+0000", "+00:00"))


def build_overlays() -> list[OverlayRule]:
    return [
        OverlayRule("no_overlay"),
        OverlayRule("max1_per_day", max_trades_per_day=1),
        OverlayRule("max2_per_day", max_trades_per_day=2),
        OverlayRule("stop_after_first_loss", stop_after_first_loss=True),
        OverlayRule("stop_after_first_stop", stop_after_first_stop=True),
        OverlayRule("cooldown_loss_10m", cooldown_after_loss_minutes=10),
        OverlayRule("cooldown_loss_20m", cooldown_after_loss_minutes=20),
        OverlayRule("cooldown_loss_30m", cooldown_after_loss_minutes=30),
        OverlayRule("cooldown_loss_60m", cooldown_after_loss_minutes=60),
        OverlayRule("cooldown_stop_10m", cooldown_after_stop_minutes=10),
        OverlayRule("cooldown_stop_20m", cooldown_after_stop_minutes=20),
        OverlayRule("cooldown_stop_30m", cooldown_after_stop_minutes=30),
        OverlayRule("cooldown_stop_60m", cooldown_after_stop_minutes=60),
        OverlayRule("daily_loss_65", daily_realized_loss_limit=65.0),
        OverlayRule("daily_loss_100", daily_realized_loss_limit=100.0),
        OverlayRule("daily_loss_140", daily_realized_loss_limit=140.0),
        OverlayRule("max2_stop_after_loss", max_trades_per_day=2, stop_after_first_loss=True),
        OverlayRule("max2_cooldown_loss_20m", max_trades_per_day=2, cooldown_after_loss_minutes=20),
        OverlayRule("max2_daily_loss_65", max_trades_per_day=2, daily_realized_loss_limit=65.0),
    ]


def evaluate_overlays(
    trades: pd.DataFrame,
    overlays: list[OverlayRule],
    *,
    split_date: str,
    recent_start: date,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scenario, scenario_trades in trades.groupby("scenario", sort=True):
        scenario_trades = scenario_trades.sort_values(["session_date", "entry_time", "exit_time"])
        for overlay in overlays:
            kept, skipped = apply_overlay(scenario_trades, overlay)
            row: dict[str, Any] = {
                "scenario": scenario,
                "overlay": overlay.name,
                **asdict(overlay),
                "source_trades": int(len(scenario_trades)),
                "kept_trades": int(len(kept)),
                "skipped_trades": int(len(scenario_trades) - len(kept)),
            }
            for reason, count in skipped.items():
                row[f"skipped_{reason}"] = count
            prefix_metrics(row, "all", summarize(kept))
            prefix_metrics(row, "validation", summarize(kept[kept["session_date"] >= split_date]))
            prefix_metrics(
                row,
                "recent",
                summarize(kept[kept["session_date"].map(date.fromisoformat) >= recent_start]),
            )
            rows.append(row)
    return rows


def apply_overlay(trades: pd.DataFrame, overlay: OverlayRule) -> tuple[pd.DataFrame, dict[str, int]]:
    kept_rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    for _, day in trades.groupby("session_date", sort=True):
        day = day.sort_values(["entry_time", "exit_time"])
        trades_taken = 0
        realized_pnl = 0.0
        stopped_after_loss = False
        stopped_after_stop = False
        cooldown_until: pd.Timestamp | None = None
        for row in day.to_dict("records"):
            reason = skip_reason(
                row,
                overlay,
                trades_taken=trades_taken,
                realized_pnl=realized_pnl,
                stopped_after_loss=stopped_after_loss,
                stopped_after_stop=stopped_after_stop,
                cooldown_until=cooldown_until,
            )
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue

            kept_rows.append(row)
            trades_taken += 1
            net_pnl = float(row["net_pnl"])
            realized_pnl += net_pnl
            is_stop = str(row.get("outcome", "")) in STOP_OUTCOMES
            exit_time = row["exit_time"]
            if net_pnl < 0:
                stopped_after_loss = True
                if overlay.cooldown_after_loss_minutes > 0:
                    cooldown_until = max_timestamp(
                        cooldown_until,
                        exit_time + pd.Timedelta(minutes=overlay.cooldown_after_loss_minutes),
                    )
            if is_stop:
                stopped_after_stop = True
                if overlay.cooldown_after_stop_minutes > 0:
                    cooldown_until = max_timestamp(
                        cooldown_until,
                        exit_time + pd.Timedelta(minutes=overlay.cooldown_after_stop_minutes),
                    )
    if not kept_rows:
        return trades.iloc[0:0].copy(), skipped
    kept = pd.DataFrame(kept_rows)
    return kept.sort_values(["session_date", "entry_time", "exit_time"]).reset_index(drop=True), skipped


def skip_reason(
    row: dict[str, Any],
    overlay: OverlayRule,
    *,
    trades_taken: int,
    realized_pnl: float,
    stopped_after_loss: bool,
    stopped_after_stop: bool,
    cooldown_until: pd.Timestamp | None,
) -> str | None:
    if overlay.max_trades_per_day > 0 and trades_taken >= overlay.max_trades_per_day:
        return "max_trades"
    if overlay.stop_after_first_loss and stopped_after_loss:
        return "after_loss"
    if overlay.stop_after_first_stop and stopped_after_stop:
        return "after_stop"
    if overlay.daily_realized_loss_limit > 0.0 and realized_pnl <= -overlay.daily_realized_loss_limit:
        return "daily_loss"
    if cooldown_until is not None and row["entry_time"] < cooldown_until:
        return "cooldown"
    return None


def max_timestamp(left: pd.Timestamp | None, right: pd.Timestamp) -> pd.Timestamp:
    if left is None or right > left:
        return right
    return left


def summarize(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "avg_net_pnl": 0.0,
            "profit_factor": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "payoff_ratio": 0.0,
            "max_drawdown": 0.0,
            "worst_trade": 0.0,
            "best_trade": 0.0,
            "worst_day": 0.0,
            "best_day": 0.0,
            "positive_days": 0,
            "negative_days": 0,
            "traded_days": 0,
            "max_trades_per_day": 0,
            "max_consecutive_losses": 0,
            "stop_trades": 0,
            "target_trades": 0,
            "time_exit_trades": 0,
        }
    pnl = trades["net_pnl"].astype(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    daily = trades.groupby("session_date")["net_pnl"].sum().sort_index()
    counts = trades.groupby("session_date").size()
    return {
        "trades": int(len(trades)),
        "win_rate": round(float((pnl > 0).mean()), 6),
        "total_net_pnl": round(float(pnl.sum()), 4),
        "avg_net_pnl": round(float(pnl.mean()), 6),
        "profit_factor": round(profit_factor(wins, losses), 6),
        "avg_win": round(float(wins.mean()) if len(wins) else 0.0, 6),
        "avg_loss": round(float(losses.mean()) if len(losses) else 0.0, 6),
        "payoff_ratio": round(payoff_ratio(wins, losses), 6),
        "max_drawdown": round(max_drawdown(pnl.tolist()), 4),
        "worst_trade": round(float(pnl.min()), 4),
        "best_trade": round(float(pnl.max()), 4),
        "worst_day": round(float(min([0.0, *daily.tolist()])), 4),
        "best_day": round(float(max([0.0, *daily.tolist()])), 4),
        "positive_days": int((daily > 0).sum()),
        "negative_days": int((daily < 0).sum()),
        "traded_days": int(len(daily)),
        "max_trades_per_day": int(counts.max()) if len(counts) else 0,
        "max_consecutive_losses": max_consecutive_losses(pnl.tolist()),
        "stop_trades": int(trades["outcome"].isin(STOP_OUTCOMES).sum()),
        "target_trades": int((trades["outcome"] == "target").sum()),
        "time_exit_trades": int((trades["outcome"] == "time_exit").sum()),
    }


def profit_factor(wins: pd.Series, losses: pd.Series) -> float:
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses.sum())) if len(losses) else 0.0
    if gross_loss == 0.0:
        return math.inf if gross_win > 0.0 else 0.0
    return gross_win / gross_loss


def payoff_ratio(wins: pd.Series, losses: pd.Series) -> float:
    if len(wins) == 0 or len(losses) == 0:
        return 0.0
    return float(wins.mean()) / abs(float(losses.mean()))


def max_drawdown(values: list[float]) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        worst = min(worst, equity - peak)
    return abs(worst)


def max_consecutive_losses(values: list[float]) -> int:
    current = 0
    worst = 0
    for value in values:
        if value < 0:
            current += 1
            worst = max(worst, current)
        else:
            current = 0
    return worst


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
            row[f"{scope}_worst_day_delta_vs_no_overlay"] = round(
                float(row[f"{scope}_worst_day"]) - float(baseline[f"{scope}_worst_day"]),
                4,
            )
        row["all_trade_delta_vs_no_overlay"] = int(row["all_trades"]) - int(baseline["all_trades"])
        row["recent_trade_delta_vs_no_overlay"] = int(row["recent_trades"]) - int(baseline["recent_trades"])


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["scenario"] == "full_conservative",
        row["overlay"] != "no_overlay",
        row.get("recent_total_delta_vs_no_overlay", -999999.0) > 0,
        row.get("validation_total_delta_vs_no_overlay", -999999.0) > 0,
        row.get("all_total_delta_vs_no_overlay", -999999.0) > 0,
        row.get("recent_worst_day_delta_vs_no_overlay", -999999.0),
        row.get("validation_avg_net_pnl", -999999.0),
        row.get("all_avg_net_pnl", -999999.0),
        -row.get("skipped_trades", 999999),
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    seen = set()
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


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    full = [row for row in rows if row["scenario"] == "full_conservative"]
    best_full = full[:8]
    best_by_scenario: list[dict[str, Any]] = []
    for scenario in sorted({row["scenario"] for row in rows}):
        scenario_rows = [row for row in rows if row["scenario"] == scenario and row["overlay"] != "no_overlay"]
        if scenario_rows:
            best_by_scenario.append(scenario_rows[0])

    lines = [
        "# MNQ Trade Management Overlay Report",
        "",
        "## Conclusion",
        "",
        conclusion(full),
        "",
        "This is a post-trade causal replay of trader discipline rules: daily trade caps, stop-after-loss, stop-after-stop, realized daily loss limits, and cooldowns after losing or stopped trades. It does not invent replacement trades that would have become available after skipping a prior trade, so it is conservative for overlays that free time.",
        "",
        "## Inputs",
        "",
        f"- Trades: `{summary['trades']}`",
        f"- Data end: `{summary['data_end']}`",
        f"- Recent window start: `{summary['recent_start']}`",
        f"- Validation split: `{summary['split_date']}`",
        "",
        "## Full-Conservative Focus",
        "",
        "| Overlay | All trades | All avg | All net | Validation avg | Recent net | Recent worst day delta | Skipped |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in best_full:
        lines.append(format_table_row(row))

    lines.extend(
        [
            "",
            "## Best By Scenario",
            "",
            "| Scenario | Overlay | All avg | Validation avg | Recent net delta | Recent worst day delta | Trades kept |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in best_by_scenario:
        lines.append(
            "| {scenario} | `{overlay}` | {all_avg} | {valid_avg} | {recent_delta} | {worst_delta} | {kept}/{source} |".format(
                scenario=row["scenario"],
                overlay=row["overlay"],
                all_avg=money(row["all_avg_net_pnl"]),
                valid_avg=money(row["validation_avg_net_pnl"]),
                recent_delta=money(row["recent_total_delta_vs_no_overlay"]),
                worst_delta=money(row["recent_worst_day_delta_vs_no_overlay"]),
                kept=row["kept_trades"],
                source=row["source_trades"],
            )
        )

    lines.extend(
        [
            "",
            "## Risk Notes",
            "",
            "- A path overlay is useful only if it improves validation and recent behavior without merely deleting too much sample.",
            "- The hidden convexity here is repeated entry into the same failed bounce state; daily caps and stop/cooldown rules are trying to prevent that recurrence.",
            "- If an overlay helps recent PnL but hurts all-sample or validation expectancy, treat it as an explanatory diagnostic, not a deployable rule.",
            "",
            "## Artifacts",
            "",
            f"- Metrics CSV: `{summary['metrics']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(full_rows: list[dict[str, Any]]) -> str:
    improving = [
        row
        for row in full_rows
        if row["overlay"] != "no_overlay"
        and row["recent_total_delta_vs_no_overlay"] > 0
        and row["validation_total_delta_vs_no_overlay"] > 0
        and row["all_total_delta_vs_no_overlay"] > 0
    ]
    if improving:
        top = improving[0]
        return (
            f"`{top['overlay']}` improves full-conservative recent, validation, and all-sample net PnL; "
            "it is a candidate risk-control overlay, not yet a new signal."
        )
    recent_only = [
        row
        for row in full_rows
        if row["overlay"] != "no_overlay" and row["recent_total_delta_vs_no_overlay"] > 0
    ]
    if recent_only:
        top = recent_only[0]
        return (
            f"`{top['overlay']}` repairs part of the recent path, but it does not survive all-sample and validation improvement together."
        )
    return "No management overlay repairs the recent full-conservative path without weakening the broader sample."


def format_table_row(row: dict[str, Any]) -> str:
    return "| `{overlay}` | {trades} | {all_avg} | {all_net} | {valid_avg} | {recent_net} | {worst_delta} | {skipped} |".format(
        overlay=row["overlay"],
        trades=row["all_trades"],
        all_avg=money(row["all_avg_net_pnl"]),
        all_net=money(row["all_total_net_pnl"]),
        valid_avg=money(row["validation_avg_net_pnl"]),
        recent_net=money(row["recent_total_net_pnl"]),
        worst_delta=money(row["recent_worst_day_delta_vs_no_overlay"]),
        skipped=row["skipped_trades"],
    )


def money(value: Any) -> str:
    value = float(value)
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if hasattr(value, "item"):
        return to_jsonable(value.item())
    return value


if __name__ == "__main__":
    raise SystemExit(main())
