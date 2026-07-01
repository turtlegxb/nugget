from __future__ import annotations

import argparse
import csv
import json
import math
import sys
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

from nugget.strategy_research import load_rth_sessions, summarize_trades, write_trades_csv  # noqa: E402
from mine_scalp_motifs import daily_pnl, positive_day_contribution, split_sessions_by_date  # noqa: E402
from mine_strict_scalp_brackets import (  # noqa: E402
    apply_base_filter,
    base_filter_key,
    group_signals,
    load_or_build_events,
    unique_signals,
)
from stress_scalp_execution import (  # noqa: E402
    backtest_execution_scenario,
    scenario_row,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_EVENTS = ROOT_DIR / "data/research/scalp_motif_miner_wr60/mnq_scalp_motif_events.csv"
DEFAULT_CANDIDATES = (
    ROOT_DIR / "data/research/scalp_strict_bracket_wr60/mnq_strict_scalp_bracket_candidates.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_execution_robust"
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-rank strict MNQ scalp candidates under repriced execution stress."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument(
        "--candidate-filter",
        choices=("all", "viable", "positive"),
        default="all",
        help="all = every candidate row; viable = 300+ and 80+ validation; positive = viable and baseline all/validation avg > 0.",
    )
    parser.add_argument("--slippage-ticks-per-side", type=int, default=1)
    parser.add_argument("--entry-delay-bars", type=int, default=0)
    parser.add_argument("--no-same-bar-exit", action="store_true")
    parser.add_argument("--stop-gap-to-open", action="store_true")
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates(args.candidates, args.candidate_filter, args.max_candidates)
    events = load_or_build_events(args.events, sessions)
    signals = unique_signals(events)
    scenario = {
        "name": scenario_name(args),
        "slippage_ticks_per_side": args.slippage_ticks_per_side,
        "entry_delay_bars": args.entry_delay_bars,
        "no_same_bar_exit": args.no_same_bar_exit,
        "stop_gap_to_open": args.stop_gap_to_open,
    }

    grouped_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    rows: list[dict[str, Any]] = []
    best_filter_key = ""
    for index, candidate in enumerate(candidates, start=1):
        if index == 1 or index % 1000 == 0:
            print(f"execution rerank {index}/{len(candidates)}", flush=True)
        base_key = base_filter_key(candidate)
        grouped = grouped_cache.get(base_key)
        if grouped is None:
            selected = apply_base_filter(signals, candidate)
            grouped = group_signals(selected)
            grouped_cache[base_key] = grouped
        trades = backtest_execution_scenario(
            grouped,
            sessions,
            candidate,
            scenario,
            max_daily_floating_loss=args.max_daily_floating_loss,
        )
        metrics = scenario_row(scenario, trades, split_date, recent_start)
        row = combined_row(candidate, metrics, trades)
        rows.append(row)

    rows.sort(key=robust_sort_key, reverse=True)
    metrics_path = args.out_dir / "mnq_execution_robust_scalp_candidates.csv"
    write_rows(metrics_path, rows)

    best_trades_path = args.out_dir / "mnq_execution_robust_best_trades.csv"
    if rows:
        top = rows[0]
        top_candidate = next(row for row in candidates if str(row["filter_key"]) == top["filter_key"])
        grouped = grouped_cache[base_filter_key(top_candidate)]
        best_trades = backtest_execution_scenario(
            grouped,
            sessions,
            top_candidate,
            scenario,
            max_daily_floating_loss=args.max_daily_floating_loss,
        )
        best_filter_key = str(top_candidate["filter_key"])
        write_trades_csv(best_trades_path, best_trades)

    summary = {
        "data": str(args.data),
        "events": str(args.events),
        "candidates": str(args.candidates),
        "candidate_filter": args.candidate_filter,
        "tested_candidates": len(candidates),
        "base_signal_groups": len(grouped_cache),
        "scenario": scenario,
        "max_daily_floating_loss": args.max_daily_floating_loss,
        "formal_passes": sum(1 for row in rows if row["stress_passes_formal_60"]),
        "rows_300_plus": sum(1 for row in rows if row["stress_trades"] >= 300),
        "positive_300_plus_rows": sum(
            1 for row in rows if row["stress_trades"] >= 300 and row["stress_all_avg_net_pnl"] > 0
        ),
        "win60_300_plus_rows": sum(
            1 for row in rows if row["stress_trades"] >= 300 and row["stress_win_rate"] >= 0.60
        ),
        "win60_positive_300_plus_rows": sum(
            1
            for row in rows
            if row["stress_trades"] >= 300
            and row["stress_win_rate"] >= 0.60
            and row["stress_all_avg_net_pnl"] > 0
        ),
        "positive_avg_rows": sum(1 for row in rows if row["stress_all_avg_net_pnl"] > 0),
        "positive_validation_rows": sum(1 for row in rows if row["stress_validation_avg_net_pnl"] > 0),
        "best_filter_key": best_filter_key,
        "top_candidates": rows[:20],
        "output_files": {
            "metrics": str(metrics_path),
            "best_trades": str(best_trades_path),
            "report": str(args.out_dir / "mnq_execution_robust_scalp_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_execution_robust_scalp_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_execution_robust_scalp_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_candidates(path: Path, candidate_filter: str, max_candidates: int) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    if candidate_filter in {"viable", "positive"}:
        frame = frame[(frame["path_all_trades"] >= 300) & (frame["path_validation_trades"] >= 80)]
    if candidate_filter == "positive":
        frame = frame[(frame["path_all_avg_net_pnl"] > 0) & (frame["path_validation_avg_net_pnl"] > 0)]
    frame = frame.sort_values(
        [
            "path_passes_1tick_stress",
            "path_passes_target",
            "path_all_avg_net_after_1tick_side",
            "path_validation_avg_net_pnl",
            "path_all_win_rate",
            "path_all_trades",
        ],
        ascending=False,
    )
    if max_candidates > 0:
        frame = frame.head(max_candidates)
    return frame.to_dict("records")


def scenario_name(args: argparse.Namespace) -> str:
    parts = [f"{args.slippage_ticks_per_side}tick"]
    if args.entry_delay_bars:
        parts.append(f"delay{args.entry_delay_bars}")
    if args.no_same_bar_exit:
        parts.append("no_same_bar")
    if args.stop_gap_to_open:
        parts.append("gap_stop")
    return "_".join(parts)


def combined_row(candidate: dict[str, Any], metrics: dict[str, Any], trades: list[Any]) -> dict[str, Any]:
    daily = daily_pnl(trades)
    return {
        "filter_key": candidate["filter_key"],
        "motif": candidate["motif"],
        "side": candidate["side"],
        "window_name": candidate["window_name"],
        "feature_name": candidate["feature_name"],
        "lookback": int(candidate["lookback"]),
        "threshold": float(candidate["threshold"]),
        "target_points": float(candidate["target_points"]),
        "stop_points": float(candidate["stop_points"]),
        "target_stop_ratio": float(candidate["target_stop_ratio"]),
        "max_hold_minutes": int(candidate["max_hold_minutes"]),
        "baseline_trades": int(candidate["path_all_trades"]),
        "baseline_win_rate": float(candidate["path_all_win_rate"]),
        "baseline_avg_net_pnl": float(candidate["path_all_avg_net_pnl"]),
        "baseline_validation_trades": int(candidate["path_validation_trades"]),
        "baseline_validation_win_rate": float(candidate["path_validation_win_rate"]),
        "baseline_validation_avg_net_pnl": float(candidate["path_validation_avg_net_pnl"]),
        "baseline_recent_trades": int(candidate["path_recent_trades"]),
        "baseline_recent_total_net_pnl": float(candidate["path_recent_total_net_pnl"]),
        "baseline_passes_target": parse_bool(candidate["path_passes_target"]),
        "baseline_cost_proxy_pass": parse_bool(candidate["path_passes_1tick_stress"]),
        "stress_trades": metrics["all_trades"],
        "stress_win_rate": metrics["all_win_rate"],
        "stress_all_avg_net_pnl": metrics["all_avg_net_pnl"],
        "stress_all_total_net_pnl": metrics["all_total_net_pnl"],
        "stress_all_profit_factor": metrics["all_profit_factor"],
        "stress_all_max_drawdown": metrics["all_max_drawdown"],
        "stress_validation_trades": metrics["validation_trades"],
        "stress_validation_win_rate": metrics["validation_win_rate"],
        "stress_validation_avg_net_pnl": metrics["validation_avg_net_pnl"],
        "stress_recent_trades": metrics["recent_trades"],
        "stress_recent_win_rate": metrics["recent_win_rate"],
        "stress_recent_total_net_pnl": metrics["recent_total_net_pnl"],
        "stress_positive_days": metrics["positive_days"],
        "stress_negative_days": metrics["negative_days"],
        "stress_worst_day": metrics["worst_day"],
        "stress_largest_positive_day": metrics["largest_positive_day"],
        "stress_max_day_contribution": round(positive_day_contribution(daily), 4),
        "stress_target_exits": metrics["target_exits"],
        "stress_stop_exits": metrics["stop_exits"],
        "stress_time_exits": metrics["time_exits"],
        "stress_ambiguous_stop_exits": metrics["ambiguous_stop_exits"],
        "stress_stop_gap_open_exits": metrics["stop_gap_open_exits"],
        "stress_passes_formal_60": metrics["passes_formal_60"],
        "delta_avg_net_pnl": round(metrics["all_avg_net_pnl"] - float(candidate["path_all_avg_net_pnl"]), 4),
        "delta_win_rate": round(metrics["all_win_rate"] - float(candidate["path_all_win_rate"]), 4),
    }


def robust_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["stress_passes_formal_60"],
        row["stress_all_avg_net_pnl"] > 0,
        row["stress_validation_avg_net_pnl"] > 0,
        row["stress_win_rate"],
        row["stress_all_avg_net_pnl"],
        row["stress_validation_win_rate"],
        row["stress_validation_avg_net_pnl"],
        row["stress_trades"],
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(to_native(row) for row in rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    formal = [row for row in rows if row["stress_passes_formal_60"]]
    positive = [row for row in rows if row["stress_all_avg_net_pnl"] > 0]
    rows_300 = [row for row in rows if row["stress_trades"] >= 300]
    top_300_win = sorted(
        rows_300,
        key=lambda row: (row["stress_win_rate"], row["stress_all_avg_net_pnl"]),
        reverse=True,
    )[:12]
    top_300_avg = sorted(
        rows_300,
        key=lambda row: (row["stress_all_avg_net_pnl"], row["stress_win_rate"]),
        reverse=True,
    )[:12]
    top = rows[:12]
    lines = [
        "# MNQ Execution-Robust Scalp Rerank Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(summary, rows, formal),
        "",
        "This branch re-ranks strict scalp candidates with repriced execution stress instead of a fixed cost proxy. The fill price, target, stop, and exit price all move against the trade.",
        "",
        "## Summary",
        "",
        f"- Tested candidates: {summary['tested_candidates']}",
        f"- Base signal groups: {summary['base_signal_groups']}",
        f"- Formal 60% passes under stress: {summary['formal_passes']}",
        f"- 300+ trade rows under stress: {summary.get('rows_300_plus', len(rows_300))}",
        f"- 300+ rows with positive stressed average: {summary.get('positive_300_plus_rows', sum(1 for row in rows_300 if row['stress_all_avg_net_pnl'] > 0))}",
        f"- 300+ rows with 60%+ stressed win rate: {summary.get('win60_300_plus_rows', sum(1 for row in rows_300 if row['stress_win_rate'] >= 0.60))}",
        f"- 300+ rows with both 60%+ win and positive stressed average: {summary.get('win60_positive_300_plus_rows', sum(1 for row in rows_300 if row['stress_win_rate'] >= 0.60 and row['stress_all_avg_net_pnl'] > 0))}",
        f"- Positive average net rows under stress: {summary['positive_avg_rows']}",
        f"- Positive validation average rows under stress: {summary['positive_validation_rows']}",
        f"- Scenario: `{summary['scenario']}`",
        "",
        "## Formal Stress Passes",
        "",
    ]
    lines.extend(format_rows(formal[:12]))
    lines.extend(["", "## 300+ Rows By Stressed Win Rate", ""])
    lines.extend(format_rows(top_300_win))
    lines.extend(["", "## 300+ Rows By Stressed Average Net", ""])
    lines.extend(format_rows(top_300_avg))
    lines.extend(["", "## Positive Average Rows", ""])
    lines.extend(format_rows(positive[:12]))
    lines.extend(["", "## Top Stress Rows", ""])
    lines.extend(format_rows(top))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is still not tick or bid/ask replay, but it is a harsher manufacturing test than subtracting a fixed slippage cost. If no candidate survives this layer, the 1-minute OHLCV edge is too thin to promote.",
            "",
            "What can break: queue position, spread, one-bar delay, and same-bar path. Where hidden convexity lives: bracket exits and the daily loss barrier are stopping-time rules.",
            "",
            "## Artifacts",
            "",
            f"- Metrics: `{summary['output_files']['metrics']}`",
            f"- Best trades: `{summary['output_files']['best_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    formal: list[dict[str, Any]],
) -> str:
    if formal:
        best = formal[0]
        return (
            f"{len(formal)} strict scalp candidates still pass the formal 60% gates under repriced execution stress. "
            f"Best pass: {best['motif']} {best['side']} {best['window_name']}, "
            f"{best['stress_trades']} trades, {best['stress_win_rate']:.2%} win rate, "
            f"`${best['stress_all_avg_net_pnl']:.2f}` average net/trade."
        )
    if rows:
        best = rows[0]
        rows_300 = [row for row in rows if row["stress_trades"] >= 300]
        if rows_300:
            best_win_300 = max(
                rows_300,
                key=lambda row: (row["stress_win_rate"], row["stress_all_avg_net_pnl"]),
            )
            best_avg_300 = max(
                rows_300,
                key=lambda row: (row["stress_all_avg_net_pnl"], row["stress_win_rate"]),
            )
            return (
                f"No strict scalp candidate passed the formal 60% gates under repriced execution stress across "
                f"{summary['tested_candidates']} tested candidates. The best stressed row overall has only "
                f"{best['stress_trades']} trades. Among 300+ rows, the best win-rate row is "
                f"{best_win_300['stress_trades']} trades at {best_win_300['stress_win_rate']:.2%} "
                f"but `${best_win_300['stress_all_avg_net_pnl']:.2f}` average net/trade; the best "
                f"average-net row is {best_avg_300['stress_trades']} trades at "
                f"{best_avg_300['stress_win_rate']:.2%} and "
                f"`${best_avg_300['stress_all_avg_net_pnl']:.2f}` average net/trade."
            )
        return (
            f"No strict scalp candidate passed the formal 60% gates under repriced execution stress across "
            f"{summary['tested_candidates']} tested candidates. Best stressed row: "
            f"{best['motif']} {best['side']} {best['window_name']}, "
            f"{best['stress_trades']} trades, {best['stress_win_rate']:.2%} win rate, "
            f"`${best['stress_all_avg_net_pnl']:.2f}` average net/trade."
        )
    return "No candidates were tested."


def format_rows(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None"]
    lines = []
    for index, row in enumerate(rows, start=1):
        formal = "pass" if row["stress_passes_formal_60"] else "fail"
        lines.append(
            "- "
            f"{index}. {formal} {row['motif']} {row['side']} {row['window_name']} "
            f"{row['feature_name']} target={row['target_points']} stop={row['stop_points']} "
            f"hold<={row['max_hold_minutes']}m baseline={row['baseline_trades']}/"
            f"{row['baseline_win_rate']:.4f}/${row['baseline_avg_net_pnl']:.2f} "
            f"stress={row['stress_trades']}/{row['stress_win_rate']:.4f}/"
            f"${row['stress_all_avg_net_pnl']:.2f} valid={row['stress_validation_trades']}/"
            f"{row['stress_validation_win_rate']:.4f}/${row['stress_validation_avg_net_pnl']:.2f} "
            f"recent={row['stress_recent_trades']}/${row['stress_recent_total_net_pnl']:.2f} "
            f"filter={row['filter_key']}"
        )
    return lines


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
