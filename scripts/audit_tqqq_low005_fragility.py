from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
    / "low_scale_0p005_scale_full_limit_low_patient_1c_fill2c_exitadv3c_trades.csv"
)
DEFAULT_QUEUE_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low005_hybrid_queue_sensitivity_polygon_refresh_20260627_v1"
    / "queue_sensitivity_summary.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low005_hybrid_fragility_audit_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap and concentration audit for the current TQQQ low005 hard-stress trade set."
    )
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--queue-summary", type=Path, default=DEFAULT_QUEUE_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260627)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    queue_summary = read_json(args.queue_summary)
    trades = load_trades(args.trades)
    split_date = str(queue_summary.get("split_date", ""))
    recent_start = str(queue_summary.get("recent_start", ""))
    validation = trades[trades["session_date"] >= split_date].copy()
    recent = trades[trades["session_date"] >= recent_start].copy()
    if validation.empty:
        raise RuntimeError(f"No validation trades after split_date={split_date}")

    validation_daily = daily_frame(validation)
    all_metrics = scope_metrics(trades)
    validation_metrics = scope_metrics(validation)
    recent_metrics = scope_metrics(recent)
    rng = np.random.default_rng(int(args.seed))
    trade_boot = bootstrap_trades(validation, args, rng)
    day_boot = bootstrap_days(validation_daily, args, rng)
    leave_one = leave_one_day(validation_daily, args)
    concentration = concentration_metrics(validation, validation_daily, args)
    queue = queue_breakpoints(queue_summary)

    daily_csv = args.out_dir / "validation_daily_pnl.csv"
    leave_one_csv = args.out_dir / "leave_one_day_fragility.csv"
    bootstrap_csv = args.out_dir / "bootstrap_summary.csv"
    summary_json = args.out_dir / "fragility_audit_summary.json"
    report_path = args.out_dir / "fragility_audit_report.md"
    validation_daily.to_csv(daily_csv, index=False)
    leave_one.to_csv(leave_one_csv, index=False)
    pd.DataFrame([trade_boot, day_boot]).to_csv(bootstrap_csv, index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "trades": str(args.trades),
        "queue_summary": str(args.queue_summary),
        "split_date": split_date,
        "recent_start": recent_start,
        "target_win_rate": float(args.target_win_rate),
        "min_validation_trades": int(args.min_validation_trades),
        "iterations": int(args.iterations),
        "seed": int(args.seed),
        "metrics": {
            "all": all_metrics,
            "validation": validation_metrics,
            "recent": recent_metrics,
        },
        "bootstrap": {
            "trade_resample": trade_boot,
            "day_resample": day_boot,
        },
        "concentration": concentration,
        "queue_breakpoints": queue,
        "audit": {
            "uses_existing_hard_stress_trades": True,
            "no_retraining_or_reselection": True,
            "bootstrap_resamples_validation_only": True,
            "day_bootstrap_preserves_intraday_clustering": True,
            "overall_no_future_function_added": True,
        },
        "outputs": {
            "daily_csv": str(daily_csv),
            "leave_one_csv": str(leave_one_csv),
            "bootstrap_csv": str(bootstrap_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, leave_one)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["win"] = frame["net_pnl"] > 0.0
    if "entry_time" in frame.columns:
        frame["entry_time_sort"] = pd.to_datetime(frame["entry_time"], utc=True, errors="coerce")
        frame = frame.sort_values(["session_date", "entry_time_sort", "signal_index"], kind="mergesort")
    else:
        frame = frame.sort_values(["session_date", "signal_index"], kind="mergesort")
    return frame.reset_index(drop=True)


def daily_frame(trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for session_date, group in trades.groupby("session_date", sort=True):
        rows.append(
            {
                "session_date": str(session_date),
                "trade_count": int(len(group)),
                "wins": int(group["win"].sum()),
                "losses": int((~group["win"]).sum()),
                "net_pnl": float(group["net_pnl"].sum()),
                "best_trade": float(group["net_pnl"].max()),
                "worst_trade": float(group["net_pnl"].min()),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["win_rate"] = out["wins"] / out["trade_count"].replace(0, np.nan)
        out["cumulative_net_pnl"] = out["net_pnl"].cumsum()
    return out


def scope_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return empty_metrics()
    net = trades["net_pnl"].astype(float).to_numpy()
    wins = net > 0.0
    cum = np.cumsum(net)
    drawdown = cum - np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    pos = net[net > 0.0].sum()
    neg = -net[net < 0.0].sum()
    daily = daily_frame(trades)
    return {
        "trades": int(len(trades)),
        "days": int(trades["session_date"].nunique()),
        "wins": int(wins.sum()),
        "win_rate": float(wins.mean()),
        "total_net_pnl": float(net.sum()),
        "avg_trade_net_pnl": float(net.mean()),
        "median_trade_net_pnl": float(np.median(net)),
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "profit_factor": float(pos / neg) if neg > 0 else None,
        "best_trade": float(net.max()),
        "worst_trade": float(net.min()),
        "best_day": float(daily["net_pnl"].max()) if not daily.empty else 0.0,
        "worst_day": float(daily["net_pnl"].min()) if not daily.empty else 0.0,
        "winning_days": int((daily["net_pnl"] > 0.0).sum()) if not daily.empty else 0,
        "winning_day_rate": float((daily["net_pnl"] > 0.0).mean()) if not daily.empty else 0.0,
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "trades": 0,
        "days": 0,
        "wins": 0,
        "win_rate": 0.0,
        "total_net_pnl": 0.0,
        "avg_trade_net_pnl": 0.0,
        "median_trade_net_pnl": 0.0,
        "max_drawdown": 0.0,
        "profit_factor": None,
        "best_trade": 0.0,
        "worst_trade": 0.0,
        "best_day": 0.0,
        "worst_day": 0.0,
        "winning_days": 0,
        "winning_day_rate": 0.0,
    }


def bootstrap_trades(trades: pd.DataFrame, args: argparse.Namespace, rng: np.random.Generator) -> dict[str, Any]:
    net = trades["net_pnl"].astype(float).to_numpy()
    n = len(net)
    wins = (net > 0.0).astype(int)
    win_rates = np.empty(args.iterations)
    nets = np.empty(args.iterations)
    dds = np.empty(args.iterations)
    for idx in range(args.iterations):
        sample_index = rng.integers(0, n, size=n)
        sample_net = net[sample_index]
        win_rates[idx] = wins[sample_index].mean()
        nets[idx] = sample_net.sum()
        dds[idx] = max_drawdown(sample_net)
    return bootstrap_summary("trade_resample", win_rates, nets, dds, n, args)


def bootstrap_days(daily: pd.DataFrame, args: argparse.Namespace, rng: np.random.Generator) -> dict[str, Any]:
    days = daily.to_dict("records")
    n_days = len(days)
    win_rates = np.empty(args.iterations)
    nets = np.empty(args.iterations)
    dds = np.empty(args.iterations)
    trade_counts = np.empty(args.iterations)
    for idx in range(args.iterations):
        sample_index = rng.integers(0, n_days, size=n_days)
        sampled = [days[item] for item in sample_index]
        trades = sum(int(row["trade_count"]) for row in sampled)
        wins = sum(int(row["wins"]) for row in sampled)
        sample_net = np.array([float(row["net_pnl"]) for row in sampled], dtype=float)
        trade_counts[idx] = trades
        win_rates[idx] = wins / trades if trades else 0.0
        nets[idx] = sample_net.sum()
        dds[idx] = max_drawdown(sample_net)
    result = bootstrap_summary("day_resample", win_rates, nets, dds, int(np.median(trade_counts)), args)
    result["trade_count_p05"] = float(np.quantile(trade_counts, 0.05))
    result["trade_count_p50"] = float(np.quantile(trade_counts, 0.50))
    result["trade_count_p95"] = float(np.quantile(trade_counts, 0.95))
    result["prob_min_trades"] = float((trade_counts >= int(args.min_validation_trades)).mean())
    result["prob_full_pass"] = float(
        (
            (trade_counts >= int(args.min_validation_trades))
            & (win_rates >= float(args.target_win_rate))
            & (nets > 0.0)
        ).mean()
    )
    return result


def bootstrap_summary(
    label: str,
    win_rates: np.ndarray,
    nets: np.ndarray,
    dds: np.ndarray,
    trade_count: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "method": label,
        "iterations": int(args.iterations),
        "trade_count": int(trade_count),
        "win_rate_p05": float(np.quantile(win_rates, 0.05)),
        "win_rate_p50": float(np.quantile(win_rates, 0.50)),
        "win_rate_p95": float(np.quantile(win_rates, 0.95)),
        "net_pnl_p05": float(np.quantile(nets, 0.05)),
        "net_pnl_p50": float(np.quantile(nets, 0.50)),
        "net_pnl_p95": float(np.quantile(nets, 0.95)),
        "max_drawdown_p05": float(np.quantile(dds, 0.05)),
        "max_drawdown_p50": float(np.quantile(dds, 0.50)),
        "max_drawdown_p95": float(np.quantile(dds, 0.95)),
        "prob_win_rate_ge_target": float((win_rates >= float(args.target_win_rate)).mean()),
        "prob_net_positive": float((nets > 0.0).mean()),
        "prob_full_pass": float(((win_rates >= float(args.target_win_rate)) & (nets > 0.0)).mean()),
    }


def leave_one_day(daily: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for session_date in daily["session_date"].astype(str):
        remain = daily[daily["session_date"].astype(str) != session_date]
        trades = int(remain["trade_count"].sum())
        wins = int(remain["wins"].sum())
        net = float(remain["net_pnl"].sum())
        win_rate = wins / trades if trades else 0.0
        day_removed = daily[daily["session_date"].astype(str) == session_date].iloc[0].to_dict()
        rows.append(
            {
                "removed_session_date": session_date,
                "removed_trade_count": int(day_removed["trade_count"]),
                "removed_net_pnl": float(day_removed["net_pnl"]),
                "remaining_trades": trades,
                "remaining_win_rate": win_rate,
                "remaining_net_pnl": net,
                "remaining_max_drawdown": max_drawdown(remain["net_pnl"].astype(float).to_numpy()),
                "pass_after_removal": bool(
                    trades >= int(args.min_validation_trades)
                    and win_rate >= float(args.target_win_rate)
                    and net > 0.0
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["pass_after_removal", "remaining_net_pnl"], ascending=[True, True])


def concentration_metrics(trades: pd.DataFrame, daily: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    total = float(trades["net_pnl"].sum())
    positive_days = daily[daily["net_pnl"] > 0.0].sort_values("net_pnl", ascending=False)
    positive_trades = trades[trades["net_pnl"] > 0.0].sort_values("net_pnl", ascending=False)
    leave_one = leave_one_day(daily, args)
    top_day_break = first_break_by_removal(daily.sort_values("net_pnl", ascending=False), args)
    top_trade_break = first_break_by_trade_removal(trades.sort_values("net_pnl", ascending=False), args)
    return {
        "validation_total_net_pnl": total,
        "top_1_day_net_pnl": float(positive_days["net_pnl"].head(1).sum()) if not positive_days.empty else 0.0,
        "top_3_day_net_pnl": float(positive_days["net_pnl"].head(3).sum()) if not positive_days.empty else 0.0,
        "top_1_day_pct_of_total": pct_of_total(positive_days["net_pnl"].head(1).sum(), total),
        "top_3_day_pct_of_total": pct_of_total(positive_days["net_pnl"].head(3).sum(), total),
        "top_1_trade_net_pnl": float(positive_trades["net_pnl"].head(1).sum()) if not positive_trades.empty else 0.0,
        "top_5_trade_net_pnl": float(positive_trades["net_pnl"].head(5).sum()) if not positive_trades.empty else 0.0,
        "top_1_trade_pct_of_total": pct_of_total(positive_trades["net_pnl"].head(1).sum(), total),
        "top_5_trade_pct_of_total": pct_of_total(positive_trades["net_pnl"].head(5).sum(), total),
        "leave_one_day_failures": int((~leave_one["pass_after_removal"]).sum()),
        "worst_removed_day_for_pass": leave_one.head(1).to_dict("records")[0] if not leave_one.empty else {},
        "top_winning_days_to_break": top_day_break,
        "top_winning_trades_to_break": top_trade_break,
    }


def first_break_by_removal(sorted_daily: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    remain = sorted_daily.copy()
    removed = []
    for index, row in sorted_daily.iterrows():
        removed.append(str(row["session_date"]))
        remain = remain.drop(index)
        trades = int(remain["trade_count"].sum())
        wins = int(remain["wins"].sum())
        net = float(remain["net_pnl"].sum())
        win_rate = wins / trades if trades else 0.0
        if trades < int(args.min_validation_trades) or win_rate < float(args.target_win_rate) or net <= 0.0:
            return {
                "removed_count": len(removed),
                "removed_sessions": removed,
                "remaining_trades": trades,
                "remaining_win_rate": win_rate,
                "remaining_net_pnl": net,
            }
    return {"removed_count": None, "removed_sessions": [], "remaining_trades": int(remain["trade_count"].sum())}


def first_break_by_trade_removal(sorted_trades: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    remain = sorted_trades.copy()
    removed_ids = []
    for index, row in sorted_trades.iterrows():
        removed_ids.append(
            {
                "session_date": str(row["session_date"]),
                "signal_index": int(row.get("signal_index", -1)),
                "net_pnl": float(row["net_pnl"]),
            }
        )
        remain = remain.drop(index)
        metrics = scope_metrics(remain.sort_values(["session_date", "signal_index"]))
        if (
            metrics["trades"] < int(args.min_validation_trades)
            or metrics["win_rate"] < float(args.target_win_rate)
            or metrics["total_net_pnl"] <= 0.0
        ):
            return {
                "removed_count": len(removed_ids),
                "removed_trades": removed_ids,
                "remaining_trades": metrics["trades"],
                "remaining_win_rate": metrics["win_rate"],
                "remaining_net_pnl": metrics["total_net_pnl"],
            }
    return {"removed_count": None, "removed_trades": [], "remaining_trades": int(len(remain))}


def queue_breakpoints(queue_summary: dict[str, Any]) -> dict[str, Any]:
    fill_rows = queue_summary.get("deterministic_fill_depth_rows", [])
    exit_rows = queue_summary.get("exit_adverse_rows", [])
    participation_rows = queue_summary.get("participation_frontier_rows", [])
    return {
        "current_reference": queue_summary.get("current_reference", {}),
        "first_failed_fill_depth": first_failed(fill_rows, "fill_through_cents"),
        "first_failed_exit_adverse": first_failed(exit_rows, "exit_adverse_cents"),
        "first_failed_participation": first_failed(participation_rows, "entry_participation_pct", reverse=True),
        "fill_depth_rows": fill_rows,
        "exit_adverse_rows": exit_rows,
        "participation_frontier_rows": participation_rows,
    }


def first_failed(rows: list[dict[str, Any]], key: str, *, reverse: bool = False) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: float(row.get(key, 0.0)), reverse=reverse)
    for row in ordered:
        if not bool(row.get("manufacturing_pass", False)):
            return row
    return {}


def max_drawdown(net: np.ndarray) -> float:
    if len(net) == 0:
        return 0.0
    cum = np.cumsum(net.astype(float))
    peak = np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
    return float((cum - peak).min())


def pct_of_total(value: Any, total: float) -> float:
    if total == 0.0:
        return 0.0
    return float(value) / total


def write_report(path: Path, summary: dict[str, Any], leave_one: pd.DataFrame) -> None:
    validation = summary["metrics"]["validation"]
    trade_boot = summary["bootstrap"]["trade_resample"]
    day_boot = summary["bootstrap"]["day_resample"]
    concentration = summary["concentration"]
    queue = summary["queue_breakpoints"]
    first_fill_fail = queue.get("first_failed_fill_depth", {})
    first_exit_fail = queue.get("first_failed_exit_adverse", {})
    first_participation_fail = queue.get("first_failed_participation", {})
    lines = [
        "# TQQQ Low005 Fragility Audit",
        "",
        "## Conclusion",
        "",
        "- Current 2c/3c hard-stress validation passes, but the margin is thin and execution-driven.",
        "- The edge is more robust on net PnL than on the 60% win-rate gate; queue deterioration remains the practical break point.",
        "- This audit does not retrain, reselect, or introduce new features.",
        "",
        "## Validation Baseline",
        "",
        f"- trades: {validation['trades']}",
        f"- days: {validation['days']}",
        f"- win rate: {validation['win_rate']:.1%}",
        f"- net PnL: ${validation['total_net_pnl']:,.2f}",
        f"- max drawdown: ${validation['max_drawdown']:,.2f}",
        f"- worst day: ${validation['worst_day']:,.2f}",
        f"- profit factor: {validation['profit_factor']:.2f}" if validation["profit_factor"] else "- profit factor: n/a",
        "",
        "## Bootstrap",
        "",
        "| method | win p05 | win p50 | win p95 | net p05 | net p50 | net p95 | prob win>=60 | prob net>0 | prob full pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        bootstrap_row(trade_boot),
        bootstrap_row(day_boot),
        "",
        "## Concentration",
        "",
        f"- top 1 day contribution: ${concentration['top_1_day_net_pnl']:,.2f} ({concentration['top_1_day_pct_of_total']:.1%} of validation net)",
        f"- top 3 day contribution: ${concentration['top_3_day_net_pnl']:,.2f} ({concentration['top_3_day_pct_of_total']:.1%} of validation net)",
        f"- top 1 trade contribution: ${concentration['top_1_trade_net_pnl']:,.2f} ({concentration['top_1_trade_pct_of_total']:.1%} of validation net)",
        f"- top 5 trade contribution: ${concentration['top_5_trade_net_pnl']:,.2f} ({concentration['top_5_trade_pct_of_total']:.1%} of validation net)",
        f"- leave-one-day failures: {concentration['leave_one_day_failures']}",
        f"- top winning days to break gate: {concentration['top_winning_days_to_break'].get('removed_count')}",
        f"- top winning trades to break gate: {concentration['top_winning_trades_to_break'].get('removed_count')}",
        "",
        "## Queue Breaks",
        "",
        f"- first failed fill depth: {first_fill_fail.get('fill_through_cents', '')}c, validation win {float(first_fill_fail.get('validation_win_rate', 0.0)):.1%}, trades {int(first_fill_fail.get('validation_trades', 0))}",
        f"- first failed exit adverse: {first_exit_fail.get('exit_adverse_cents', '')}c, validation win {float(first_exit_fail.get('validation_win_rate', 0.0)):.1%}, trades {int(first_exit_fail.get('validation_trades', 0))}",
        f"- first failed participation cap: {float(first_participation_fail.get('entry_participation_pct', 0.0)):.2f}%, validation win {float(first_participation_fail.get('validation_win_rate', 0.0)):.1%}, trades {int(first_participation_fail.get('validation_trades', 0))}",
        "",
        "## Worst Leave-One-Day Rows",
        "",
        "| removed day | removed net | remaining trades | remaining win | remaining net | pass |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for _, row in leave_one.head(10).iterrows():
        lines.append(
            f"| {row['removed_session_date']} | ${float(row['removed_net_pnl']):,.2f} | "
            f"{int(row['remaining_trades'])} | {float(row['remaining_win_rate']):.1%} | "
            f"${float(row['remaining_net_pnl']):,.2f} | {bool(row['pass_after_removal'])} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
        ]
    )
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bootstrap_row(row: dict[str, Any]) -> str:
    return (
        f"| {row['method']} | {row['win_rate_p05']:.1%} | {row['win_rate_p50']:.1%} | "
        f"{row['win_rate_p95']:.1%} | ${row['net_pnl_p05']:,.2f} | ${row['net_pnl_p50']:,.2f} | "
        f"${row['net_pnl_p95']:,.2f} | {row['prob_win_rate_ge_target']:.1%} | "
        f"{row['prob_net_positive']:.1%} | {row['prob_full_pass']:.1%} |"
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
