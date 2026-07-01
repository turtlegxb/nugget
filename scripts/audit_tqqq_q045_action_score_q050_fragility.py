from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_IN_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_goal_probe_20260629_v1"
DEFAULT_TRADES = DEFAULT_IN_DIR / "tqqq_action_policy_goal_trades.csv"
DEFAULT_MONTHLY = DEFAULT_IN_DIR / "tqqq_action_policy_goal_monthly_pnl.csv"
DEFAULT_SUMMARY = DEFAULT_IN_DIR / "tqqq_action_policy_goal_summary.json"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_fragility_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fragility audit for fixed TQQQ q0.45 action-score q0.50 gate.")
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--monthly", type=Path, default=DEFAULT_MONTHLY)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--split-date", default="")
    parser.add_argument("--recent-start", default="")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--monthly-target-net", type=float, default=200.0)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260629)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_source = read_json(args.summary)
    split_date = args.split_date or str(summary_source.get("split_date", "2025-10-27"))
    recent_start = args.recent_start or str(summary_source.get("recent_start", "2026-05-27"))
    last_session = str(summary_source.get("last_session", ""))

    trades = load_trades(args.trades)
    validation = trades[trades["session_date"] >= split_date].copy().reset_index(drop=True)
    recent = trades[trades["session_date"] >= recent_start].copy().reset_index(drop=True)
    monthly = load_monthly(args.monthly)
    validation_monthly = monthly[monthly["period"] == "validation"].copy().reset_index(drop=True)

    if validation.empty:
        raise RuntimeError(f"No validation trades after split_date={split_date}.")
    if validation_monthly.empty:
        raise RuntimeError(f"No validation monthly rows in {args.monthly}.")

    rng = np.random.default_rng(int(args.seed))
    trade_boot = bootstrap_trades(validation, args, rng)
    day_boot = bootstrap_days(daily_frame(validation), args, rng)
    leave_one_trade = leave_one_trade_rows(validation, validation_monthly, args)
    leave_one_month = leave_one_month_rows(validation, validation_monthly, args)
    deletion_path = top_winner_deletion_path(validation, validation_monthly, args)
    recent_windows = recent_window_rows(trades, last_session or trades["session_date"].max(), args)
    concentration = concentration_metrics(validation)

    outputs = {
        "monthly_fragility_csv": args.out_dir / "monthly_fragility.csv",
        "leave_one_trade_csv": args.out_dir / "leave_one_trade_fragility.csv",
        "leave_one_month_csv": args.out_dir / "leave_one_month_fragility.csv",
        "top_winner_deletion_csv": args.out_dir / "top_winner_deletion_path.csv",
        "recent_window_csv": args.out_dir / "recent_window_fragility.csv",
        "bootstrap_csv": args.out_dir / "bootstrap_summary.csv",
        "summary_json": args.out_dir / "fragility_summary.json",
        "report": args.out_dir / "fragility_report.md",
    }

    validation_monthly.to_csv(outputs["monthly_fragility_csv"], index=False)
    leave_one_trade.to_csv(outputs["leave_one_trade_csv"], index=False)
    leave_one_month.to_csv(outputs["leave_one_month_csv"], index=False)
    deletion_path.to_csv(outputs["top_winner_deletion_csv"], index=False)
    recent_windows.to_csv(outputs["recent_window_csv"], index=False)
    pd.DataFrame([trade_boot, day_boot]).to_csv(outputs["bootstrap_csv"], index=False)

    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "inputs": {
            "trades": str(args.trades),
            "monthly": str(args.monthly),
            "summary": str(args.summary),
        },
        "split_date": split_date,
        "recent_start": recent_start,
        "target_win_rate": float(args.target_win_rate),
        "monthly_target_net": float(args.monthly_target_net),
        "min_validation_trades": int(args.min_validation_trades),
        "iterations": int(args.iterations),
        "seed": int(args.seed),
        "metrics": {
            "all": scope_metrics(trades),
            "validation_trade_level": scope_metrics(validation),
            "recent": scope_metrics(recent),
            "validation_calendar_months": monthly_metrics(validation_monthly, args),
        },
        "bootstrap": {
            "trade_resample": trade_boot,
            "day_resample": day_boot,
        },
        "concentration": concentration,
        "fragility": {
            "leave_one_trade_economic_failures": int((~leave_one_trade["core_pass_after_removal"]).sum()),
            "leave_one_trade_sample_failures": int((~leave_one_trade["sample_pass_after_removal"]).sum()),
            "leave_one_trade_strict_month_failures": int((~leave_one_trade["strict_monthly_pass_after_removal"]).sum()),
            "worst_leave_one_trade_net": float(leave_one_trade["remaining_net_pnl"].min()),
            "worst_leave_one_trade_win_rate": float(leave_one_trade["remaining_win_rate"].min()),
            "leave_one_month_economic_failures": int((~leave_one_month["core_pass_after_removal"]).sum()),
            "worst_leave_one_month_net": float(leave_one_month["remaining_net_pnl"].min()),
            "worst_leave_one_month_win_rate": float(leave_one_month["remaining_win_rate"].min()),
            "top_winners_to_break_net_positive": first_break(deletion_path, "net_positive_after_removal"),
            "top_winners_to_break_win_60": first_break(deletion_path, "win_rate_pass_after_removal"),
            "top_winners_to_break_strict_monthly": first_break(deletion_path, "strict_monthly_pass_after_removal"),
        },
        "audit": {
            "uses_existing_trade_file_only": True,
            "uses_existing_monthly_file_only": True,
            "no_retraining": True,
            "no_reselection": True,
            "no_new_threshold_search": True,
            "validation_bootstrap_resamples_trade_level_validation_only": True,
        },
        "outputs": {key: str(value) for key, value in outputs.items()},
    }

    outputs["summary_json"].write_text(json.dumps(to_native(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs["report"].write_text(write_report(result, leave_one_trade, leave_one_month, deletion_path, recent_windows), encoding="utf-8")
    print(json.dumps(to_native(result), indent=2, sort_keys=True))
    return 0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["month"] = frame["session_date"].str.slice(0, 7)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["win"] = frame["net_pnl"] > 0.0
    sort_cols = ["session_date"]
    if "entry_time" in frame.columns:
        frame["entry_time_sort"] = pd.to_datetime(frame["entry_time"], utc=True, errors="coerce")
        sort_cols.append("entry_time_sort")
    if "signal_index" in frame.columns:
        sort_cols.append("signal_index")
    elif "entry_index" in frame.columns:
        sort_cols.append("entry_index")
    return frame.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def load_monthly(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["month"] = frame["month"].astype(str)
    frame["period"] = frame["period"].astype(str)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["trades"] = pd.to_numeric(frame["trades"], errors="coerce").fillna(0).astype(int)
    return frame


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
            }
        )
    return pd.DataFrame(rows)


def max_drawdown(net: np.ndarray) -> float:
    if len(net) == 0:
        return 0.0
    cumulative = np.cumsum(net)
    peak = np.maximum.accumulate(np.insert(cumulative, 0, 0.0))[1:]
    drawdown = cumulative - peak
    return float(drawdown.min()) if len(drawdown) else 0.0


def scope_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "days": 0,
            "months": 0,
            "wins": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "max_drawdown": 0.0,
            "best_trade": 0.0,
            "worst_trade": 0.0,
            "best_day": 0.0,
            "worst_day": 0.0,
        }
    net = trades["net_pnl"].astype(float).to_numpy()
    daily = daily_frame(trades)
    return {
        "trades": int(len(trades)),
        "days": int(trades["session_date"].nunique()),
        "months": int(trades["month"].nunique()),
        "wins": int((net > 0.0).sum()),
        "win_rate": float((net > 0.0).mean()),
        "total_net_pnl": float(net.sum()),
        "max_drawdown": max_drawdown(net),
        "best_trade": float(net.max()),
        "worst_trade": float(net.min()),
        "best_day": float(daily["net_pnl"].max()) if not daily.empty else 0.0,
        "worst_day": float(daily["net_pnl"].min()) if not daily.empty else 0.0,
    }


def monthly_metrics(monthly: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "months": int(len(monthly)),
        "months_ge_target": int((monthly["net_pnl"] >= float(args.monthly_target_net)).sum()),
        "strict_monthly_pass": bool((monthly["net_pnl"] >= float(args.monthly_target_net)).all()),
        "total_net_pnl": float(monthly["net_pnl"].sum()),
        "avg_monthly_net_pnl": float(monthly["net_pnl"].mean()) if len(monthly) else 0.0,
        "min_month_net_pnl": float(monthly["net_pnl"].min()) if len(monthly) else 0.0,
        "max_month_net_pnl": float(monthly["net_pnl"].max()) if len(monthly) else 0.0,
    }


def bootstrap_trades(trades: pd.DataFrame, args: argparse.Namespace, rng: np.random.Generator) -> dict[str, Any]:
    net = trades["net_pnl"].astype(float).to_numpy()
    wins = (net > 0.0).astype(int)
    n = len(net)
    win_rates = np.empty(args.iterations)
    nets = np.empty(args.iterations)
    dds = np.empty(args.iterations)
    for idx in range(args.iterations):
        sample_index = rng.integers(0, n, size=n)
        sample_net = net[sample_index]
        win_rates[idx] = wins[sample_index].mean()
        nets[idx] = sample_net.sum()
        dds[idx] = max_drawdown(sample_net)
    return bootstrap_summary("trade_resample", win_rates, nets, dds, args)


def bootstrap_days(daily: pd.DataFrame, args: argparse.Namespace, rng: np.random.Generator) -> dict[str, Any]:
    rows = daily.to_dict("records")
    n = len(rows)
    win_rates = np.empty(args.iterations)
    nets = np.empty(args.iterations)
    dds = np.empty(args.iterations)
    trade_counts = np.empty(args.iterations)
    for idx in range(args.iterations):
        sample_index = rng.integers(0, n, size=n)
        sampled = [rows[item] for item in sample_index]
        trade_count = sum(int(row["trade_count"]) for row in sampled)
        wins = sum(int(row["wins"]) for row in sampled)
        sample_net = np.array([float(row["net_pnl"]) for row in sampled], dtype=float)
        trade_counts[idx] = trade_count
        win_rates[idx] = wins / trade_count if trade_count else 0.0
        nets[idx] = sample_net.sum()
        dds[idx] = max_drawdown(sample_net)
    result = bootstrap_summary("day_resample", win_rates, nets, dds, args)
    result["trade_count_p05"] = float(np.quantile(trade_counts, 0.05))
    result["trade_count_p50"] = float(np.quantile(trade_counts, 0.50))
    result["trade_count_p95"] = float(np.quantile(trade_counts, 0.95))
    return result


def bootstrap_summary(
    method: str,
    win_rates: np.ndarray,
    nets: np.ndarray,
    dds: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "method": method,
        "iterations": int(args.iterations),
        "win_rate_p05": float(np.quantile(win_rates, 0.05)),
        "win_rate_p50": float(np.quantile(win_rates, 0.50)),
        "win_rate_p95": float(np.quantile(win_rates, 0.95)),
        "net_pnl_p05": float(np.quantile(nets, 0.05)),
        "net_pnl_p50": float(np.quantile(nets, 0.50)),
        "net_pnl_p95": float(np.quantile(nets, 0.95)),
        "max_drawdown_p05": float(np.quantile(dds, 0.05)),
        "max_drawdown_p50": float(np.quantile(dds, 0.50)),
        "prob_win_rate_ge_target": float((win_rates >= float(args.target_win_rate)).mean()),
        "prob_net_positive": float((nets > 0.0).mean()),
        "prob_core_pass": float(((win_rates >= float(args.target_win_rate)) & (nets > 0.0)).mean()),
    }


def monthly_after_removed(validation_monthly: pd.DataFrame, removed: pd.DataFrame) -> pd.DataFrame:
    adjusted = validation_monthly.copy()
    if removed.empty:
        adjusted["adjusted_net_pnl"] = adjusted["net_pnl"]
        return adjusted
    removed_by_month = removed.groupby("month", sort=False)["net_pnl"].sum().to_dict()
    adjusted["removed_net_pnl"] = adjusted["month"].map(removed_by_month).fillna(0.0)
    adjusted["adjusted_net_pnl"] = adjusted["net_pnl"] - adjusted["removed_net_pnl"]
    return adjusted


def pass_metrics(trades: pd.DataFrame, validation_monthly: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    metrics = scope_metrics(trades)
    monthly = monthly_after_removed(validation_monthly, pd.DataFrame())
    strict_pass = bool((monthly["adjusted_net_pnl"] >= float(args.monthly_target_net)).all())
    return {
        "trades": metrics["trades"],
        "win_rate": metrics["win_rate"],
        "net_pnl": metrics["total_net_pnl"],
        "sample_pass": bool(metrics["trades"] >= int(args.min_validation_trades)),
        "core_pass": bool(metrics["win_rate"] >= float(args.target_win_rate) and metrics["total_net_pnl"] > 0.0),
        "strict_monthly_pass": strict_pass,
    }


def leave_one_trade_rows(validation: pd.DataFrame, validation_monthly: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for idx, removed_row in validation.reset_index().iterrows():
        remaining = validation.drop(index=int(removed_row["index"])).reset_index(drop=True)
        adjusted_monthly = monthly_after_removed(validation_monthly, pd.DataFrame([removed_row]))
        metrics = scope_metrics(remaining)
        rows.append(
            {
                "removed_trade_number": int(idx + 1),
                "removed_session_date": str(removed_row["session_date"]),
                "removed_month": str(removed_row["month"]),
                "removed_net_pnl": float(removed_row["net_pnl"]),
                "remaining_trades": int(metrics["trades"]),
                "remaining_win_rate": float(metrics["win_rate"]),
                "remaining_net_pnl": float(metrics["total_net_pnl"]),
                "remaining_max_drawdown": float(metrics["max_drawdown"]),
                "sample_pass_after_removal": bool(metrics["trades"] >= int(args.min_validation_trades)),
                "core_pass_after_removal": bool(
                    metrics["win_rate"] >= float(args.target_win_rate) and metrics["total_net_pnl"] > 0.0
                ),
                "strict_monthly_pass_after_removal": bool(
                    (adjusted_monthly["adjusted_net_pnl"] >= float(args.monthly_target_net)).all()
                ),
                "min_adjusted_month_net": float(adjusted_monthly["adjusted_net_pnl"].min()),
            }
        )
    return pd.DataFrame(rows).sort_values(["remaining_net_pnl", "remaining_win_rate"], ascending=[True, True])


def leave_one_month_rows(validation: pd.DataFrame, validation_monthly: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for _, month_row in validation_monthly.iterrows():
        month = str(month_row["month"])
        removed = validation[validation["month"] == month].copy()
        remaining = validation[validation["month"] != month].copy()
        metrics = scope_metrics(remaining)
        remaining_monthly = validation_monthly[validation_monthly["month"] != month].copy()
        strict_pass_other_months = bool((remaining_monthly["net_pnl"] >= float(args.monthly_target_net)).all())
        rows.append(
            {
                "removed_month": month,
                "baseline_month_net_pnl": float(month_row["net_pnl"]),
                "removed_trade_level_trades": int(len(removed)),
                "removed_trade_level_net_pnl": float(removed["net_pnl"].sum()) if len(removed) else 0.0,
                "remaining_trades": int(metrics["trades"]),
                "remaining_win_rate": float(metrics["win_rate"]),
                "remaining_net_pnl": float(metrics["total_net_pnl"]),
                "remaining_max_drawdown": float(metrics["max_drawdown"]),
                "core_pass_after_removal": bool(
                    metrics["win_rate"] >= float(args.target_win_rate) and metrics["total_net_pnl"] > 0.0
                ),
                "other_months_strict_pass": strict_pass_other_months,
                "other_months_min_net": float(remaining_monthly["net_pnl"].min()) if len(remaining_monthly) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["remaining_net_pnl", "remaining_win_rate"], ascending=[True, True])


def top_winner_deletion_path(
    validation: pd.DataFrame, validation_monthly: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    winners = (
        validation.reset_index()
        .rename(columns={"index": "original_index"})
        .query("net_pnl > 0.0")
        .sort_values("net_pnl", ascending=False)
        .reset_index(drop=True)
    )
    rows = []
    removed = []
    for idx, row in winners.iterrows():
        removed.append(row)
        removed_frame = pd.DataFrame(removed)
        remaining = validation.drop(index=removed_frame["original_index"].astype(int).tolist(), errors="ignore")
        metrics = scope_metrics(remaining)
        adjusted_monthly = monthly_after_removed(validation_monthly, removed_frame)
        rows.append(
            {
                "removed_top_winners": int(idx + 1),
                "last_removed_session_date": str(row["session_date"]),
                "last_removed_month": str(row["month"]),
                "last_removed_net_pnl": float(row["net_pnl"]),
                "removed_cumulative_net_pnl": float(removed_frame["net_pnl"].sum()),
                "remaining_trades": int(metrics["trades"]),
                "remaining_win_rate": float(metrics["win_rate"]),
                "remaining_net_pnl": float(metrics["total_net_pnl"]),
                "remaining_max_drawdown": float(metrics["max_drawdown"]),
                "net_positive_after_removal": bool(metrics["total_net_pnl"] > 0.0),
                "win_rate_pass_after_removal": bool(metrics["win_rate"] >= float(args.target_win_rate)),
                "strict_monthly_pass_after_removal": bool(
                    (adjusted_monthly["adjusted_net_pnl"] >= float(args.monthly_target_net)).all()
                ),
                "min_adjusted_month_net": float(adjusted_monthly["adjusted_net_pnl"].min()),
            }
        )
    return pd.DataFrame(rows)


def recent_window_rows(trades: pd.DataFrame, last_session: str, args: argparse.Namespace) -> pd.DataFrame:
    last = datetime.fromisoformat(last_session).date()
    rows = []
    for days in [10, 15, 20, 30, 45, 60, 90, 120]:
        start = (last - timedelta(days=days)).isoformat()
        scoped = trades[trades["session_date"] >= start].copy()
        metrics = scope_metrics(scoped)
        rows.append(
            {
                "calendar_days": int(days),
                "start_date": start,
                "trades": int(metrics["trades"]),
                "win_rate": float(metrics["win_rate"]),
                "net_pnl": float(metrics["total_net_pnl"]),
                "max_drawdown": float(metrics["max_drawdown"]),
                "core_pass": bool(metrics["win_rate"] >= float(args.target_win_rate) and metrics["total_net_pnl"] > 0.0),
            }
        )
    return pd.DataFrame(rows)


def concentration_metrics(validation: pd.DataFrame) -> dict[str, Any]:
    net = float(validation["net_pnl"].sum())
    daily = daily_frame(validation)
    top_days = daily.sort_values("net_pnl", ascending=False)
    top_trades = validation.sort_values("net_pnl", ascending=False)
    return {
        "top_1_day_net_pnl": float(top_days["net_pnl"].head(1).sum()),
        "top_3_day_net_pnl": float(top_days["net_pnl"].head(3).sum()),
        "top_5_day_net_pnl": float(top_days["net_pnl"].head(5).sum()),
        "top_1_trade_net_pnl": float(top_trades["net_pnl"].head(1).sum()),
        "top_5_trade_net_pnl": float(top_trades["net_pnl"].head(5).sum()),
        "top_10_trade_net_pnl": float(top_trades["net_pnl"].head(10).sum()),
        "top_1_day_pct_of_net": float(top_days["net_pnl"].head(1).sum() / net) if net else None,
        "top_3_day_pct_of_net": float(top_days["net_pnl"].head(3).sum() / net) if net else None,
        "top_5_trade_pct_of_net": float(top_trades["net_pnl"].head(5).sum() / net) if net else None,
    }


def first_break(path: pd.DataFrame, column: str) -> int | None:
    if path.empty or column not in path.columns:
        return None
    failed = path[~path[column]]
    if failed.empty:
        return None
    return int(failed["removed_top_winners"].iloc[0])


def write_report(
    result: dict[str, Any],
    leave_one_trade: pd.DataFrame,
    leave_one_month: pd.DataFrame,
    deletion_path: pd.DataFrame,
    recent_windows: pd.DataFrame,
) -> str:
    validation = result["metrics"]["validation_trade_level"]
    months = result["metrics"]["validation_calendar_months"]
    trade_boot = result["bootstrap"]["trade_resample"]
    day_boot = result["bootstrap"]["day_resample"]
    frag = result["fragility"]
    conc = result["concentration"]
    lines = [
        "# TQQQ q0.45 Action-Score q0.50 Fragility Audit",
        "",
        "## Scope",
        "",
        "- Uses existing q0.50 trade and monthly files only.",
        "- No retraining, no reselection, no new threshold search.",
        "- Trade-level validation uses `session_date >= split_date`; strict monthly uses the existing validation calendar-month rows.",
        "",
        "## Baseline",
        "",
        f"- validation trades: {validation['trades']}",
        f"- validation win rate: {validation['win_rate']:.1%}",
        f"- validation net PnL: ${validation['total_net_pnl']:,.2f}",
        f"- validation max drawdown: ${validation['max_drawdown']:,.2f}",
        f"- validation worst day: ${validation['worst_day']:,.2f}",
        f"- strict monthly: {months['months_ge_target']}/{months['months']} months >= ${result['monthly_target_net']:,.2f}",
        f"- monthly min / avg / max: ${months['min_month_net_pnl']:,.2f} / ${months['avg_monthly_net_pnl']:,.2f} / ${months['max_month_net_pnl']:,.2f}",
        "",
        "## Bootstrap",
        "",
        "| method | win p05 | win p50 | win p95 | net p05 | net p50 | net p95 | prob win>=60 | prob net>0 | prob core pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        bootstrap_row(trade_boot),
        bootstrap_row(day_boot),
        "",
        "## Concentration",
        "",
        f"- top 1 day contribution: ${conc['top_1_day_net_pnl']:,.2f} ({conc['top_1_day_pct_of_net']:.1%} of validation net)",
        f"- top 3 day contribution: ${conc['top_3_day_net_pnl']:,.2f} ({conc['top_3_day_pct_of_net']:.1%} of validation net)",
        f"- top 5 trades contribution: ${conc['top_5_trade_net_pnl']:,.2f} ({conc['top_5_trade_pct_of_net']:.1%} of validation net)",
        f"- leave-one-trade economic failures: {frag['leave_one_trade_economic_failures']}",
        f"- leave-one-trade strict-month failures: {frag['leave_one_trade_strict_month_failures']}",
        f"- leave-one-month economic failures: {frag['leave_one_month_economic_failures']}",
        f"- top winners to break net positive: {frag['top_winners_to_break_net_positive']}",
        f"- top winners to break win>=60: {frag['top_winners_to_break_win_60']}",
        f"- top winners to break strict monthly: {frag['top_winners_to_break_strict_monthly']}",
        "",
        "Note: because the baseline has exactly 50 validation trades, removing any one trade mechanically drops below the 50-trade sample line. The leave-one checks therefore separate sample pass from economic/core pass.",
        "",
        "## Worst Leave-One-Trade Rows",
        "",
        "| removed date | removed net | remaining win | remaining net | core pass | strict monthly pass | min adjusted month |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for _, row in leave_one_trade.head(8).iterrows():
        lines.append(
            f"| {row['removed_session_date']} | ${float(row['removed_net_pnl']):,.2f} | "
            f"{float(row['remaining_win_rate']):.1%} | ${float(row['remaining_net_pnl']):,.2f} | "
            f"{bool(row['core_pass_after_removal'])} | {bool(row['strict_monthly_pass_after_removal'])} | "
            f"${float(row['min_adjusted_month_net']):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Leave-One-Month Rows",
            "",
            "| removed month | removed trades | removed trade net | remaining win | remaining net | core pass | other months strict pass |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for _, row in leave_one_month.iterrows():
        lines.append(
            f"| {row['removed_month']} | {int(row['removed_trade_level_trades'])} | "
            f"${float(row['removed_trade_level_net_pnl']):,.2f} | {float(row['remaining_win_rate']):.1%} | "
            f"${float(row['remaining_net_pnl']):,.2f} | {bool(row['core_pass_after_removal'])} | "
            f"{bool(row['other_months_strict_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Recent Windows",
            "",
            "| calendar days | start | trades | win | net | max DD | core pass |",
            "|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in recent_windows.iterrows():
        lines.append(
            f"| {int(row['calendar_days'])} | {row['start_date']} | {int(row['trades'])} | "
            f"{float(row['win_rate']):.1%} | ${float(row['net_pnl']):,.2f} | "
            f"${float(row['max_drawdown']):,.2f} | {bool(row['core_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
        ]
    )
    for label, path in result["outputs"].items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines) + "\n"


def bootstrap_row(row: dict[str, Any]) -> str:
    return (
        f"| {row['method']} | {row['win_rate_p05']:.1%} | {row['win_rate_p50']:.1%} | "
        f"{row['win_rate_p95']:.1%} | ${row['net_pnl_p05']:,.2f} | ${row['net_pnl_p50']:,.2f} | "
        f"${row['net_pnl_p95']:,.2f} | {row['prob_win_rate_ge_target']:.1%} | "
        f"{row['prob_net_positive']:.1%} | {row['prob_core_pass']:.1%} |"
    )


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, tuple):
        return [to_native(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
