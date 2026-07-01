from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_TRADES = (
    ROOT_DIR / "data/research/tqqq_walkforward_limit_path_selector_regime_mix_v1/walkforward_selector_top_trades.csv"
)
DEFAULT_FOLD_AUDIT = (
    ROOT_DIR / "data/research/tqqq_walkforward_limit_path_selector_regime_mix_v1/walkforward_selector_fold_audit.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_walkforward_limit_path_selector_regime_mix_v1/execution_stress"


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


@dataclass(frozen=True)
class StressScenario:
    entry_adverse_per_share: float
    exit_adverse_per_share: float
    commission_per_share_side: float

    @property
    def key(self) -> str:
        return (
            f"entry_adv={self.entry_adverse_per_share:.2f}|"
            f"exit_adv={self.exit_adverse_per_share:.2f}|"
            f"comm_side={self.commission_per_share_side:.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stress walk-forward limit/path trades with adverse entry/exit fills and higher commissions."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--fold-audit", type=Path, default=DEFAULT_FOLD_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--activation-profile", default="train_win58_pf110_min20")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--entry-adverse-cents", default="0,0.01,0.02")
    parser.add_argument("--exit-adverse-cents", default="0,0.01,0.02,0.03,0.05")
    parser.add_argument("--commission-per-share-side-values", default="0.03,0.04,0.05")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trades = pd.read_csv(args.trades, parse_dates=["entry_time", "exit_time"])
    trades["session_date"] = trades["session_date"].astype(str)
    trades = trades.sort_values(["session_date", "entry_time", "exit_time"]).reset_index(drop=True)
    fold_audit = pd.read_csv(args.fold_audit)
    enriched = attach_fold_context(trades, fold_audit, args.activation_profile)

    scenarios = [
        StressScenario(entry, exit_, commission)
        for entry in parse_float_csv(args.entry_adverse_cents)
        for exit_ in parse_float_csv(args.exit_adverse_cents)
        for commission in parse_float_csv(args.commission_per_share_side_values)
    ]
    rows: list[dict[str, Any]] = []
    scenario_trades: dict[str, list[dict[str, Any]]] = {}
    for scenario in scenarios:
        stressed = stress_trade_frame(enriched, scenario, args.daily_loss_limit)
        metrics = summarize_scopes(stressed, split_date, recent_start)
        row = {
            "scenario_key": scenario.key,
            "entry_adverse_per_share": scenario.entry_adverse_per_share,
            "exit_adverse_per_share": scenario.exit_adverse_per_share,
            "commission_per_share_side": scenario.commission_per_share_side,
            "round_trip_commission_per_share": 2.0 * scenario.commission_per_share_side,
            "source_trades": len(enriched),
            "executed_trades_after_stress_daily_stop": len(stressed),
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, args))
        rows.append(row)
        scenario_trades[scenario.key] = stressed

    rows.sort(key=stress_sort_key, reverse=True)
    summary_csv = args.out_dir / "walkforward_execution_stress_summary.csv"
    write_rows(summary_csv, rows)
    baseline_key = "entry_adv=0.00|exit_adv=0.00|comm_side=0.03"
    exit_1c_key = "entry_adv=0.00|exit_adv=0.01|comm_side=0.03"
    exit_2c_key = "entry_adv=0.00|exit_adv=0.02|comm_side=0.03"
    exit_3c_key = "entry_adv=0.00|exit_adv=0.03|comm_side=0.03"
    for key in (baseline_key, exit_1c_key, exit_2c_key, exit_3c_key):
        if key in scenario_trades:
            write_rows(args.out_dir / f"{safe_name(key)}_trades.csv", scenario_trades[key])

    attribution_trades = scenario_trades.get(baseline_key, [])
    trade_attribution_csv = args.out_dir / "baseline_trade_attribution.csv"
    loss_attribution_csv = args.out_dir / "baseline_loss_attribution.csv"
    monthly_csv = args.out_dir / "baseline_monthly_pnl.csv"
    write_rows(trade_attribution_csv, attribution_trades)
    write_rows(loss_attribution_csv, build_loss_attribution(attribution_trades))
    write_rows(monthly_csv, build_monthly_rows(attribution_trades))

    report_path = args.out_dir / "walkforward_execution_stress_report.md"
    summary = {
        "data": str(args.data),
        "trades": str(args.trades),
        "fold_audit": str(args.fold_audit),
        "out_dir": str(args.out_dir),
        "activation_profile": args.activation_profile,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "scenarios": len(rows),
        "audit": {
            "stress_uses_fixed_executed_trade_list": True,
            "no_retraining_or_selection_in_stress": True,
            "fold_context_uses_train_only_audit_rows": True,
            "same_share_replay": True,
            "stress_daily_stop_applied_to_stressed_daily_pnl": True,
        },
        "summary_csv": str(summary_csv),
        "trade_attribution_csv": str(trade_attribution_csv),
        "loss_attribution_csv": str(loss_attribution_csv),
        "monthly_csv": str(monthly_csv),
        "report": str(report_path),
        "top_rows": rows[:12],
        "key_rows": select_key_rows(rows, [baseline_key, exit_1c_key, exit_2c_key, exit_3c_key]),
    }
    (args.out_dir / "walkforward_execution_stress_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def attach_fold_context(trades: pd.DataFrame, fold_audit: pd.DataFrame, activation_profile: str) -> pd.DataFrame:
    profile = ACTIVATION_PROFILES.get(activation_profile)
    if profile is None:
        raise ValueError(f"Unknown activation profile: {activation_profile}")
    folds = fold_audit.copy()
    folds["active_for_profile"] = folds.apply(lambda row: activation_pass(row, profile), axis=1)
    active_folds = folds[folds["active_for_profile"]].copy()
    enriched_rows: list[dict[str, Any]] = []
    for row in trades.to_dict("records"):
        session_date = str(row["session_date"])
        matches = active_folds[
            (active_folds["test_start"].astype(str) <= session_date)
            & (active_folds["test_end"].astype(str) >= session_date)
        ]
        out = dict(row)
        if matches.empty:
            out.update(
                {
                    "wf_fold": "",
                    "wf_filter_key": "",
                    "wf_variant": "",
                    "wf_exit_key": "",
                    "wf_train_win_rate": "",
                    "wf_train_profit_factor": "",
                    "wf_train_total_net_pnl": "",
                    "wf_context_attached": False,
                }
            )
        else:
            match = matches.iloc[0]
            out.update(
                {
                    "wf_fold": int(match["fold"]),
                    "wf_filter_key": match["filter_key"],
                    "wf_variant": match["variant"],
                    "wf_exit_key": match["exit_key"],
                    "wf_train_win_rate": float(match["train_win_rate"]),
                    "wf_train_profit_factor": float(match["train_profit_factor"]),
                    "wf_train_total_net_pnl": float(match["train_total_net_pnl"]),
                    "wf_context_attached": True,
                }
            )
        enriched_rows.append(out)
    return pd.DataFrame(enriched_rows)


def activation_pass(row: pd.Series, profile: dict[str, float]) -> bool:
    return (
        int(row.get("train_trades", 0)) >= int(profile["min_train_trades"])
        and float(row.get("train_win_rate", 0.0)) >= float(profile["min_train_win_rate"])
        and float(row.get("train_profit_factor", 0.0)) >= float(profile["min_train_profit_factor"])
        and float(row.get("train_total_net_pnl", 0.0)) >= float(profile["min_train_total_net_pnl"])
    )


def stress_trade_frame(frame: pd.DataFrame, scenario: StressScenario, daily_loss_limit: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    daily_net: dict[str, float] = defaultdict(float)
    for row in frame.to_dict("records"):
        session_date = str(row["session_date"])
        if daily_net[session_date] <= -daily_loss_limit:
            continue
        side = str(row["side"])
        entry = float(row["entry"])
        exit_price = float(row["exit"])
        if side == "long":
            stressed_entry = entry + scenario.entry_adverse_per_share
            stressed_exit = exit_price - scenario.exit_adverse_per_share
            gross = stressed_exit - stressed_entry
        elif side == "short":
            stressed_entry = entry - scenario.entry_adverse_per_share
            stressed_exit = exit_price + scenario.exit_adverse_per_share
            gross = stressed_entry - stressed_exit
        else:
            raise ValueError(f"Unknown side {side}")
        shares = int(row["shares"])
        commission_per_share = 2.0 * scenario.commission_per_share_side
        net_per_share = gross - commission_per_share
        net_pnl = net_per_share * shares
        daily_net[session_date] += net_pnl
        out = dict(row)
        out.update(
            {
                "stress_entry": round(stressed_entry, 6),
                "stress_exit": round(stressed_exit, 6),
                "stress_gross_per_share": round(gross, 6),
                "stress_commission_per_share": round(commission_per_share, 6),
                "stress_net_per_share": round(net_per_share, 6),
                "stress_net_pnl": round(net_pnl, 6),
                "stress_scenario": scenario.key,
            }
        )
        rows.append(out)
    return rows


def summarize_scopes(rows: list[dict[str, Any]], split_date: str, recent_start: date) -> dict[str, dict[str, Any]]:
    return {
        "all": summarize_rows(rows),
        "validation": summarize_rows([row for row in rows if str(row["session_date"]) >= split_date]),
        "recent": summarize_rows([row for row in rows if date.fromisoformat(str(row["session_date"])) >= recent_start]),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_net_per_share": 0.0,
            "total_net_pnl": 0.0,
            "profit_factor": 0.0,
            "payoff_ratio": 0.0,
            "worst_day": 0.0,
            "max_drawdown": 0.0,
            "time_exit_pct": 0.0,
            "target_exit_pct": 0.0,
            "stop_exit_pct": 0.0,
        }
    pnl = [float(row["stress_net_pnl"]) for row in rows]
    net_per_share = [float(row["stress_net_per_share"]) for row in rows]
    wins = [value for value in pnl if value > 0]
    losses = [value for value in pnl if value <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(str(row["outcome"]) for row in rows)
    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0
    for row in rows:
        daily[str(row["session_date"])] += float(row["stress_net_pnl"])
        equity += float(row["stress_net_pnl"])
        peak = max(peak, equity)
        max_drawdown = min(max_drawdown, equity - peak)
    return {
        "trades": len(rows),
        "win_rate": len(wins) / len(rows),
        "avg_net_per_share": sum(net_per_share) / len(net_per_share),
        "total_net_pnl": sum(pnl),
        "profit_factor": sum(wins) / (-sum(losses)) if losses else (999999.0 if wins else 0.0),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "worst_day": min([0.0, *daily.values()]),
        "max_drawdown": max_drawdown,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(rows),
        "target_exit_pct": outcomes.get("target", 0) / len(rows),
        "stop_exit_pct": outcomes.get("stop", 0) / len(rows),
    }


def flatten_metrics(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for prefix, row in metrics.items():
        for key, value in row.items():
            out[f"{prefix}_{key}"] = round(value, 6) if isinstance(value, float) else value
    return out


def pass_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    flags = {
        "pass_all_trades": int(row["all_trades"]) >= args.min_validation_trades,
        "pass_all_win": float(row["all_win_rate"]) >= args.target_win_rate,
        "pass_all_pnl": float(row["all_total_net_pnl"]) > 0.0,
        "pass_all_worst_day": float(row["all_worst_day"]) >= -args.daily_loss_limit - 1e-6,
        "pass_validation_trades": int(row["validation_trades"]) >= args.min_validation_trades,
        "pass_validation_win": float(row["validation_win_rate"]) >= args.target_win_rate,
        "pass_validation_pnl": float(row["validation_total_net_pnl"]) > 0.0,
        "pass_validation_worst_day": float(row["validation_worst_day"]) >= -args.daily_loss_limit - 1e-6,
        "pass_recent_pnl": float(row["recent_total_net_pnl"]) > 0.0,
    }
    flags["stress_pass"] = all(flags.values())
    return flags


def build_loss_attribution(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = ("outcome", "wf_filter_key", "wf_variant", "wf_exit_key", "wf_fold")
    out: list[dict[str, Any]] = []
    for field in fields:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(field, ""))].append(row)
        for key, group in groups.items():
            losses = [row for row in group if float(row["stress_net_pnl"]) <= 0]
            out.append(
                {
                    "group_field": field,
                    "group_value": key,
                    "trades": len(group),
                    "loss_trades": len(losses),
                    "win_rate": round(sum(1 for row in group if float(row["stress_net_pnl"]) > 0) / len(group), 6)
                    if group
                    else 0.0,
                    "total_net_pnl": round(sum(float(row["stress_net_pnl"]) for row in group), 6),
                    "loss_net_pnl": round(sum(float(row["stress_net_pnl"]) for row in losses), 6),
                    "avg_loss_pnl": round(sum(float(row["stress_net_pnl"]) for row in losses) / len(losses), 6)
                    if losses
                    else 0.0,
                }
            )
    out.sort(key=lambda row: (row["loss_net_pnl"], -row["trades"]))
    return out


def build_monthly_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["session_date"])[:7]].append(row)
    out = []
    cumulative = 0.0
    for month in sorted(groups):
        group = groups[month]
        total = round(sum(float(row["stress_net_pnl"]) for row in group), 6)
        cumulative = round(cumulative + total, 6)
        out.append(
            {
                "month": month,
                "trades": len(group),
                "win_rate": round(sum(1 for row in group if float(row["stress_net_pnl"]) > 0) / len(group), 6),
                "total_net_pnl": total,
                "cumulative_net_pnl": cumulative,
            }
        )
    return out


def select_key_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    by_key = {str(row["scenario_key"]): row for row in rows}
    return [by_key[key] for key in keys if key in by_key]


def stress_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["stress_pass"]),
        -float(row["entry_adverse_per_share"]),
        -float(row["exit_adverse_per_share"]),
        -float(row["commission_per_share_side"]),
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Walk-Forward Limit Path Execution Stress",
        "",
        "## Summary",
        "",
        f"- trades: `{summary['trades']}`",
        f"- fold audit: `{summary['fold_audit']}`",
        f"- activation profile: `{summary['activation_profile']}`",
        f"- split date: {summary['split_date']}; recent start: {summary['recent_start']}",
        f"- scenarios: {summary['scenarios']}",
        "",
        "## Key Rows",
        "",
    ]
    rows = summary["key_rows"]
    if rows:
        lines.append(
            "| scenario | stress pass | trades | win | net | valid trades | valid win | valid net | recent win | recent net | worst day |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            lines.append(
                f"| `{row['scenario_key']}` | {row['stress_pass']} | {row['all_trades']} | "
                f"{row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"${row['validation_total_net_pnl']:,.2f} | {row['recent_win_rate']:.1%} | "
                f"${row['recent_total_net_pnl']:,.2f} | ${row['all_worst_day']:,.2f} |"
            )
    else:
        lines.append("No key rows found.")
    lines.extend(
        [
            "",
            "## No-Leak And Stress Rule",
            "",
            "This stress test does not retrain, reselect entries, or change fold decisions. It replays the already selected executed trade list with same share quantities, applies adverse entry/exit fills in the trade's unfavorable direction, recomputes PnL, and stops taking later trades in a day once stressed daily PnL breaches the daily loss limit.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- baseline trade attribution: `{summary['trade_attribution_csv']}`",
            f"- baseline loss attribution: `{summary['loss_attribution_csv']}`",
            f"- baseline monthly PnL: `{summary['monthly_csv']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def safe_name(value: str) -> str:
    return (
        value.replace("|", "_")
        .replace("=", "")
        .replace(".", "p")
        .replace(":", "_")
        .replace("/", "_")
    )


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
