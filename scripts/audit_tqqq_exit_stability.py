from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from optimize_tqqq_cutoff_exit_layer import (  # noqa: E402
    DEFAULT_THROUGH_ENTRIES,
    DEFAULT_TOUCH_ENTRIES,
    ExitSpec,
    price_events,
    read_entries,
    simulate_raw_events,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_exit_stability_audit"

VARIANTS = {
    "baseline": ExitSpec(1.00, 0.30, 70, 40, 0.20, 999.0, 0.0, 999.0),
    "selected": ExitSpec(1.20, 0.30, 70, 50, 0.30, 999.0, 0.0, 999.0),
    "fallback_timeexit": ExitSpec(1.20, 0.30, 70, 40, 0.30, 999.0, 0.0, 999.0),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit month/regime stability for the TQQQ cutoff exit variants."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--touch-entries", type=Path, default=DEFAULT_TOUCH_ENTRIES)
    parser.add_argument("--through-entries", type=Path, default=DEFAULT_THROUGH_ENTRIES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--adverse-cents", default="0,0.03")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    adverse_values = parse_float_csv(args.adverse_cents)
    session_regimes = build_session_regimes(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        ("touch", args.touch_entries),
        ("through_0p01", args.through_entries),
    ]
    overall_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    red_flags: list[dict[str, Any]] = []
    export_paths: dict[str, str] = {}

    for entry_case, path in inputs:
        entries = read_entries(path)
        for variant_name, spec in VARIANTS.items():
            raw_events = simulate_raw_events(entries, sessions, spec)
            for adverse in adverse_values:
                strategy_key = (
                    f"tqqq_exit_stability|{entry_case}|{variant_name}|"
                    f"{spec.key()}|all_exit_adv={adverse:.2f}"
                )
                trades = price_events(
                    raw_events,
                    args,
                    strategy_key=strategy_key,
                    adverse_per_share=adverse,
                )
                enrich_trades(trades, session_regimes, variant_name, entry_case)
                overall = summarize_with_identity(
                    trades,
                    variant_name,
                    entry_case,
                    spec,
                    adverse,
                    split_date,
                    recent_start,
                )
                overall_rows.append(overall)
                monthly_rows.extend(group_rows(trades, "month", variant_name, entry_case, spec, adverse))
                regime_rows.extend(group_rows(trades, "vol_regime", variant_name, entry_case, spec, adverse))
                red_flags.extend(find_red_flags(trades, variant_name, entry_case, spec, adverse, overall))
                if adverse in {0.0, 0.03}:
                    stem = safe_file_stem(f"{entry_case}_{variant_name}_{spec.key()}_adv{adverse:.2f}")
                    export_path = args.out_dir / f"{stem}_trades.csv"
                    write_rows(export_path, trades)
                    export_paths[f"{entry_case}|{variant_name}|adv{adverse:.2f}"] = str(export_path)

    overall_rows.sort(key=lambda row: (row["entry_case"], row["adverse_per_share"], row["variant"]))
    monthly_rows.sort(key=lambda row: (row["entry_case"], row["adverse_per_share"], row["month"], row["variant"]))
    regime_rows.sort(key=lambda row: (row["entry_case"], row["adverse_per_share"], row["vol_regime"], row["variant"]))
    red_flags.sort(key=lambda row: (row["severity"], row["entry_case"], row["variant"], row["scope"]), reverse=True)

    overall_path = args.out_dir / "exit_stability_overall.csv"
    monthly_path = args.out_dir / "exit_stability_monthly.csv"
    regime_path = args.out_dir / "exit_stability_vol_regime.csv"
    red_flags_path = args.out_dir / "exit_stability_red_flags.csv"
    write_rows(overall_path, overall_rows)
    write_rows(monthly_path, monthly_rows)
    write_rows(regime_path, regime_rows)
    write_rows(red_flags_path, red_flags)

    report_path = args.out_dir / "exit_stability_audit_report.md"
    write_report(
        report_path,
        args,
        overall_rows,
        monthly_rows,
        regime_rows,
        red_flags,
        export_paths,
        split_date,
        recent_start,
        session_regimes,
    )
    summary = {
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "overall_csv": str(overall_path),
        "monthly_csv": str(monthly_path),
        "regime_csv": str(regime_path),
        "red_flags_csv": str(red_flags_path),
        "report": str(report_path),
        "export_paths": export_paths,
        "overall_rows": overall_rows,
        "red_flags": red_flags[:20],
    }
    (args.out_dir / "exit_stability_audit_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_session_regimes(sessions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for session_date, session in sessions.items():
        open_price = float(session.open[0])
        close_price = float(session.close[-1])
        high_price = max(float(value) for value in session.high)
        low_price = min(float(value) for value in session.low)
        returns = [
            math.log(float(session.close[index]) / float(session.close[index - 1]))
            for index in range(1, len(session))
            if float(session.close[index - 1]) > 0 and float(session.close[index]) > 0
        ]
        mean_return = sum(returns) / len(returns) if returns else 0.0
        variance = (
            sum((value - mean_return) ** 2 for value in returns) / max(1, len(returns) - 1)
            if len(returns) > 1
            else 0.0
        )
        realized_vol = math.sqrt(variance) * math.sqrt(len(returns)) if returns else 0.0
        range_pct = (high_price - low_price) / open_price if open_price else 0.0
        day_return = (close_price - open_price) / open_price if open_price else 0.0
        rows.append(
            {
                "session_date": session_date,
                "range_pct": range_pct,
                "realized_vol": realized_vol,
                "day_return": day_return,
            }
        )
    frame = pd.DataFrame(rows)
    low_cut = float(frame["range_pct"].quantile(1 / 3))
    high_cut = float(frame["range_pct"].quantile(2 / 3))
    regimes: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        range_pct = float(row["range_pct"])
        if range_pct <= low_cut:
            vol_regime = "low_range"
        elif range_pct <= high_cut:
            vol_regime = "mid_range"
        else:
            vol_regime = "high_range"
        regimes[str(row["session_date"])] = {
            **row,
            "vol_regime": vol_regime,
            "range_low_cut": low_cut,
            "range_high_cut": high_cut,
        }
    return regimes


def enrich_trades(
    trades: list[dict[str, Any]],
    session_regimes: dict[str, dict[str, Any]],
    variant_name: str,
    entry_case: str,
) -> None:
    for row in trades:
        session_date = str(row["session_date"])
        regime = session_regimes.get(session_date, {})
        row["variant"] = variant_name
        row["entry_case"] = entry_case
        row["month"] = session_date[:7]
        row["vol_regime"] = regime.get("vol_regime", "unknown")
        row["session_range_pct"] = regime.get("range_pct", "")
        row["session_realized_vol"] = regime.get("realized_vol", "")
        row["session_day_return"] = regime.get("day_return", "")


def summarize_with_identity(
    trades: list[dict[str, Any]],
    variant_name: str,
    entry_case: str,
    spec: ExitSpec,
    adverse: float,
    split_date: str,
    recent_start: date,
) -> dict[str, Any]:
    row = {
        "variant": variant_name,
        "entry_case": entry_case,
        "spec_key": spec.key(),
        "adverse_per_share": adverse,
        **flatten_scoped_metrics(
            {
                "all": summarize_subset(trades),
                "validation": summarize_subset([trade for trade in trades if str(trade["session_date"]) >= split_date]),
                "recent": summarize_subset(
                    [trade for trade in trades if date.fromisoformat(str(trade["session_date"])) >= recent_start]
                ),
            }
        ),
    }
    row.update(goal_checks(row))
    row.update(stability_checks(trades))
    return row


def group_rows(
    trades: list[dict[str, Any]],
    group_key: str,
    variant_name: str,
    entry_case: str,
    spec: ExitSpec,
    adverse: float,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        grouped[str(trade[group_key])].append(trade)
    rows = []
    for group_value, group_trades in grouped.items():
        metrics = summarize_subset(group_trades)
        rows.append(
            {
                "variant": variant_name,
                "entry_case": entry_case,
                "spec_key": spec.key(),
                "adverse_per_share": adverse,
                group_key: group_value,
                **metrics,
            }
        )
    return rows


def summarize_subset(trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "total_net_pnl": 0.0,
            "worst_day": 0.0,
            "time_exit_pct": 0.0,
            "profit_factor": 0.0,
            "avg_net_pnl": 0.0,
            "outcomes": "{}",
        }
    wins = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) > 0]
    losses = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = -sum(losses) / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(str(row["outcome"]) for row in trades)
    for row in trades:
        daily[str(row["session_date"])] += float(row["net_pnl"])
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "total_net_pnl": sum(float(row["net_pnl"]) for row in trades),
        "worst_day": min([0.0, *daily.values()]) if daily else 0.0,
        "time_exit_pct": outcomes.get("time_exit", 0) / len(trades),
        "profit_factor": sum(wins) / (-sum(losses)) if losses else (999999.0 if wins else 0.0),
        "avg_net_pnl": sum(float(row["net_pnl"]) for row in trades) / len(trades),
        "outcomes": json.dumps(dict(outcomes), sort_keys=True),
    }


def flatten_scoped_metrics(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for scope, subset in metrics.items():
        for key, value in subset.items():
            row[f"{scope}_{key}"] = value
    return row


def goal_checks(row: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "pass_all_win": float(row.get("all_win_rate", 0.0)) >= 0.60,
        "pass_all_payoff": float(row.get("all_payoff_ratio", 0.0)) > 1.0,
        "pass_all_pnl": float(row.get("all_total_net_pnl", 0.0)) > 0.0,
        "pass_all_worst_day": float(row.get("all_worst_day", 0.0)) >= -490.0,
        "pass_all_time_exit": float(row.get("all_time_exit_pct", 0.0)) < 0.20,
        "pass_validation_win": float(row.get("validation_win_rate", 0.0)) >= 0.60,
        "pass_validation_payoff": float(row.get("validation_payoff_ratio", 0.0)) > 1.0,
        "pass_validation_pnl": float(row.get("validation_total_net_pnl", 0.0)) > 0.0,
        "pass_validation_worst_day": float(row.get("validation_worst_day", 0.0)) >= -490.0,
        "pass_recent_win": float(row.get("recent_win_rate", 0.0)) >= 0.60,
        "pass_recent_payoff": float(row.get("recent_payoff_ratio", 0.0)) > 1.0,
        "pass_recent_pnl": float(row.get("recent_total_net_pnl", 0.0)) > 0.0,
        "pass_recent_worst_day": float(row.get("recent_worst_day", 0.0)) >= -490.0,
    }
    return {**checks, "goal_shape_pass": all(checks.values())}


def stability_checks(trades: list[dict[str, Any]]) -> dict[str, Any]:
    by_month: dict[str, float] = defaultdict(float)
    for trade in trades:
        by_month[str(trade["month"])] += float(trade["net_pnl"])
    monthly_values = list(by_month.values())
    positive_months = sum(1 for value in monthly_values if value > 0)
    negative_months = sum(1 for value in monthly_values if value < 0)
    total = sum(monthly_values)
    top_month = max(monthly_values) if monthly_values else 0.0
    top_month_concentration = top_month / total if total > 0 else 0.0
    return {
        "months": len(monthly_values),
        "positive_months": positive_months,
        "negative_months": negative_months,
        "positive_month_rate": positive_months / len(monthly_values) if monthly_values else 0.0,
        "worst_month": min([0.0, *monthly_values]) if monthly_values else 0.0,
        "best_month": top_month,
        "top_month_concentration": top_month_concentration,
    }


def find_red_flags(
    trades: list[dict[str, Any]],
    variant_name: str,
    entry_case: str,
    spec: ExitSpec,
    adverse: float,
    overall: dict[str, Any],
) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    if float(overall["all_time_exit_pct"]) >= 0.18:
        flags.append(flag_row(variant_name, entry_case, spec, adverse, "all", 2, "time_exit_near_ceiling", overall["all_time_exit_pct"]))
    if float(overall["recent_win_rate"]) <= 0.60:
        flags.append(flag_row(variant_name, entry_case, spec, adverse, "recent", 2, "recent_win_at_floor", overall["recent_win_rate"]))
    if float(overall["top_month_concentration"]) >= 0.25:
        flags.append(
            flag_row(
                variant_name,
                entry_case,
                spec,
                adverse,
                "monthly",
                1,
                "top_month_concentration",
                overall["top_month_concentration"],
            )
        )

    month_rows = group_rows(trades, "month", variant_name, entry_case, spec, adverse)
    for row in month_rows:
        if int(row["trades"]) >= 5 and float(row["total_net_pnl"]) < 0:
            flags.append(
                flag_row(
                    variant_name,
                    entry_case,
                    spec,
                    adverse,
                    str(row["month"]),
                    3,
                    "negative_month_with_5plus_trades",
                    row["total_net_pnl"],
                )
            )
        elif float(row["total_net_pnl"]) < 0:
            flags.append(
                flag_row(
                    variant_name,
                    entry_case,
                    spec,
                    adverse,
                    str(row["month"]),
                    1,
                    "negative_thin_month",
                    row["total_net_pnl"],
                )
            )

    regime_rows = group_rows(trades, "vol_regime", variant_name, entry_case, spec, adverse)
    for row in regime_rows:
        if int(row["trades"]) >= 20 and float(row["win_rate"]) < 0.55:
            flags.append(
                flag_row(
                    variant_name,
                    entry_case,
                    spec,
                    adverse,
                    str(row["vol_regime"]),
                    2,
                    "weak_regime_win_rate",
                    row["win_rate"],
                )
            )
        if int(row["trades"]) >= 20 and float(row["time_exit_pct"]) >= 0.25:
            flags.append(
                flag_row(
                    variant_name,
                    entry_case,
                    spec,
                    adverse,
                    str(row["vol_regime"]),
                    2,
                    "regime_time_exit_concentration",
                    row["time_exit_pct"],
                )
            )
    return flags


def flag_row(
    variant_name: str,
    entry_case: str,
    spec: ExitSpec,
    adverse: float,
    scope: str,
    severity: int,
    issue: str,
    value: Any,
) -> dict[str, Any]:
    return {
        "variant": variant_name,
        "entry_case": entry_case,
        "spec_key": spec.key(),
        "adverse_per_share": adverse,
        "scope": scope,
        "severity": severity,
        "issue": issue,
        "value": value,
    }


def write_report(
    path: Path,
    args: argparse.Namespace,
    overall_rows: list[dict[str, Any]],
    monthly_rows: list[dict[str, Any]],
    regime_rows: list[dict[str, Any]],
    red_flags: list[dict[str, Any]],
    export_paths: dict[str, str],
    split_date: str,
    recent_start: date,
    session_regimes: dict[str, dict[str, Any]],
) -> None:
    stress_overall = [row for row in overall_rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    stress_monthly = [row for row in monthly_rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    stress_regime = [row for row in regime_rows if abs(float(row["adverse_per_share"]) - 0.03) < 1e-9]
    cut_sample = next(iter(session_regimes.values()))
    lines = [
        "# TQQQ Exit Stability Audit",
        "",
        f"- data: `{args.data}`",
        f"- touch entries: `{args.touch_entries}`",
        f"- through entries: `{args.through_entries}`",
        f"- split date: {split_date}",
        f"- recent start: {recent_start.isoformat()}",
        "- variants: baseline, selected, fallback_timeexit",
        (
            "- volatility regimes use RTH daily range tertiles: "
            f"low <= {float(cut_sample['range_low_cut']):.2%}, "
            f"mid <= {float(cut_sample['range_high_cut']):.2%}, high above"
        ),
        "",
        "## Overall 3c Stress",
        "",
        "| entry | variant | trades | win | payoff | all net | validation net | recent win | recent net | time_exit | positive months | worst month | top month conc | pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in stress_overall:
        lines.append(overall_table_row(row))

    lines.extend(
        [
            "",
            "## Volatility Regime 3c Stress",
            "",
            "| entry | variant | regime | trades | win | payoff | net PnL | time_exit |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in stress_regime:
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"{row['variant']} | "
            f"{row['vol_regime']} | "
            f"{int(row['trades'])} | "
            f"{float(row['win_rate']):.1%} | "
            f"{float(row['payoff_ratio']):.2f} | "
            f"${float(row['total_net_pnl']):,.2f} | "
            f"{float(row['time_exit_pct']):.1%} |"
        )

    lines.extend(
        [
            "",
            "## Negative Monthly Flags 3c Stress",
            "",
            "| entry | variant | month | trades | win | payoff | net PnL | outcomes |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in stress_monthly:
        if float(row["total_net_pnl"]) >= 0:
            continue
        lines.append(
            "| "
            f"{row['entry_case']} | "
            f"{row['variant']} | "
            f"{row['month']} | "
            f"{int(row['trades'])} | "
            f"{float(row['win_rate']):.1%} | "
            f"{float(row['payoff_ratio']):.2f} | "
            f"${float(row['total_net_pnl']):,.2f} | "
            f"`{row['outcomes']}` |"
        )

    lines.extend(
        [
            "",
            "## Red Flags",
            "",
            "| severity | entry | variant | adverse | scope | issue | value |",
            "| ---: | --- | --- | ---: | --- | --- | ---: |",
        ]
    )
    for row in red_flags[:40]:
        lines.append(
            "| "
            f"{int(row['severity'])} | "
            f"{row['entry_case']} | "
            f"{row['variant']} | "
            f"${float(row['adverse_per_share']):.2f} | "
            f"{row['scope']} | "
            f"{row['issue']} | "
            f"{format_flag_value(row['value'])} |"
        )

    lines.extend(["", "## Exported Trade Files", ""])
    for key, value in sorted(export_paths.items()):
        lines.append(f"- {key}: `{value}`")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The selected rule improves payoff and PnL, but its `time_exit` sits close to the 20% ceiling.",
            "- The fallback rule reduces time-exit pressure by exiting profitable trades earlier, at the cost of lower payoff/PnL.",
            "- `time_exit` is concentrated in low-range sessions; that is a regime-specific manufacturing cost, not just a harmless aggregate statistic.",
            "- The most important practical failure mode is not average PnL; it is whether the strategy becomes dependent on a small number of high-range sessions or one large positive month.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def overall_table_row(row: dict[str, Any]) -> str:
    return (
        "| "
        f"{row['entry_case']} | "
        f"{row['variant']} | "
        f"{int(row['all_trades'])} | "
        f"{float(row['all_win_rate']):.1%} | "
        f"{float(row['all_payoff_ratio']):.2f} | "
        f"${float(row['all_total_net_pnl']):,.2f} | "
        f"${float(row['validation_total_net_pnl']):,.2f} | "
        f"{float(row['recent_win_rate']):.1%} | "
        f"${float(row['recent_total_net_pnl']):,.2f} | "
        f"{float(row['all_time_exit_pct']):.1%} | "
        f"{int(row['positive_months'])}/{int(row['months'])} | "
        f"${float(row['worst_month']):,.2f} | "
        f"{float(row['top_month_concentration']):.1%} | "
        f"{'pass' if row['goal_shape_pass'] else 'fail'} |"
    )


def format_flag_value(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) <= 1:
        return f"{number:.2%}"
    return f"${number:,.2f}"


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def safe_file_stem(value: str) -> str:
    return (
        value.replace("|", "_")
        .replace(".", "p")
        .replace("-", "m")
        .replace("/", "_")
        .replace(":", "")
    )


if __name__ == "__main__":
    raise SystemExit(main())
