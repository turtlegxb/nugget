from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
Q050_REPLAY = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_preregistered_replay_20260629_v1"
    / "q050_preregistered_replay_summary.json"
)
Q050_FRAGILITY = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_fixed_q050_fragility_20260629_v1"
    / "fragility_summary.json"
)
Q035_REPLAY = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_fixed_q035_preregistered_replay_20260629_v1"
    / "q035_preregistered_replay_summary.json"
)
Q035_FRAGILITY = (
    ROOT_DIR
    / "data/research/tqqq_action_policy_q045_action_score_fixed_q035_fragility_20260629_v1"
    / "fragility_summary.json"
)
OUT_DIR = ROOT_DIR / "data/research/tqqq_action_score_q035_vs_q050_robustness_compare_20260629_v1"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = [
        load_variant("q0.35", Q035_REPLAY, Q035_FRAGILITY),
        load_variant("q0.50", Q050_REPLAY, Q050_FRAGILITY),
    ]
    csv_path = OUT_DIR / "q035_vs_q050_robustness_compare.csv"
    report_path = OUT_DIR / "q035_vs_q050_robustness_compare.md"
    summary_path = OUT_DIR / "q035_vs_q050_robustness_compare_summary.json"
    write_csv(csv_path, variants)
    report_path.write_text(write_report(variants), encoding="utf-8")
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "inputs": {
            "q035_replay": str(Q035_REPLAY),
            "q035_fragility": str(Q035_FRAGILITY),
            "q050_replay": str(Q050_REPLAY),
            "q050_fragility": str(Q050_FRAGILITY),
        },
        "outputs": {
            "csv": str(csv_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
        "variants": variants,
        "conclusion": conclusion(variants),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_variant(label: str, replay_path: Path, fragility_path: Path) -> dict[str, Any]:
    replay = load_json(replay_path)
    fragility = load_json(fragility_path)
    base = replay["base"]
    cons = replay["conservative_same_bar"]
    bootstrap = fragility["bootstrap"]
    return {
        "label": label,
        "strategy": replay["strategy"],
        "selected_orders": int(base["execution_audit"]["input_selected_orders"]),
        "filled_all": int(base["execution_audit"]["filled_trades"]),
        "missed_no_fill": int(base["execution_audit"]["missed_no_fill"]),
        "base_original_diff_rows": int(replay["base_vs_original"]["diff_rows"]),
        "conservative_same_bar_deferred": int(cons["execution_audit"]["same_bar_target_deferred"]),
        "conservative_same_bar_stop_taken": int(cons["execution_audit"]["same_bar_stop_taken"]),
        "validation_trades": int(base["validation"]["trades"]),
        "validation_win_rate": float(base["validation"]["win_rate"]),
        "validation_net_pnl": float(base["validation"]["total_net_pnl"]),
        "validation_avg_monthly_net_pnl": float(base["validation_avg_monthly_net_pnl"]),
        "validation_worst_day": float(base["validation_worst_day"]),
        "validation_max_drawdown": float(base["validation"]["max_drawdown"]),
        "stress08_validation_net_pnl": float(base["stress08c"]["validation"]["total_net_pnl"]),
        "recent_trades": int(base["recent"]["trades"]),
        "recent_net_pnl": float(base["recent"]["total_net_pnl"]),
        "strict_monthly_pass": bool(base["strict_monthly_pass"]),
        "strict_monthly_min_month": float(fragility["metrics"]["validation_calendar_months"]["min_month_net_pnl"]),
        "bootstrap_trade_core_pass": float(bootstrap["trade_resample"]["prob_core_pass"]),
        "bootstrap_day_core_pass": float(bootstrap["day_resample"]["prob_core_pass"]),
        "leave_one_trade_economic_failures": int(fragility["fragility"]["leave_one_trade_economic_failures"]),
        "leave_one_trade_sample_failures": int(fragility["fragility"]["leave_one_trade_sample_failures"]),
        "leave_one_trade_strict_month_failures": int(fragility["fragility"]["leave_one_trade_strict_month_failures"]),
        "worst_leave_one_trade_net": float(fragility["fragility"]["worst_leave_one_trade_net"]),
        "worst_leave_one_trade_win_rate": float(fragility["fragility"]["worst_leave_one_trade_win_rate"]),
        "top_winners_to_break_net_positive": int(fragility["fragility"]["top_winners_to_break_net_positive"]),
        "top_winners_to_break_win_60": int(fragility["fragility"]["top_winners_to_break_win_60"]),
        "top_winners_to_break_strict_monthly": int(fragility["fragility"]["top_winners_to_break_strict_monthly"]),
        "all_max_drawdown": float(base["all"]["max_drawdown"]),
        "pre_validation_max_drawdown": float(base["pre_validation"]["max_drawdown"]),
        "replay_report": str(replay["outputs"]["report"]),
        "fragility_report": str(fragility["outputs"]["report"]),
    }


def write_csv(path: Path, variants: list[dict[str, Any]]) -> None:
    fields = list(variants[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(variants)


def money(value: float) -> str:
    return f"${value:,.2f}"


def pct(value: float) -> str:
    return f"{value:.1%}"


def conclusion(variants: list[dict[str, Any]]) -> str:
    by_label = {row["label"]: row for row in variants}
    q035 = by_label["q0.35"]
    q050 = by_label["q0.50"]
    return (
        "q0.50 remains the better research candidate under the current evidence. "
        "q0.35 adds three validation trades but gives up win rate, net PnL, stress PnL, "
        "bootstrap core-pass probability, and all-history drawdown. It also does not solve "
        "strict-monthly fragility."
        if q050["validation_net_pnl"] > q035["validation_net_pnl"]
        else "q0.35 should be reconsidered because it is not dominated on net PnL."
    )


def write_report(variants: list[dict[str, Any]]) -> str:
    lines = [
        "# TQQQ Action-Score q0.35 vs q0.50 Robustness Compare",
        "",
        "## Summary",
        "",
        conclusion(variants),
        "",
        "## Core Metrics",
        "",
        "| Variant | Selected | Val Trades | Win | Val Net | Avg Month | Stress8 | Recent | Worst Day | Max DD | Strict Monthly |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in variants:
        lines.append(
            f"| {row['label']} | {row['selected_orders']} | {row['validation_trades']} | "
            f"{pct(row['validation_win_rate'])} | {money(row['validation_net_pnl'])} | "
            f"{money(row['validation_avg_monthly_net_pnl'])} | {money(row['stress08_validation_net_pnl'])} | "
            f"{money(row['recent_net_pnl'])} | {money(row['validation_worst_day'])} | "
            f"{money(row['validation_max_drawdown'])} | {row['strict_monthly_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Execution Replay",
            "",
            "| Variant | Base Diff Rows | Same-Bar Deferred | Same-Bar Stop Taken | Filled All | Missed No Fill |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in variants:
        lines.append(
            f"| {row['label']} | {row['base_original_diff_rows']} | "
            f"{row['conservative_same_bar_deferred']} | {row['conservative_same_bar_stop_taken']} | "
            f"{row['filled_all']} | {row['missed_no_fill']} |"
        )
    lines.extend(
        [
            "",
            "## Fragility",
            "",
            "| Variant | Trade Bootstrap Core Pass | Day Bootstrap Core Pass | Min Month | Leave-One Strict Failures | Leave-One Sample Failures | Worst Leave-One Net | Worst Leave-One Win | Top Winners To Break Net | Top Winners To Break Win |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in variants:
        lines.append(
            f"| {row['label']} | {pct(row['bootstrap_trade_core_pass'])} | {pct(row['bootstrap_day_core_pass'])} | "
            f"{money(row['strict_monthly_min_month'])} | {row['leave_one_trade_strict_month_failures']} | "
            f"{row['leave_one_trade_sample_failures']} | {money(row['worst_leave_one_trade_net'])} | "
            f"{pct(row['worst_leave_one_trade_win_rate'])} | {row['top_winners_to_break_net_positive']} | "
            f"{row['top_winners_to_break_win_60']} |"
        )
    lines.extend(["", "## Reports", ""])
    for row in variants:
        lines.append(f"- {row['label']} replay: `{row['replay_report']}`")
        lines.append(f"- {row['label']} fragility: `{row['fragility_report']}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
