from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "uvxy_pre60_closepos_gate_fill2c_part100pct_minfill1_exitadv3c_trades.csv"
)
DEFAULT_STRESS = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_summary.csv"
)
DEFAULT_ZERO_LOW_STRESS = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "open_path_gate_manufacturing_stress_summary.csv"
)
DEFAULT_LIVE_AUDIT = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_live_fill_audit_v1/live_fill_policy_audit.csv"
DEFAULT_DEPLOYMENT_GATES = ROOT_DIR / "data/research/tqqq_lowdd_patient1c_strategy_package_v2/deployment_gates.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_lowdd_patient1c_risk_control_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a risk-control card for the current TQQQ low-DD patient1c strategy.")
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--stress", type=Path, default=DEFAULT_STRESS)
    parser.add_argument("--zero-low-stress", type=Path, default=DEFAULT_ZERO_LOW_STRESS)
    parser.add_argument("--live-audit", type=Path, default=DEFAULT_LIVE_AUDIT)
    parser.add_argument("--deployment-gates", type=Path, default=DEFAULT_DEPLOYMENT_GATES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trades = pd.read_csv(args.trades)
    stress = pd.read_csv(args.stress)
    zero_stress = pd.read_csv(args.zero_low_stress)
    live = pd.read_csv(args.live_audit)
    gates = pd.read_csv(args.deployment_gates)

    trade_stats = summarize_trades(trades)
    stress_rows = stress_reference(stress, zero_stress)
    live_rows = live.to_dict("records")
    gate_rows = gates.to_dict("records")
    rules = build_rules(trade_stats, live_rows, stress_rows)

    card_path = args.out_dir / "risk_control_card.md"
    rules_path = args.out_dir / "risk_control_rules.csv"
    summary_path = args.out_dir / "risk_control_summary.json"

    pd.DataFrame(rules).to_csv(rules_path, index=False)
    summary = {
        "trades": str(args.trades),
        "stress": str(args.stress),
        "zero_low_stress": str(args.zero_low_stress),
        "live_audit": str(args.live_audit),
        "deployment_gates": str(args.deployment_gates),
        "out_dir": str(args.out_dir),
        "trade_stats": trade_stats,
        "stress_reference": stress_rows,
        "live_policy_audit": live_rows,
        "deployment_gates": gate_rows,
        "rules": rules,
        "outputs": {
            "card": str(card_path),
            "rules_csv": str(rules_path),
            "summary_json": str(summary_path),
        },
        "audit": {
            "uses_current_selected_trades": True,
            "uses_existing_manufacturing_stress": True,
            "uses_live_fill_audit_thresholds": True,
            "does_not_retrain_or_reselect_strategy": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_card(card_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    trades = trades.copy()
    trades["session_date"] = trades["session_date"].astype(str)
    pnl = pd.to_numeric(trades["net_pnl"], errors="coerce").fillna(0.0)
    daily = trades.assign(net_pnl=pnl).groupby("session_date", as_index=False)["net_pnl"].sum()
    if "equity_after" in trades.columns:
        equity = pd.to_numeric(trades["equity_after"], errors="coerce").ffill()
        drawdown = equity - equity.cummax()
        max_drawdown = float(drawdown.min()) if len(drawdown.dropna()) else 0.0
    else:
        cumulative = pnl.cumsum()
        drawdown = cumulative - cumulative.cummax()
        max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0
    loss_streak = max_streak(pnl < 0)
    daily_loss_streak = max_streak(daily["net_pnl"] < 0)
    return {
        "trades": int(len(trades)),
        "days": int(len(daily)),
        "win_rate": round(float((pnl > 0).mean()), 6) if len(pnl) else math.nan,
        "total_net_pnl": round(float(pnl.sum()), 4),
        "worst_trade": round(float(pnl.min()), 4) if len(pnl) else math.nan,
        "worst_day": round(float(daily["net_pnl"].min()), 4) if len(daily) else math.nan,
        "max_drawdown": round(max_drawdown, 4),
        "max_consecutive_losing_trades": int(loss_streak),
        "max_consecutive_losing_days": int(daily_loss_streak),
        "daily_loss_watch": 150.0,
        "daily_stop_new_orders": 250.0,
        "daily_hard_stop": 500.0,
        "drawdown_watch": 250.0,
        "drawdown_defense": 350.0,
        "drawdown_stop": 500.0,
    }


def stress_reference(stress: pd.DataFrame, zero_stress: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scenarios = (
        "fill1c|part100pct|minfill1|exitadv3c",
        "fill2c|part100pct|minfill1|exitadv3c",
        "fill3c|part100pct|minfill1|exitadv3c",
        "fill5c|part100pct|minfill1|exitadv3c",
    )
    if "variant" in stress.columns:
        variants = (
            ("current_uvxy_pre60_gate", "uvxy_pre60_closepos_gate"),
            ("baseline_low02_no_gate", "baseline_low02"),
        )
        for label, variant in variants:
            variant_frame = stress[stress["variant"].astype(str) == variant]
            for scenario in scenarios:
                found = variant_frame[variant_frame["scenario_key"].astype(str) == scenario]
                if found.empty:
                    continue
                item = found.iloc[0]
                rows.append(stress_row(label, item))
        return rows
    for label, frame in (("current_primary", stress), ("zero_low_min50", zero_stress)):
        for scenario in scenarios:
            found = frame[frame["scenario_key"].astype(str) == scenario]
            if found.empty:
                continue
            item = found.iloc[0]
            rows.append(stress_row(label, item))
    return rows


def stress_row(label: str, item: pd.Series) -> dict[str, Any]:
    return {
        "variant": label,
        "scenario_key": str(item["scenario_key"]),
        "validation_trades": int(item["validation_trades"]),
        "validation_win_rate": round(float(item["validation_win_rate"]), 6),
        "validation_total_net_pnl": round(float(item["validation_total_net_pnl"]), 4),
        "validation_max_drawdown": round(float(item["validation_max_drawdown"]), 4),
        "recent_total_net_pnl": round(float(item["recent_total_net_pnl"]), 4),
        "manufacturing_pass": bool(item["manufacturing_pass"]),
    }


def build_rules(
    stats: dict[str, Any],
    live_rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    primary = next((row for row in live_rows if row.get("paper_policy") == "original_patient_1c"), {})
    if not primary:
        primary = next((row for row in live_rows if row.get("paper_policy") == "original_limit"), {})
    queue_threshold = float(primary.get("queue_miss_warning_threshold", 0.13695652173913042))
    return [
        {
            "rule_id": "normal",
            "trigger": "all deployment gates pass and no risk trigger active",
            "action": "paper trade current primary: original_patient_1c with UVXY pre60 gate",
            "threshold": "",
            "evidence": (
                f"current hard-stress sample {stats['trades']} trades, "
                f"{stats['win_rate']:.1%} win, ${stats['total_net_pnl']:,.2f}"
            ),
        },
        {
            "rule_id": "daily_loss_watch",
            "trigger": "realized intraday PnL <= -$150",
            "action": "do not increase risk; allow only full-tier signals already planned",
            "threshold": f"{stats['daily_loss_watch']:.0f}",
            "evidence": f"historical worst day ${stats['worst_day']:,.2f}",
        },
        {
            "rule_id": "daily_stop_new_orders",
            "trigger": "realized intraday PnL <= -$250",
            "action": "stop submitting new orders for the day",
            "threshold": f"{stats['daily_stop_new_orders']:.0f}",
            "evidence": "about 2x historical worst day, below existing hard daily loss cap",
        },
        {
            "rule_id": "daily_hard_stop",
            "trigger": "realized intraday PnL <= -$500",
            "action": "hard stop; cancel resting orders and require manual review",
            "threshold": f"{stats['daily_hard_stop']:.0f}",
            "evidence": "matches current replay daily-loss-limit parameter",
        },
        {
            "rule_id": "loss_streak_defense",
            "trigger": "3 consecutive filled losing trades or 3 consecutive losing days",
            "action": "next session: zero-low defense mode; no low-tier orders",
            "threshold": "3",
            "evidence": (
                f"historical max losing trade streak {stats['max_consecutive_losing_trades']}; "
                f"max losing day streak {stats['max_consecutive_losing_days']}"
            ),
        },
        {
            "rule_id": "drawdown_watch",
            "trigger": "live peak-to-trough drawdown <= -$250",
            "action": "pause downscaled/tiny-size orders; continue only if live fills are clean",
            "threshold": f"{stats['drawdown_watch']:.0f}",
            "evidence": f"current hard-stress max DD ${stats['max_drawdown']:,.2f}",
        },
        {
            "rule_id": "drawdown_defense",
            "trigger": "live peak-to-trough drawdown <= -$350",
            "action": "stop paper promotion clock; require gate/size review",
            "threshold": f"{stats['drawdown_defense']:.0f}",
            "evidence": "beyond current gate hard-stress envelope, inside failed 5c stress territory",
        },
        {
            "rule_id": "drawdown_stop",
            "trigger": "live peak-to-trough drawdown <= -$500",
            "action": "stop strategy and require model/execution review",
            "threshold": f"{stats['drawdown_stop']:.0f}",
            "evidence": "beyond tested primary and defensive stress envelope",
        },
        {
            "rule_id": "queue_miss_warning",
            "trigger": "live orders >=20, live touched >=5, touched-but-unfilled rate > queue warning threshold",
            "action": "keep patient1c but reduce submitted size and review limit distance",
            "threshold": f"{queue_threshold:.3%}",
            "evidence": "historical touch-only ambiguity plus 5 percentage points",
        },
        {
            "rule_id": "queue_miss_defense",
            "trigger": "live orders >=20, live touched >=5, touched-but-unfilled rate > warning threshold + 5pp",
            "action": "stop submitting downscaled gate orders until fill audit recovers",
            "threshold": f"{queue_threshold + 0.05:.3%}",
            "evidence": "queue deterioration plus weak low-tier payoff is adverse selection",
        },
        {
            "rule_id": "entry_adverse_warning",
            "trigger": "avg live entry adverse > 1.0c/share",
            "action": "do not increase limit aggressiveness; test patient placement first",
            "threshold": "1.0c",
            "evidence": "current gate passes 1c/2c fill-through with exit adverse 3c, but fails 3c/5c trade-through",
        },
    ]


def max_streak(values: pd.Series) -> int:
    best = 0
    current = 0
    for value in values:
        if bool(value):
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def write_card(path: Path, summary: dict[str, Any]) -> None:
    stats = summary["trade_stats"]
    lines = [
        "# TQQQ Risk-Control Card",
        "",
        "## Decision",
        "",
        "The strategy remains paper-ready, not production-ready: model gates pass, but live fill gates are still pending.",
        "",
        "Use risk controls as manufacturing controls. The question is not only whether the signal is right; it is whether the orders can be manufactured without queue loss and adverse selection.",
        "",
        "## Hard-Stress Evidence",
        "",
        f"- trades: {stats['trades']}",
        f"- win rate: {stats['win_rate']:.1%}",
        f"- net PnL: ${stats['total_net_pnl']:,.2f}",
        f"- worst trade: ${stats['worst_trade']:,.2f}",
        f"- worst day: ${stats['worst_day']:,.2f}",
        f"- max consecutive losing trades: {stats['max_consecutive_losing_trades']}",
        f"- max consecutive losing days: {stats['max_consecutive_losing_days']}",
        "",
        "## Operating States",
        "",
        "| state | action |",
        "|---|---|",
        "| normal | paper trade current UVXY pre60 gate with original_patient_1c placement |",
        "| watch | stop increasing size; audit downscaled gate orders separately |",
        "| defense | reduce/stop tiny-size and downscaled orders until live fills are clean |",
        "| stop | cancel new orders and require review |",
        "",
        "## Rules",
        "",
        "| rule | trigger | action | threshold |",
        "|---|---|---|---:|",
    ]
    for row in summary["rules"]:
        lines.append(f"| `{row['rule_id']}` | {row['trigger']} | {row['action']} | {row['threshold']} |")
    lines.extend(
        [
            "",
            "## Stress Reference",
            "",
            "| variant | scenario | validation trades | validation win | validation net | validation DD | pass |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary["stress_reference"]:
        lines.append(
            f"| `{row['variant']}` | `{row['scenario_key']}` | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['validation_max_drawdown']:,.2f} | {str(row['manufacturing_pass']).lower()} |"
        )
    lines.extend(
        [
            "",
            "## Deployment Gates",
            "",
            "| gate | status | observed | expected |",
            "|---|---|---:|---|",
        ]
    )
    for row in summary["deployment_gates"]:
        lines.append(f"| `{row['gate']}` | {row['status']} | {row['observed']} | {row['expected']} |")
    lines.extend(
        [
            "",
            "## Files",
            "",
        ]
    )
    for label, output_path in summary["outputs"].items():
        lines.append(f"- {label}: `{output_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
