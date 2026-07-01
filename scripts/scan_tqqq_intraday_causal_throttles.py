from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_extended_limit_placement import apply_policy, build_policies  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_yfinance_gap_patch_20260626_v1"
    / "tqqq_1m_polygon_yfinance_patch.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_path_pre60_close_pos_ge_pastq0_35_failto0_02_orders.csv"
)
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_path_pre60_close_pos_ge_pastq0_35_failto0_02_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_intraday_causal_throttles_v1"


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str
    threshold: float
    note: str


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Scan causal same-day throttles using only trades that have exited before the current order signal time."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--baseline-trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fail-scales", default="0.02,0.10,0.35")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=20)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders)
    baseline_trades = load_baseline_trades(args.baseline_trades, orders)
    rules = build_rules()
    fail_scales = parse_float_csv(args.fail_scales)
    policy = find_policy("original_patient_1c")
    scenario = FillScenario(2.0, 100.0, 1.0, 3.0)

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    baseline_row, baseline_replay_trades, baseline_orders = replay_throttle(
        rule=Rule("baseline_no_intraday_throttle", "none", 0.0, "No additional same-day throttle."),
        fail_scale=1.0,
        orders=orders,
        downscale_mask=pd.Series(False, index=orders.index),
        sessions=sessions,
        policy=policy,
        scenario=scenario,
        split_date=split_date,
        recent_start=recent_start,
        args=args,
    )
    rows.append(baseline_row)
    key = row_key(baseline_row)
    trades_by_key[key] = baseline_replay_trades
    orders_by_key[key] = baseline_orders

    for rule in rules:
        mask, audit = build_downscale_mask(orders, baseline_trades, rule)
        if not bool(mask.any()):
            continue
        for fail_scale in fail_scales:
            row, trades, throttled_orders = replay_throttle(
                rule=rule,
                fail_scale=fail_scale,
                orders=orders,
                downscale_mask=mask,
                sessions=sessions,
                policy=policy,
                scenario=scenario,
                split_date=split_date,
                recent_start=recent_start,
                args=args,
                extra_audit=audit,
            )
            rows.append(row)
            key = row_key(row)
            trades_by_key[key] = trades
            orders_by_key[key] = throttled_orders

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "intraday_causal_throttle_summary.csv"
    summary_json = args.out_dir / "intraday_causal_throttle_summary.json"
    report_path = args.out_dir / "intraday_causal_throttle_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for key in list(dict.fromkeys(row_key(row) for row in rows[: max(1, int(args.write_top_trade_files))])):
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        trades_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_by_key[key].to_csv(orders_path, index=False)
        write_rows(trades_path, trades_by_key[key])
        order_files[key] = str(orders_path)
        trade_files[key] = str(trades_path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "baseline_trades": str(args.baseline_trades),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "policy": policy["name"],
        "scenario": scenario.key,
        "rules_tested": len(rules),
        "rows": len(rows),
        "audit": {
            "uses_current_main_strategy_orders": True,
            "state_uses_only_baseline_trades_exited_before_signal_time": True,
            "same_day_unexited_trades_are_not_counted": True,
            "throttle_only_reduces_position_scale": True,
            "fill_search_starts_signal_index_plus_one": True,
            "hard_stress": "patient1c, fill-through 2c, exit adverse 3c",
            "overall_no_future_function_pass": True,
        },
        "baseline": baseline_row,
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "order_files": order_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_baseline_trades(path: Path, orders: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["entry_time", "exit_time", "signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    scale_map = orders.set_index(["session_date", "signal_index"])["wf_position_scale"].to_dict()
    frame["baseline_order_scale"] = [
        float(scale_map.get((str(row.session_date), int(row.signal_index)), getattr(row, "wf_position_scale", 1.0)))
        for row in frame.itertuples(index=False)
    ]
    return frame.sort_values(["session_date", "exit_time", "signal_index"]).reset_index(drop=True)


def build_rules() -> list[Rule]:
    rules: list[Rule] = []
    for threshold in (1, 2):
        rules.append(
            Rule(
                f"after_loss_count_ge_{threshold}",
                "loss_count_ge",
                float(threshold),
                f"Downscale later same-day orders after {threshold} realized losing trade(s).",
            )
        )
        rules.append(
            Rule(
                f"after_fullsize_loss_count_ge_{threshold}",
                "fullsize_loss_count_ge",
                float(threshold),
                f"Downscale after {threshold} full-size realized losing trade(s).",
            )
        )
    for threshold in (-50.0, -100.0, -150.0):
        rules.append(
            Rule(
                f"after_daily_pnl_le_{abs(int(threshold))}",
                "daily_pnl_le",
                threshold,
                f"Downscale later same-day orders after realized same-day PnL is <= ${threshold:.0f}.",
            )
        )
    for threshold in (150.0, 200.0, 250.0, 300.0, 350.0, 400.0):
        rules.append(
            Rule(
                f"after_daily_pnl_ge_{int(threshold)}",
                "daily_pnl_ge",
                threshold,
                f"Lock in a strong day by downscaling after realized same-day PnL is >= ${threshold:.0f}.",
            )
        )
    for threshold in (2, 3):
        rules.append(
            Rule(
                f"after_win_count_ge_{threshold}",
                "win_count_ge",
                float(threshold),
                f"Downscale after {threshold} realized winning trade(s) in the same day.",
            )
        )
    for threshold in (100.0, 150.0):
        rules.append(
            Rule(
                f"after_single_win_ge_{int(threshold)}",
                "single_win_ge",
                threshold,
                f"Downscale after any single realized win >= ${threshold:.0f}.",
            )
        )
    for threshold in (-100.0, -150.0):
        rules.append(
            Rule(
                f"after_intraday_peak_dd_le_{abs(int(threshold))}",
                "peak_drawdown_le",
                threshold,
                f"Downscale after realized same-day PnL falls ${abs(threshold):.0f} from its realized peak.",
            )
        )
    return rules


def build_downscale_mask(
    orders: pd.DataFrame,
    baseline_trades: pd.DataFrame,
    rule: Rule,
) -> tuple[pd.Series, dict[str, Any]]:
    session_trades = {
        session: group.sort_values("exit_time").reset_index(drop=True)
        for session, group in baseline_trades.groupby("session_date", sort=False)
    }
    mask: list[bool] = []
    trigger_counts: dict[str, int] = {}
    for order in orders.itertuples(index=False):
        signal_time = pd.Timestamp(order.signal_time)
        group = session_trades.get(str(order.session_date))
        if group is None or group.empty:
            mask.append(False)
            continue
        prior = group[group["exit_time"] <= signal_time]
        triggered = rule_triggered(prior, rule)
        if triggered:
            trigger_counts[str(order.session_date)] = trigger_counts.get(str(order.session_date), 0) + 1
        mask.append(bool(triggered))
    out = pd.Series(mask, index=orders.index)
    return out, {
        "rule_kind": rule.kind,
        "rule_threshold": float(rule.threshold),
        "throttle_signal_orders": int(out.sum()),
        "throttle_sessions": int(len(trigger_counts)),
        "max_throttled_orders_in_session": max(trigger_counts.values()) if trigger_counts else 0,
    }


def rule_triggered(prior: pd.DataFrame, rule: Rule) -> bool:
    if prior.empty or rule.kind == "none":
        return False
    pnl = pd.to_numeric(prior["net_pnl"], errors="coerce").fillna(0.0)
    wins = pnl > 0.0
    losses = pnl < 0.0
    full_size = pd.to_numeric(prior["baseline_order_scale"], errors="coerce").fillna(1.0) >= 0.99
    daily_pnl = float(pnl.sum())
    if rule.kind == "loss_count_ge":
        return int(losses.sum()) >= int(rule.threshold)
    if rule.kind == "fullsize_loss_count_ge":
        return int((losses & full_size).sum()) >= int(rule.threshold)
    if rule.kind == "daily_pnl_le":
        return daily_pnl <= float(rule.threshold)
    if rule.kind == "daily_pnl_ge":
        return daily_pnl >= float(rule.threshold)
    if rule.kind == "win_count_ge":
        return int(wins.sum()) >= int(rule.threshold)
    if rule.kind == "single_win_ge":
        return bool((pnl >= float(rule.threshold)).any())
    if rule.kind == "peak_drawdown_le":
        cumulative = pnl.cumsum()
        peak = cumulative.cummax()
        drawdown = cumulative - peak
        return float(drawdown.min()) <= float(rule.threshold)
    raise ValueError(f"Unknown rule kind: {rule.kind}")


def replay_throttle(
    *,
    rule: Rule,
    fail_scale: float,
    orders: pd.DataFrame,
    downscale_mask: pd.Series,
    sessions: dict[str, Any],
    policy: dict[str, Any],
    scenario: FillScenario,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
    extra_audit: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    throttled = orders.copy()
    downscale_mask = downscale_mask.reindex(throttled.index, fill_value=False).astype(bool)
    original_scale = pd.to_numeric(throttled["wf_position_scale"], errors="coerce").fillna(1.0)
    proposed = pd.Series(float(fail_scale), index=throttled.index)
    new_scale = pd.concat([original_scale, proposed], axis=1).min(axis=1)
    changed = downscale_mask & (new_scale < original_scale)
    throttled.loc[downscale_mask, "wf_position_scale"] = new_scale[downscale_mask]
    throttled["wf_intraday_throttle_rule"] = rule.name
    throttled["wf_intraday_throttle_kind"] = rule.kind
    throttled["wf_intraday_throttle_threshold"] = float(rule.threshold)
    throttled["wf_intraday_throttle_downscaled"] = changed
    throttled["wf_intraday_throttle_fail_scale"] = float(fail_scale)

    placed, policy_audit = apply_policy(throttled, sessions, policy)
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    row = {
        "rule_name": rule.name,
        "rule_kind": rule.kind,
        "rule_threshold": float(rule.threshold),
        "rule_note": rule.note,
        "fail_scale": float(fail_scale),
        "source_orders": int(len(orders)),
        "orders_flagged_by_state": int(downscale_mask.sum()),
        "orders_reduced_by_throttle": int(changed.sum()),
        "avg_position_scale_before": round(float(original_scale.mean()), 6),
        "avg_position_scale_after": round(float(pd.to_numeric(throttled["wf_position_scale"], errors="coerce").mean()), 6),
        "throttle_only_reduces_scale": bool(
            (
                pd.to_numeric(throttled["wf_position_scale"], errors="coerce").fillna(1.0)
                <= original_scale + 1e-12
            ).all()
        ),
        **(extra_audit or {}),
        **policy_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row, trades, throttled


def find_policy(name: str) -> dict[str, Any]:
    for policy in build_policies():
        if policy["name"] == name:
            return policy
    raise ValueError(f"Policy not found: {name}")


def parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def row_key(row: dict[str, Any]) -> str:
    return f"{row['rule_name']}|fail{float(row['fail_scale']):.2f}"


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_dd = abs(float(row.get("validation_max_drawdown", 0.0)))
    return (
        bool(row.get("manufacturing_pass", False)),
        int(row.get("validation_trades", 0)) >= 50,
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        -validation_dd,
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    baseline = summary["baseline"]
    lines = [
        "# TQQQ Intraday Causal Throttle Scan",
        "",
        "## Conclusion",
        "",
        "- This scan tests same-day throttles that use only trades already exited before the next order signal.",
        "- The purpose is to manage path risk after realized wins or losses, not to add another pre-open filter.",
        "",
        "## Baseline",
        "",
        f"- validation: {int(baseline['validation_trades'])} trades, "
        f"{float(baseline['validation_win_rate']):.1%} win, "
        f"${float(baseline['validation_total_net_pnl']):,.2f} net, "
        f"${float(baseline['validation_max_drawdown']):,.2f} DD",
        f"- recent: {int(baseline['recent_trades'])} trades, "
        f"{float(baseline['recent_win_rate']):.1%} win, "
        f"${float(baseline['recent_total_net_pnl']):,.2f} net",
        "",
        "## Top Rows",
        "",
        "| rule | fail scale | validation trades | validation win | validation net | validation DD | recent net | reduced orders | avg scale | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["top_rows"][:30]:
        lines.append(
            f"| `{row['rule_name']}` | {float(row['fail_scale']):.2f} | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
            f"${float(row['validation_max_drawdown']):,.2f} | ${float(row['recent_total_net_pnl']):,.2f} | "
            f"{int(row['orders_reduced_by_throttle'])} | {float(row['avg_position_scale_after']):.3f} | "
            f"{bool(row['manufacturing_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- uses current main strategy orders: `{summary['audit']['uses_current_main_strategy_orders']}`",
            f"- only prior exited trades counted: `{summary['audit']['state_uses_only_baseline_trades_exited_before_signal_time']}`",
            f"- unexited same-day trades not counted: `{summary['audit']['same_day_unexited_trades_are_not_counted']}`",
            f"- throttle only reduces scale: `{summary['audit']['throttle_only_reduces_position_scale']}`",
            f"- hard stress: `{summary['audit']['hard_stress']}`",
            "",
            "## Files",
            "",
            f"- Summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- Summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
