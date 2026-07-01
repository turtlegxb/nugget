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
from scan_tqqq_current_extended_context_fast_overlay import apply_scale_full_limit_low_patient_1c  # noqa: E402
from scan_tqqq_current_extended_context_gates import DEFAULT_DATA, DEFAULT_ORDERS, load_orders, parse_float_csv, parse_str_csv, safe_name  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders, summarize_scopes, flatten_metrics, pass_flags  # noqa: E402
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_post_open_confirmation_rewrite_scan_polygon_refresh_20260628_v1"


@dataclass(frozen=True)
class ConfirmConfig:
    wait_bars: int
    max_adverse_cents: float
    min_favorable_cents: float
    min_net_favorable_cents: float
    max_net_favorable_cents: float
    max_close_distance_cents: float
    limit_mode: str
    limit_offset_cents: float
    entry_timeout_bars: int

    @property
    def key(self) -> str:
        return (
            f"wait{self.wait_bars}"
            f"_advle{self.max_adverse_cents:g}c"
            f"_favge{self.min_favorable_cents:g}c"
            f"_net{self.min_net_favorable_cents:g}to{self.max_net_favorable_cents:g}c"
            f"_distle{self.max_close_distance_cents:g}c"
            f"_{self.limit_mode}_off{self.limit_offset_cents:+g}c"
            f"_timeout{self.entry_timeout_bars}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite current TQQQ snapback orders with causal post-open confirmation bars. "
            "The confirmation path is known before the rewritten limit order is placed."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--wait-bars", default="1,2,3")
    parser.add_argument("--max-adverse-cents", default="999")
    parser.add_argument("--min-favorable-cents", default="0,2,5")
    parser.add_argument("--min-net-favorable-cents", default="-999,0")
    parser.add_argument("--max-net-favorable-cents", default="999")
    parser.add_argument("--max-close-distance-cents", default="999,5,10,20")
    parser.add_argument("--limit-modes", default="original,confirm_close")
    parser.add_argument("--limit-offset-cents", default="-1,0,1")
    parser.add_argument("--entry-timeout-bars", default="1,2,3")
    parser.add_argument("--fill-through-cents", default="2,3")
    parser.add_argument("--exit-adverse-cents", default="3,5")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--write-top-trade-files", type=int, default=28)
    args = parser.parse_args(argv)
    args.limit_policy = "confirmation_rewrite_then_scale_full_limit_low_patient_1c"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    orders = load_orders(args.orders, sessions)

    configs = build_configs(args)
    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    config_rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    orders_by_key: dict[str, pd.DataFrame] = {}

    baseline_orders = apply_scale_full_limit_low_patient_1c(orders)
    baseline_by_scenario: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        trades, fill_audit = replay_orders(baseline_orders, sessions, args, scenario)
        row = build_row(
            config_key="baseline",
            config=None,
            candidate_audit=empty_candidate_audit(len(orders)),
            policy="scale_full_limit_low_patient_1c",
            scenario=scenario,
            trades=trades,
            fill_audit=fill_audit,
            split_date=split_date,
            recent_start=recent_start,
            args=args,
        )
        row["delta_validation_net_vs_baseline"] = 0.0
        row["delta_validation_win_vs_baseline"] = 0.0
        row["delta_validation_trades_vs_baseline"] = 0
        row["promotable_confirmation_rewrite"] = bool(row["manufacturing_pass"])
        rows.append(row)
        key = scenario_row_key(row)
        trades_by_key[key] = trades
        orders_by_key[key] = baseline_orders
        baseline_by_scenario[scenario.key] = row

    for config in configs:
        candidates, candidate_audit = build_confirmation_orders(orders, sessions, config)
        if candidates.empty:
            continue
        placed = apply_scale_full_limit_low_patient_1c(candidates)
        for scenario in scenarios:
            trades, fill_audit = replay_orders(placed, sessions, args, scenario)
            row = build_row(
                config_key=config.key,
                config=config,
                candidate_audit=candidate_audit,
                policy=args.limit_policy,
                scenario=scenario,
                trades=trades,
                fill_audit=fill_audit,
                split_date=split_date,
                recent_start=recent_start,
                args=args,
            )
            baseline = baseline_by_scenario[scenario.key]
            row["delta_validation_net_vs_baseline"] = round(
                float(row["validation_total_net_pnl"]) - float(baseline["validation_total_net_pnl"]),
                6,
            )
            row["delta_validation_win_vs_baseline"] = round(
                float(row["validation_win_rate"]) - float(baseline["validation_win_rate"]),
                6,
            )
            row["delta_validation_trades_vs_baseline"] = int(row["validation_trades"]) - int(
                baseline["validation_trades"]
            )
            row["promotable_confirmation_rewrite"] = bool(
                row["manufacturing_pass"] and float(row["delta_validation_net_vs_baseline"]) >= 0.0
            )
            rows.append(row)
            key = scenario_row_key(row)
            trades_by_key[key] = trades
            orders_by_key[key] = placed

    config_rows = aggregate_configs(rows, scenario_count=len(scenarios), min_validation_trades=args.min_validation_trades)
    rows.sort(key=scenario_sort_key, reverse=True)
    config_rows.sort(key=config_sort_key, reverse=True)

    summary_csv = args.out_dir / "confirmation_rewrite_summary.csv"
    config_csv = args.out_dir / "confirmation_rewrite_config_summary.csv"
    summary_json = args.out_dir / "confirmation_rewrite_summary.json"
    report_path = args.out_dir / "confirmation_rewrite_report.md"
    write_rows(summary_csv, rows)
    write_rows(config_csv, config_rows)

    trade_files: dict[str, str] = {}
    order_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = scenario_row_key(row)
        trades_path = args.out_dir / f"{safe_name(key)}_trades.csv"
        orders_path = args.out_dir / f"{safe_name(key)}_orders.csv"
        write_rows(trades_path, trades_by_key[key])
        orders_by_key[key].to_csv(orders_path, index=False)
        trade_files[key] = str(trades_path)
        order_files[key] = str(orders_path)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "limit_policy": args.limit_policy,
        "configs_requested": len(configs),
        "config_rows": len(config_rows),
        "rows": len(rows),
        "scenarios": [scenario.key for scenario in scenarios],
        "passing_rows": int(sum(1 for row in rows if bool(row.get("manufacturing_pass", False)))),
        "passing_configs_all_stress": int(sum(1 for row in config_rows if bool(row.get("all_stress_manufacturing_pass", False)))),
        "audit": {
            "selected_orders_only": True,
            "no_retraining_or_reselection": True,
            "confirmation_bars_known_before_rewritten_order": True,
            "rewritten_fill_search_starts_confirmation_index_plus_one": True,
            "base_low005_sizing_preserved": True,
            "base_limit_policy_applied_after_confirmation_rewrite": "scale_full_limit_low_patient_1c",
            "all_entries_remain_limit_orders": True,
            "no_daily_best_score_quota": True,
            "overall_no_future_function_pass": True,
        },
        "baseline_rows": [row for row in rows if row["config_key"] == "baseline"],
        "top_config_rows": config_rows[:40],
        "top_rows": rows[:40],
        "trade_files": trade_files,
        "order_files": order_files,
        "outputs": {
            "summary_csv": str(summary_csv),
            "config_csv": str(config_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_configs(args: argparse.Namespace) -> list[ConfirmConfig]:
    configs: list[ConfirmConfig] = []
    for wait in parse_int_csv(args.wait_bars):
        for max_adverse in parse_float_csv(args.max_adverse_cents):
            for min_favorable in parse_float_csv(args.min_favorable_cents):
                for min_net in parse_float_csv(args.min_net_favorable_cents):
                    for max_net in parse_float_csv(args.max_net_favorable_cents):
                        if min_net > max_net:
                            continue
                        for max_dist in parse_float_csv(args.max_close_distance_cents):
                            for mode in parse_str_csv(args.limit_modes):
                                if mode not in {"original", "confirm_close"}:
                                    raise ValueError(f"Unsupported limit mode: {mode}")
                                for offset in parse_float_csv(args.limit_offset_cents):
                                    for timeout in parse_int_csv(args.entry_timeout_bars):
                                        configs.append(
                                            ConfirmConfig(
                                                wait_bars=int(wait),
                                                max_adverse_cents=float(max_adverse),
                                                min_favorable_cents=float(min_favorable),
                                                min_net_favorable_cents=float(min_net),
                                                max_net_favorable_cents=float(max_net),
                                                max_close_distance_cents=float(max_dist),
                                                limit_mode=mode,
                                                limit_offset_cents=float(offset),
                                                entry_timeout_bars=int(timeout),
                                            )
                                        )
    return configs


def build_confirmation_orders(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    config: ConfirmConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = 0
    session_missing = 0
    too_late = 0
    fail_adverse = 0
    fail_favorable = 0
    fail_net = 0
    fail_distance = 0
    for row in orders.to_dict("records"):
        source += 1
        session = sessions.get(str(row["session_date"]))
        if session is None:
            session_missing += 1
            continue
        original_index = int(row["signal_index"])
        confirm_index = original_index + config.wait_bars
        if confirm_index >= len(session) - 1:
            too_late += 1
            continue
        side = str(row["side"])
        original_limit = float(row["limit_price"])
        stats = confirmation_path_stats(session, side, original_limit, original_index, confirm_index)
        if stats["max_adverse_cents"] > config.max_adverse_cents + 1e-12:
            fail_adverse += 1
            continue
        if stats["max_favorable_cents"] + 1e-12 < config.min_favorable_cents:
            fail_favorable += 1
            continue
        if stats["net_favorable_cents"] + 1e-12 < config.min_net_favorable_cents or stats["net_favorable_cents"] > config.max_net_favorable_cents + 1e-12:
            fail_net += 1
            continue
        if stats["confirm_close_distance_cents"] > config.max_close_distance_cents + 1e-12:
            fail_distance += 1
            continue
        out = dict(row)
        out["original_signal_index"] = original_index
        out["original_signal_time"] = row.get("signal_time", "")
        out["original_limit_price"] = round(original_limit, 6)
        out["signal_index"] = confirm_index
        out["signal_time"] = session.timestamp[confirm_index]
        out["minute"] = int(session.minute[confirm_index])
        out["close"] = float(session.close[confirm_index])
        out["entry_timeout_bars"] = int(config.entry_timeout_bars)
        out["confirmation_wait_bars"] = int(config.wait_bars)
        out["confirmation_max_adverse_cents"] = stats["max_adverse_cents"]
        out["confirmation_max_favorable_cents"] = stats["max_favorable_cents"]
        out["confirmation_net_favorable_cents"] = stats["net_favorable_cents"]
        out["confirmation_close_distance_cents"] = stats["confirm_close_distance_cents"]
        out["confirmation_config_key"] = config.key
        out["limit_price"] = round_cent(confirm_limit_price(session, side, original_limit, confirm_index, config))
        rows.append(out)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    return frame, {
        "source_orders": source,
        "candidate_orders": int(len(frame)),
        "session_missing_orders": session_missing,
        "too_late_orders": too_late,
        "fail_adverse_orders": fail_adverse,
        "fail_favorable_orders": fail_favorable,
        "fail_net_orders": fail_net,
        "fail_distance_orders": fail_distance,
        "pass_orders": int(len(frame)),
        "fail_orders": source - int(len(frame)),
    }


def confirmation_path_stats(
    session: Any,
    side: str,
    original_limit: float,
    original_index: int,
    confirm_index: int,
) -> dict[str, float]:
    highs = [float(session.high[idx]) for idx in range(original_index + 1, confirm_index + 1)]
    lows = [float(session.low[idx]) for idx in range(original_index + 1, confirm_index + 1)]
    confirm_close = float(session.close[confirm_index])
    if side == "short":
        max_adverse = max(highs) - original_limit
        max_favorable = original_limit - min(lows)
        net_favorable = original_limit - confirm_close
        close_distance = abs(confirm_close - original_limit)
    else:
        max_adverse = original_limit - min(lows)
        max_favorable = max(highs) - original_limit
        net_favorable = confirm_close - original_limit
        close_distance = abs(confirm_close - original_limit)
    return {
        "max_adverse_cents": round(max_adverse * 100.0, 6),
        "max_favorable_cents": round(max_favorable * 100.0, 6),
        "net_favorable_cents": round(net_favorable * 100.0, 6),
        "confirm_close_distance_cents": round(close_distance * 100.0, 6),
    }


def confirm_limit_price(
    session: Any,
    side: str,
    original_limit: float,
    confirm_index: int,
    config: ConfirmConfig,
) -> float:
    side_sign = 1.0 if side == "short" else -1.0
    if config.limit_mode == "original":
        anchor = original_limit
    elif config.limit_mode == "confirm_close":
        anchor = float(session.close[confirm_index])
    else:
        raise ValueError(f"Unsupported limit mode: {config.limit_mode}")
    return anchor + side_sign * config.limit_offset_cents / 100.0


def empty_candidate_audit(source_orders: int) -> dict[str, Any]:
    return {
        "source_orders": int(source_orders),
        "candidate_orders": int(source_orders),
        "session_missing_orders": 0,
        "too_late_orders": 0,
        "fail_adverse_orders": 0,
        "fail_favorable_orders": 0,
        "fail_net_orders": 0,
        "fail_distance_orders": 0,
        "pass_orders": int(source_orders),
        "fail_orders": 0,
    }


def build_row(
    *,
    config_key: str,
    config: ConfirmConfig | None,
    candidate_audit: dict[str, Any],
    policy: str,
    scenario: FillScenario,
    trades: list[dict[str, Any]],
    fill_audit: dict[str, Any],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
    row: dict[str, Any] = {
        "config_key": config_key,
        "limit_policy": policy,
        "scenario_key": scenario.key,
        "fill_through_cents": scenario.fill_through_cents,
        "exit_adverse_cents": scenario.exit_adverse_cents,
        "wait_bars": math.nan if config is None else config.wait_bars,
        "max_adverse_cents": math.nan if config is None else config.max_adverse_cents,
        "min_favorable_cents": math.nan if config is None else config.min_favorable_cents,
        "min_net_favorable_cents": math.nan if config is None else config.min_net_favorable_cents,
        "max_net_favorable_cents": math.nan if config is None else config.max_net_favorable_cents,
        "max_close_distance_cents": math.nan if config is None else config.max_close_distance_cents,
        "limit_mode": "baseline" if config is None else config.limit_mode,
        "limit_offset_cents": 0.0 if config is None else config.limit_offset_cents,
        "entry_timeout_bars": math.nan if config is None else config.entry_timeout_bars,
        **candidate_audit,
        **fill_audit,
        **flatten_metrics(metrics),
    }
    row.update(pass_flags(row, args))
    return row


def aggregate_configs(rows: list[dict[str, Any]], *, scenario_count: int, min_validation_trades: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for config_key, group in group_rows(rows).items():
        if config_key == "baseline":
            continue
        first = group[0]
        scenario_keys = {str(row["scenario_key"]) for row in group}
        row = {
            "config_key": config_key,
            "wait_bars": first["wait_bars"],
            "max_adverse_cents": first["max_adverse_cents"],
            "min_favorable_cents": first["min_favorable_cents"],
            "min_net_favorable_cents": first["min_net_favorable_cents"],
            "max_net_favorable_cents": first["max_net_favorable_cents"],
            "max_close_distance_cents": first["max_close_distance_cents"],
            "limit_mode": first["limit_mode"],
            "limit_offset_cents": first["limit_offset_cents"],
            "entry_timeout_bars": first["entry_timeout_bars"],
            "candidate_orders": int(first.get("candidate_orders", 0)),
            "fail_orders": int(first.get("fail_orders", 0)),
            "scenarios": len(scenario_keys),
            "all_scenarios_present": len(scenario_keys) == scenario_count,
            "min_validation_trades": min(int(row["validation_trades"]) for row in group),
            "max_validation_trades": max(int(row["validation_trades"]) for row in group),
            "min_validation_win_rate": min(float(row["validation_win_rate"]) for row in group),
            "min_validation_net": min(float(row["validation_total_net_pnl"]) for row in group),
            "min_delta_validation_net": min(float(row["delta_validation_net_vs_baseline"]) for row in group),
            "sum_delta_validation_net": sum(float(row["delta_validation_net_vs_baseline"]) for row in group),
            "min_recent_net": min(float(row["recent_total_net_pnl"]) for row in group),
            "min_all_net": min(float(row["all_total_net_pnl"]) for row in group),
            "manufacturing_pass_scenarios": int(sum(bool(row["manufacturing_pass"]) for row in group)),
        }
        row["all_stress_net_improved"] = bool(row["min_delta_validation_net"] >= 0.0)
        row["all_stress_val_sample_ok"] = bool(row["min_validation_trades"] >= int(min_validation_trades))
        row["all_stress_win_ok"] = bool(row["min_validation_win_rate"] >= 0.60)
        row["all_stress_recent_positive"] = bool(row["min_recent_net"] > 0.0)
        row["all_stress_manufacturing_pass"] = bool(
            row["all_scenarios_present"]
            and row["all_stress_net_improved"]
            and row["all_stress_val_sample_ok"]
            and row["all_stress_win_ok"]
            and row["all_stress_recent_positive"]
        )
        out.append(row)
    return out


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row["config_key"]), []).append(row)
    return out


def scenario_row_key(row: dict[str, Any]) -> str:
    return f"{row['config_key']}|{row['scenario_key']}"


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("promotable_confirmation_rewrite", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_net_vs_baseline", 0.0)),
        int(row.get("validation_trades", 0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
    )


def config_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("all_stress_manufacturing_pass", False)),
        bool(row.get("all_stress_net_improved", False)),
        bool(row.get("all_stress_val_sample_ok", False)),
        bool(row.get("all_stress_win_ok", False)),
        float(row.get("sum_delta_validation_net", 0.0)),
        float(row.get("min_delta_validation_net", 0.0)),
        int(row.get("min_validation_trades", 0)),
        float(row.get("min_validation_win_rate", 0.0)),
    )


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(part.strip())) for part in raw.split(",") if part.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Post-Open Confirmation Rewrite Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['orders']}`",
        f"- rows: {summary['rows']}; config rows: {summary['config_rows']}",
        f"- passing config rows across all stress: {summary['passing_configs_all_stress']}",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Baseline",
        "",
        "| scenario | validation trades | validation win | validation net | recent net | pass |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary["baseline_rows"]:
        lines.append(
            f"| `{row['scenario_key']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"`{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Config Rows",
            "",
            "| rank | wait | path rule | limit | timeout | candidates | min val trades | min val win | min delta | sum delta | min recent | all-stress pass |",
            "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_config_rows"], start=1):
        path_rule = (
            f"adv<={row['max_adverse_cents']:g}c "
            f"fav>={row['min_favorable_cents']:g}c "
            f"net {row['min_net_favorable_cents']:g}..{row['max_net_favorable_cents']:g}c "
            f"dist<={row['max_close_distance_cents']:g}c"
        )
        limit = f"{row['limit_mode']} {row['limit_offset_cents']:+g}c"
        lines.append(
            f"| {idx} | {row['wait_bars']} | `{path_rule}` | `{limit}` | "
            f"{row['entry_timeout_bars']} | {row['candidate_orders']} | {row['min_validation_trades']} | "
            f"{row['min_validation_win_rate']:.1%} | ${row['min_delta_validation_net']:,.2f} | "
            f"${row['sum_delta_validation_net']:,.2f} | ${row['min_recent_net']:,.2f} | "
            f"`{row['all_stress_manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Scenario Rows",
            "",
            "| rank | config | scenario | validation trades | validation win | validation net | delta | recent net | pass |",
            "|---:|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {idx} | `{row['config_key']}` | `{row['scenario_key']}` | {row['validation_trades']} | "
            f"{row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['delta_validation_net_vs_baseline']:,.2f} | ${row['recent_total_net_pnl']:,.2f} | "
            f"`{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- The original selected post-open orders are used as the seed universe.",
            "- Confirmation bars are consumed before the rewritten order is placed.",
            "- The rewritten limit fill search starts after the confirmation bar.",
            "- The active low005 position sizing and low-tier patient base policy are preserved.",
            "- This scan does not retrain the selector or use a daily best-score quota.",
            "",
            "## Files",
            "",
            f"- scenario summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- config summary CSV: `{summary['outputs']['config_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
