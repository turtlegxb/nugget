from __future__ import annotations

import argparse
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import (  # noqa: E402
    FillScenario,
    flatten_metrics,
    parse_float_csv,
    pass_flags,
    replay_orders,
    safe_name,
    summarize_scopes,
)
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_TQQQ_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_sizing_lowdd_v1"
    / "blend_ro1_00_vol0_75_eh0_00_midq0_35_hiq0_40_full1_00_mid0_35_low0_10_orders.csv"
)
DEFAULT_SQQQ_DATA = ROOT_DIR / "data/training/sqqq_1m_730d_polygon.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/sqqq_mirror_tqqq_lowdd_patient1c_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay the causal TQQQ low-DD short strategy as a mirrored SQQQ long strategy."
    )
    parser.add_argument("--tqqq-orders", type=Path, default=DEFAULT_TQQQ_ORDERS)
    parser.add_argument("--sqqq-data", type=Path, default=DEFAULT_SQQQ_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--fill-through-cents", default="1,2,3")
    parser.add_argument("--exit-adverse-cents", default="0,3")
    parser.add_argument("--entry-policies", default="mirror_relative,mirror_relative_patient_1c,mirror_absolute,mirror_absolute_patient_1c")
    parser.add_argument("--write-top-trade-files", type=int, default=12)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.sqqq_data)
    if not sessions:
        raise RuntimeError(f"No SQQQ RTH sessions found in {args.sqqq_data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_orders = pd.read_csv(args.tqqq_orders, parse_dates=["signal_time"])
    source_orders["session_date"] = source_orders["session_date"].astype(str)

    mirror_orders, mirror_audit = build_mirror_orders(source_orders, sessions, args)
    mirror_orders_path = args.out_dir / "sqqq_mirror_orders.csv"
    mirror_orders.to_csv(mirror_orders_path, index=False)

    scenarios = [
        FillScenario(fill, 100.0, 1.0, exit_adv)
        for fill in parse_float_csv(args.fill_through_cents)
        for exit_adv in parse_float_csv(args.exit_adverse_cents)
    ]

    rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    for policy, orders in mirror_orders.groupby("mirror_entry_policy", sort=True):
        policy_orders = orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
        for scenario in scenarios:
            trades, fill_audit = replay_orders(policy_orders, sessions, args, scenario)
            metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
            row = {
                "row_key": f"{policy}|{scenario.key}",
                "policy": policy,
                "scenario": scenario.key,
                "source_orders": int(len(policy_orders)),
                "mapped_source_orders": int(policy_orders["source_order_id"].nunique()),
                "fill_through_cents": scenario.fill_through_cents,
                "exit_adverse_cents": scenario.exit_adverse_cents,
                **fill_audit,
                **flatten_metrics(metrics),
            }
            row.update(pass_flags(row, args))
            rows.append(row)
            trades_by_key[row["row_key"]] = trades

    rows.sort(key=sort_key, reverse=True)
    summary_csv = args.out_dir / "sqqq_mirror_summary.csv"
    summary_json = args.out_dir / "sqqq_mirror_summary.json"
    report_path = args.out_dir / "sqqq_mirror_report.md"
    write_rows(summary_csv, rows)

    trade_files: dict[str, str] = {}
    for row in rows[: max(0, int(args.write_top_trade_files))]:
        key = str(row["row_key"])
        path = args.out_dir / f"{safe_name(key)}_trades.csv"
        write_rows(path, trades_by_key[key])
        trade_files[key] = str(path)

    summary = {
        "tqqq_orders": str(args.tqqq_orders),
        "sqqq_data": str(args.sqqq_data),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "source_orders": int(len(source_orders)),
        "mirror_orders": int(len(mirror_orders)),
        "policies": sorted(mirror_orders["mirror_entry_policy"].unique().tolist()) if len(mirror_orders) else [],
        "scenarios": [scenario.key for scenario in scenarios],
        "audit": {
            **mirror_audit,
            "uses_tqqq_signal_time_only": True,
            "sqqq_entry_price_from_same_signal_timestamp": True,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "target_stop_mapped_by_tqqq_to_sqqq_entry_price_ratio": True,
            "no_retraining_or_reselection": True,
            "no_daily_top1_or_future_quota": True,
            "overall_no_future_function_pass": bool(mirror_audit["chronological_source_orders"] and mirror_audit["all_mapped_signal_times_match"]),
        },
        "top_rows": rows[:30],
        "outputs": {
            "mirror_orders": str(mirror_orders_path),
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
        "trade_files": trade_files,
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_mirror_orders(
    source_orders: pd.DataFrame,
    sessions: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    policies = [item.strip() for item in str(args.entry_policies).split(",") if item.strip()]
    rows: list[dict[str, Any]] = []
    skipped_missing_session = 0
    skipped_missing_timestamp = 0
    timestamp_matches = 0
    for source_order_id, row in enumerate(source_orders.to_dict("records"), start=1):
        session_date = str(row["session_date"])
        session = sessions.get(session_date)
        if session is None:
            skipped_missing_session += 1
            continue
        signal_index = locate_signal_index(session, row)
        if signal_index is None:
            skipped_missing_timestamp += 1
            continue
        source_signal_time = pd.Timestamp(row["signal_time"]).tz_convert("UTC")
        session_signal_time = pd.Timestamp(session.timestamp[signal_index]).tz_convert("UTC")
        if source_signal_time == session_signal_time:
            timestamp_matches += 1

        tqqq_signal_close = finite_float(row.get("close"))
        tqqq_limit = finite_float(row.get("limit_price"))
        sqqq_signal_close = float(session.close[signal_index])
        if tqqq_signal_close is None or tqqq_limit is None or tqqq_signal_close <= 0 or tqqq_limit <= 0:
            continue
        entry_relative_offset = max(0.0, (tqqq_limit - tqqq_signal_close) / tqqq_signal_close)
        tqqq_target = max(0.0, finite_float(row.get("wf_target_per_share")) or 0.0)
        tqqq_stop = max(0.0, finite_float(row.get("wf_stop_per_share")) or 0.0)
        target_pct = tqqq_target / tqqq_limit
        stop_pct = tqqq_stop / tqqq_limit

        for policy in policies:
            limit_price = mirror_limit_price(
                policy=policy,
                sqqq_signal_close=sqqq_signal_close,
                tqqq_signal_close=tqqq_signal_close,
                tqqq_limit=tqqq_limit,
                entry_relative_offset=entry_relative_offset,
            )
            if limit_price is None or not math.isfinite(limit_price) or limit_price <= 0:
                continue
            out = dict(row)
            out["source_order_id"] = source_order_id
            out["source_symbol"] = "TQQQ"
            out["symbol"] = "SQQQ"
            out["side"] = "long"
            out["signal_index"] = signal_index
            out["signal_time"] = session.timestamp[signal_index]
            out["source_tqqq_signal_time"] = str(row["signal_time"])
            out["source_tqqq_side"] = str(row.get("side", ""))
            out["source_tqqq_limit_price"] = round(float(tqqq_limit), 6)
            out["source_tqqq_signal_close"] = round(float(tqqq_signal_close), 6)
            out["sqqq_signal_close"] = round(float(sqqq_signal_close), 6)
            out["mirror_entry_policy"] = policy
            out["mirror_entry_relative_offset"] = round(entry_relative_offset, 8)
            out["limit_price"] = round_cent(limit_price)
            out["wf_target_per_share"] = round_cent(max(0.01, limit_price * target_pct))
            out["wf_stop_per_share"] = round_cent(max(0.01, limit_price * stop_pct))
            out["mirror_target_pct"] = round(target_pct, 8)
            out["mirror_stop_pct"] = round(stop_pct, 8)
            rows.append(out)

    out_frame = pd.DataFrame(rows)
    if not out_frame.empty:
        out_frame = out_frame.sort_values(["mirror_entry_policy", "session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    audit = {
        "source_orders": int(len(source_orders)),
        "skipped_missing_sqqq_session": skipped_missing_session,
        "skipped_missing_sqqq_signal_timestamp": skipped_missing_timestamp,
        "mapped_source_orders": int(out_frame["source_order_id"].nunique()) if not out_frame.empty else 0,
        "mirror_orders": int(len(out_frame)),
        "all_mapped_signal_times_match": bool(timestamp_matches == int(out_frame["source_order_id"].nunique()) if not out_frame.empty else False),
        "timestamp_matches": int(timestamp_matches),
        "chronological_source_orders": bool(
            source_orders.sort_values(["session_date", "signal_index"]).index.is_monotonic_increasing
        ),
    }
    return out_frame, audit


def locate_signal_index(session: Any, row: dict[str, Any]) -> int | None:
    signal_time = pd.Timestamp(row["signal_time"]).tz_convert("UTC")
    raw_index = int(row.get("signal_index", -1))
    if 0 <= raw_index < len(session):
        if pd.Timestamp(session.timestamp[raw_index]).tz_convert("UTC") == signal_time:
            return raw_index
    for index, timestamp in enumerate(session.timestamp):
        if pd.Timestamp(timestamp).tz_convert("UTC") == signal_time:
            return index
    return None


def mirror_limit_price(
    *,
    policy: str,
    sqqq_signal_close: float,
    tqqq_signal_close: float,
    tqqq_limit: float,
    entry_relative_offset: float,
) -> float | None:
    absolute_offset = max(0.0, tqqq_limit - tqqq_signal_close)
    if policy == "mirror_relative":
        return sqqq_signal_close * (1.0 - entry_relative_offset)
    if policy == "mirror_relative_patient_1c":
        return sqqq_signal_close * (1.0 - entry_relative_offset) - 0.01
    if policy == "mirror_relative_patient_source_1c":
        source_relative = max(0.0, (tqqq_limit + 0.01 - tqqq_signal_close) / tqqq_signal_close)
        return sqqq_signal_close * (1.0 - source_relative)
    if policy == "mirror_absolute":
        return sqqq_signal_close - absolute_offset
    if policy == "mirror_absolute_patient_1c":
        return sqqq_signal_close - absolute_offset - 0.01
    return None


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    validation_net = float(row["validation_total_net_pnl"])
    validation_dd = abs(float(row["validation_max_drawdown"]))
    robust = float(row["fill_through_cents"]) >= 2.0 and float(row["exit_adverse_cents"]) >= 3.0
    return (
        bool(row["manufacturing_pass"]),
        robust,
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        validation_net / max(validation_dd, 1.0),
        validation_net,
        float(row["recent_total_net_pnl"]),
        -float(row["missed_no_touch_orders"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# SQQQ Mirror Replay of TQQQ Low-DD Strategy",
        "",
        "## Summary",
        "",
        f"- TQQQ source orders: `{summary['tqqq_orders']}`",
        f"- SQQQ data: `{summary['sqqq_data']}`",
        f"- source orders: `{summary['source_orders']}`",
        f"- mirrored orders: `{summary['mirror_orders']}`",
        f"- no future function pass: `{summary['audit']['overall_no_future_function_pass']}`",
        "",
        "## Top Rows",
        "",
        "| rank | pass | policy | scenario | validation trades | validation win | validation net | validation DD | recent net | missed no touch |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {index} | `{row['manufacturing_pass']}` | `{row['policy']}` | `{row['scenario']}` | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | {row['missed_no_touch_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Causality Audit",
            "",
            "- The signal schedule comes from the previously audited TQQQ low-DD strategy; no SQQQ labels or future PnL are used to select orders.",
            "- SQQQ signal prices are read at the exact same UTC signal timestamp as the TQQQ source order.",
            "- The SQQQ long limit mirrors the TQQQ short limit by relative or absolute distance; patient variants move the long limit lower by 1c.",
            "- Target and stop distances are mapped by the source TQQQ target/stop percentage of source TQQQ limit price.",
            "- Fill search starts at `signal_index + 1`; no signal-bar fill is assumed.",
            "- There is no daily best-score/top1 quota and no retraining in this mirror replay.",
            "",
            "## Files",
            "",
            f"- mirrored orders: `{summary['outputs']['mirror_orders']}`",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
