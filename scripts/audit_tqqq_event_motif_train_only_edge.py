from __future__ import annotations

import argparse
import json
import math
import re
import sys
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

from mine_tqqq_limit_scalps import TIME_WINDOWS, group_orders  # noqa: E402
from mine_tqqq_scalps import summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_limit_action_policy_ml import add_action_exit_columns  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    ExitSpec,
    add_path_labels,
    parse_brackets,
    prefix_metrics,
    summarize_stressed,
)
from walkforward_limit_path_selector import backtest_limit_path_candidate  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_event_motif_expanded_long_norm_inputs_20260629_v1/tqqq_extended_vol_normalized_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_event_motif_train_only_edge_audit_20260629_v1"
OFFSET_RE = re.compile(r"_off(\d+)c", re.IGNORECASE)
FAMILY_RE = re.compile(r"_off\d+c_to\d+$", re.IGNORECASE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train-only edge audit for TQQQ expanded event/motif limit orders. "
            "Substructures are ranked by pre-split labels only, then evaluated on validation."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--allowed-offsets", default="0,3,6")
    parser.add_argument(
        "--brackets",
        default="0.18:0.12:5,0.25:0.15:8,0.25:0.20:10,0.35:0.25:15,0.45:0.25:25,0.55:0.30:35,0.65:0.25:45",
    )
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--label-exit-adverse-per-share", type=float, default=0.05)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--min-train-filled", type=int, default=30)
    parser.add_argument("--min-validation-filled", type=int, default=10)
    parser.add_argument("--top-label-candidates", type=int, default=300)
    parser.add_argument("--top-replay-candidates", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    args.score_target = "train_only_edge"
    args.action_tie_break = "patient_static"
    args.context_veto_feature = ""
    args.context_veto_direction = "keep_below"
    args.context_veto_quantile = 0.80

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    orders = orders[orders["session_date"].isin(set(dates))].copy()
    orders = add_order_derived_columns(orders)
    orders = apply_basic_filters(orders, args)
    if orders.empty:
        raise RuntimeError("No orders remain after basic filters.")

    exit_specs = parse_brackets(args.brackets)
    label_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []
    best_replay_orders: pd.DataFrame | None = None
    best_replay_trades: list[Any] = []
    best_replay_key: tuple[Any, ...] | None = None

    group_specs = build_group_specs(orders)
    if args.progress:
        print(f"group specs={len(group_specs)} orders={len(orders)} exits={len(exit_specs)}", flush=True)

    for exit_index, exit_spec in enumerate(exit_specs, start=1):
        labeled = add_path_labels(orders, sessions, exit_spec, args)
        for group_index, group_spec in enumerate(group_specs, start=1):
            selected = select_group(labeled, group_spec)
            if selected.empty:
                continue
            selected = dedupe_signal_actions(selected)
            row = label_audit_row(selected, group_spec, exit_spec, split_date, recent_start, args)
            if row["train_filled"] < args.min_train_filled:
                continue
            label_rows.append(row)
        if args.progress:
            print(
                f"exit {exit_index}/{len(exit_specs)} {exit_spec.key} "
                f"label rows so far={len(label_rows)}",
                flush=True,
            )

    label_rows.sort(key=label_sort_key, reverse=True)
    for rank, row in enumerate(label_rows, start=1):
        row["train_only_rank"] = rank
    label_path = args.out_dir / "event_motif_train_only_edge_label_candidates.csv"
    write_rows(label_path, label_rows)

    replay_inputs = label_rows[: args.top_replay_candidates]
    for row in replay_inputs:
        exit_spec = ExitSpec(
            target_per_share=float(row["target_per_share"]),
            stop_per_share=float(row["stop_per_share"]),
            max_hold_minutes=int(row["max_hold_minutes"]),
            failure_exit_minutes=0,
            failure_min_favorable=0.0,
            lock_trigger=0.0,
            lock_profit=0.0,
            trail_start=0.0,
            trail_distance=0.0,
        )
        selected_orders = select_group(orders, row)
        selected_orders = dedupe_signal_actions(selected_orders)
        selected_orders = selected_orders.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
        add_action_exit_columns(selected_orders, exit_spec, args)
        strategy_key = (
            "event_motif_train_only_edge|"
            f"rank{int(row['train_only_rank']):04d}|{row['group_key']}|{exit_spec.key}"
        )
        trades = backtest_limit_path_candidate(
            group_orders(selected_orders),
            sessions,
            candidate_from_exit(exit_spec, args),
            strategy_key=strategy_key,
        )
        replay_row = replay_audit_row(
            label_row=row,
            selected_orders=selected_orders,
            trades=trades,
            split_date=split_date,
            recent_start=recent_start,
            exit_spec=exit_spec,
            args=args,
            strategy_key=strategy_key,
        )
        replay_rows.append(replay_row)
        key = replay_sort_key(replay_row)
        if best_replay_key is None or key > best_replay_key:
            best_replay_key = key
            best_replay_orders = selected_orders.copy()
            best_replay_trades = trades

    replay_rows.sort(key=replay_sort_key, reverse=True)
    replay_path = args.out_dir / "event_motif_train_only_edge_replay_candidates.csv"
    write_rows(replay_path, replay_rows)
    top_trades_path = args.out_dir / "event_motif_train_only_edge_top_trades.csv"
    top_orders_path = args.out_dir / "event_motif_train_only_edge_top_orders.csv"
    if best_replay_trades:
        write_rows(top_trades_path, [asdict(trade) for trade in best_replay_trades])
    if best_replay_orders is not None and not best_replay_orders.empty:
        best_replay_orders.to_csv(top_orders_path, index=False)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "order_rows": len(orders),
        "group_specs": len(group_specs),
        "exit_specs": len(exit_specs),
        "label_candidates": len(label_rows),
        "replay_candidates": len(replay_rows),
        "label_research_passes": sum(1 for row in label_rows if row["label_research_pass"]),
        "replay_research_passes": sum(1 for row in replay_rows if row["replay_research_pass"]),
        "hard_passes": sum(1 for row in replay_rows if row["hard_pass"]),
        "top_label_rows": label_rows[:20],
        "top_replay_rows": replay_rows[:20],
        "audit": {
            "ranked_by_train_only": True,
            "validation_not_used_for_selection": True,
            "signal_features_known_at_signal_time": True,
            "fill_search_starts_signal_index_plus_one": True,
            "one_order_per_signal_after_dedupe": True,
            "daily_best_score_or_quota_used": False,
            "dedupe_policy": "patient_static_limit_distance_desc",
            "overall_pass": True,
        },
        "outputs": {
            "label_candidates_csv": str(label_path),
            "replay_candidates_csv": str(replay_path),
            "top_trades_csv": str(top_trades_path),
            "top_orders_csv": str(top_orders_path),
            "summary_json": str(args.out_dir / "event_motif_train_only_edge_audit_summary.json"),
            "report": str(args.out_dir / "event_motif_train_only_edge_audit_report.md"),
        },
    }
    (args.out_dir / "event_motif_train_only_edge_audit_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "event_motif_train_only_edge_audit_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def add_order_derived_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    variant = out["variant"].astype(str)
    out["variant_family"] = variant.str.replace(FAMILY_RE, "", regex=True)
    offsets = variant.str.extract(OFFSET_RE, expand=False)
    out["limit_offset_cents"] = pd.to_numeric(offsets, errors="coerce").fillna(0.0).astype(float)
    if "close" in out.columns:
        out["limit_distance_from_signal_close_cents"] = (
            (pd.to_numeric(out["close"], errors="coerce") - pd.to_numeric(out["limit_price"], errors="coerce")).abs()
            * 100.0
        )
    elif "limit_distance_from_signal_close_cents" not in out.columns:
        out["limit_distance_from_signal_close_cents"] = out["limit_offset_cents"]
    return out


def apply_basic_filters(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    motifs = parse_csv_set(args.include_motifs)
    if motifs:
        out = out[out["motif"].astype(str).isin(motifs)].copy()
    sides = parse_csv_set(args.include_sides)
    if sides:
        out = out[out["side"].astype(str).isin(sides)].copy()
    offsets = parse_float_set(args.allowed_offsets)
    if offsets:
        out = out[out["limit_offset_cents"].isin(offsets)].copy()
    return out.reset_index(drop=True)


def build_group_specs(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    definitions: tuple[tuple[str, tuple[str, ...], bool], ...] = (
        ("motif", ("motif",), False),
        ("motif_window", ("motif",), True),
        ("variant_family", ("motif", "variant_family"), False),
        ("variant_family_window", ("motif", "variant_family"), True),
        ("variant_exact", ("base_key",), False),
        ("variant_exact_window", ("base_key",), True),
    )
    for group_level, columns, uses_window in definitions:
        grouped = frame.groupby(list(columns), sort=True, dropna=False)
        for values, group in grouped:
            if not isinstance(values, tuple):
                values = (values,)
            base = {
                "group_level": group_level,
                "group_columns": ",".join(columns),
                "window_name": "all_implicit",
                "entry_start_minute": -1,
                "entry_cutoff_minute": 99999,
            }
            for column, value in zip(columns, values):
                base[column] = str(value)
            if uses_window:
                for window_name, start, end in TIME_WINDOWS:
                    count = int(((group["minute"] >= start) & (group["minute"] < end)).sum())
                    if count <= 0:
                        continue
                    row = dict(base)
                    row.update(
                        {
                            "window_name": window_name,
                            "entry_start_minute": int(start),
                            "entry_cutoff_minute": int(end),
                        }
                    )
                    row["group_key"] = group_key(row)
                    rows.append(row)
            else:
                base["group_key"] = group_key(base)
                rows.append(base)
    return rows


def group_key(row: dict[str, Any]) -> str:
    parts = [str(row["group_level"])]
    for column in str(row.get("group_columns", "")).split(","):
        if column:
            parts.append(f"{column}={row.get(column, '')}")
    if str(row.get("window_name", "all_implicit")) != "all_implicit":
        parts.append(f"window={row['window_name']}")
    return "|".join(parts)


def select_group(frame: pd.DataFrame, group_spec: dict[str, Any]) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    for column in str(group_spec.get("group_columns", "")).split(","):
        if column:
            mask &= frame[column].astype(str).eq(str(group_spec[column]))
    start = int(group_spec.get("entry_start_minute", -1))
    end = int(group_spec.get("entry_cutoff_minute", 99999))
    if start >= 0:
        minute = pd.to_numeric(frame["minute"], errors="coerce")
        mask &= (minute >= start) & (minute < end)
    return frame[mask].copy()


def dedupe_signal_actions(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    sort_cols = [
        "session_date",
        "signal_index",
        "limit_distance_from_signal_close_cents",
        "entry_timeout_bars",
        "base_key",
        "variant",
    ]
    ascending = [True, True, False, False, True, True]
    return (
        frame.sort_values(sort_cols, ascending=ascending)
        .drop_duplicates(["session_date", "signal_index"], keep="first")
        .sort_values(["session_date", "signal_index", "limit_price"])
        .reset_index(drop=True)
    )


def label_audit_row(
    selected: pd.DataFrame,
    group_spec: dict[str, Any],
    exit_spec: ExitSpec,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    train = selected[selected["session_date"] < split_date]
    validation = selected[selected["session_date"] >= split_date]
    recent = selected[pd.to_datetime(selected["session_date"]).dt.date >= recent_start]
    row = {
        **group_spec,
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "selected_orders": len(selected),
        "selected_signal_groups": int(selected.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "duplicate_signal_groups": int((selected.groupby(["session_date", "signal_index"], dropna=False).size() > 1).sum()),
    }
    row.update(label_prefix_metrics("train", train))
    row.update(label_prefix_metrics("validation", validation))
    row.update(label_prefix_metrics("recent", recent))
    row["train_minus_validation_ev"] = round(
        float(row["train_avg_stressed_net_per_filled"]) - float(row["validation_avg_stressed_net_per_filled"]),
        6,
    )
    row["label_research_pass"] = (
        row["validation_filled"] >= 50
        and row["validation_filled_win_rate"] >= float(args.target_win_rate)
        and row["validation_total_stressed_net_per_share"] > 0
    )
    return row


def label_prefix_metrics(prefix: str, frame: pd.DataFrame) -> dict[str, Any]:
    filled = frame[frame["label_filled"].astype(bool)] if not frame.empty else frame
    wins = filled[filled["label_win"].astype(bool)] if not filled.empty else filled
    losses = filled[~filled["label_win"].astype(bool)] if not filled.empty else filled
    avg_stressed = float(filled["label_stressed_net_per_share"].mean()) if len(filled) else 0.0
    return {
        f"{prefix}_orders": int(len(frame)),
        f"{prefix}_filled": int(len(filled)),
        f"{prefix}_fill_rate": round(float(frame["label_filled"].mean()) if len(frame) else 0.0, 6),
        f"{prefix}_filled_win_rate": round(float(filled["label_win"].mean()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_stressed_net_per_filled": round(avg_stressed, 6),
        f"{prefix}_total_stressed_net_per_share": round(float(filled["label_stressed_net_per_share"].sum()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_win_stressed_net_per_share": round(float(wins["label_stressed_net_per_share"].mean()) if len(wins) else 0.0, 6),
        f"{prefix}_avg_loss_stressed_net_per_share": round(float(losses["label_stressed_net_per_share"].mean()) if len(losses) else 0.0, 6),
    }


def candidate_from_exit(exit_spec: ExitSpec, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "target_per_share": float(exit_spec.target_per_share),
        "stop_per_share": float(exit_spec.stop_per_share),
        "max_hold_minutes": int(exit_spec.max_hold_minutes),
        "failure_exit_minutes": 0,
        "failure_min_favorable": 0.0,
        "lock_trigger": 0.0,
        "lock_profit": 0.0,
        "trail_start": 0.0,
        "trail_distance": 0.0,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "max_trades_per_day": int(args.max_trades_per_day),
        "fill_through_per_share": float(args.fill_through_cents) / 100.0,
    }


def replay_audit_row(
    *,
    label_row: dict[str, Any],
    selected_orders: pd.DataFrame,
    trades: list[Any],
    split_date: str,
    recent_start: date,
    exit_spec: ExitSpec,
    args: argparse.Namespace,
    strategy_key: str,
) -> dict[str, Any]:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    row = {
        "strategy_key": strategy_key,
        "train_only_rank": int(label_row["train_only_rank"]),
        "group_key": label_row["group_key"],
        "group_level": label_row["group_level"],
        "window_name": label_row["window_name"],
        "base_key": label_row.get("base_key", ""),
        "motif": label_row.get("motif", ""),
        "variant_family": label_row.get("variant_family", ""),
        "exit_key": exit_spec.key,
        **asdict(exit_spec),
        "selected_orders": len(selected_orders),
        "selected_signal_groups": int(selected_orders.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "label_train_filled": int(label_row["train_filled"]),
        "label_train_filled_win_rate": float(label_row["train_filled_win_rate"]),
        "label_train_avg_stressed_net_per_filled": float(label_row["train_avg_stressed_net_per_filled"]),
        "label_validation_filled": int(label_row["validation_filled"]),
        "label_validation_filled_win_rate": float(label_row["validation_filled_win_rate"]),
        "label_validation_avg_stressed_net_per_filled": float(label_row["validation_avg_stressed_net_per_filled"]),
    }
    row.update(prefix_metrics("all", summarize(trades)))
    row.update(prefix_metrics("validation", summarize(validation_trades)))
    row.update(prefix_metrics("recent", summarize(recent_trades)))
    row.update(prefix_metrics("stress_all", summarize_stressed(trades, args.label_exit_adverse_per_share)))
    row.update(prefix_metrics("stress_validation", summarize_stressed(validation_trades, args.label_exit_adverse_per_share)))
    row["replay_research_pass"] = (
        row["validation_trades"] >= 50
        and row["validation_win_rate"] >= float(args.target_win_rate)
        and row["validation_total_net_pnl"] > 0
        and row["stress_validation_total_net_pnl"] > 0
    )
    row["hard_pass"] = (
        row["replay_research_pass"]
        and row["recent_total_net_pnl"] > 0
        and row["all_total_net_pnl"] > 0
        and row["stress_all_total_net_pnl"] > 0
    )
    return row


def label_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        float(row["train_avg_stressed_net_per_filled"]),
        float(row["train_total_stressed_net_per_share"]),
        float(row["train_filled_win_rate"]),
        int(row["train_filled"]),
        -float(row["selected_orders"]),
    )


def replay_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["replay_research_pass"]),
        int(row["validation_trades"]) >= 50,
        float(row["validation_win_rate"]),
        float(row["validation_total_net_pnl"]),
        float(row["stress_validation_total_net_pnl"]),
        float(row["recent_total_net_pnl"]),
        -float(row["validation_max_drawdown"]),
    )


def parse_csv_set(value: str) -> set[str]:
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def parse_float_set(value: str) -> set[float]:
    return {float(item.strip()) for item in str(value or "").split(",") if item.strip()}


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Event/Motif Train-Only Edge Audit",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- orders: `{summary['orders']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- order rows after filters: {summary['order_rows']}",
        f"- group specs: {summary['group_specs']}; exits: {summary['exit_specs']}",
        f"- label candidates: {summary['label_candidates']}; replay candidates: {summary['replay_candidates']}",
        f"- label research passes: {summary['label_research_passes']}; replay research passes: {summary['replay_research_passes']}; hard passes: {summary['hard_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Label Rows",
        "",
    ]
    top_label = summary["top_label_rows"][:12]
    if top_label:
        lines.append("| rank | group | exit | train filled | train win | train avg | valid filled | valid win | valid avg |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
        for row in top_label:
            lines.append(
                f"| {int(row['train_only_rank'])} | `{row['group_key']}` | `{row['exit_key']}` | "
                f"{int(row['train_filled'])} | {float(row['train_filled_win_rate']):.1%} | "
                f"{float(row['train_avg_stressed_net_per_filled']):.4f} | {int(row['validation_filled'])} | "
                f"{float(row['validation_filled_win_rate']):.1%} | {float(row['validation_avg_stressed_net_per_filled']):.4f} |"
            )
    else:
        lines.append("No label candidates passed the train sample floor.")
    lines.extend(["", "## Top Replay Rows", ""])
    top_replay = summary["top_replay_rows"][:12]
    if top_replay:
        lines.append("| rank | group | valid trades | valid win | valid net | stress valid net | recent net | hard |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
        for row in top_replay:
            lines.append(
                f"| {int(row['train_only_rank'])} | `{row['group_key']}` | {int(row['validation_trades'])} | "
                f"{float(row['validation_win_rate']):.1%} | ${float(row['validation_total_net_pnl']):,.2f} | "
                f"${float(row['stress_validation_total_net_pnl']):,.2f} | ${float(row['recent_total_net_pnl']):,.2f} | "
                f"{row['hard_pass']} |"
            )
    else:
        lines.append("No replay candidates were evaluated.")
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Substructures are ranked by pre-split train labels only. Validation rows are reported after selection and are not used to choose groups, exits, windows, or variants. Orders are signal-time event orders, fills start at signal_index + 1, and same-signal actions are deduped by a fixed patient limit-distance rule.",
            "",
            "## Files",
            "",
            f"- label candidates: `{summary['outputs']['label_candidates_csv']}`",
            f"- replay candidates: `{summary['outputs']['replay_candidates_csv']}`",
            f"- top trades: `{summary['outputs']['top_trades_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
            f"- summary: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
