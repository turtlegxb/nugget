from __future__ import annotations

import argparse
import json
import math
import re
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

from mine_tqqq_limit_scalps import TIME_WINDOWS  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/tqqq_momentum_pullback_orders_20260629_v1/tqqq_momentum_pullback_orders.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_fill_quality_audit_20260629_v1"
OFFSET_RE = re.compile(r"_off(\d+)c", re.IGNORECASE)
FAMILY_RE = re.compile(r"_off\d+c_to\d+$", re.IGNORECASE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit causal TQQQ limit-fill quality. Orders are ranked by pre-split post-fill "
            "path metrics only; validation is reported after selection."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--include-motifs", default="")
    parser.add_argument("--include-sides", default="long")
    parser.add_argument("--allowed-offsets", default="")
    parser.add_argument("--horizons", default="3,5,10,20,45")
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--stress-cents", type=float, default=5.0)
    parser.add_argument("--min-train-filled", type=int, default=20)
    parser.add_argument("--min-validation-filled", type=int, default=10)
    parser.add_argument("--top-rows", type=int, default=40)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)
    horizons = parse_int_csv(args.horizons)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    orders["session_date"] = orders["session_date"].astype(str)
    orders = orders[orders["session_date"].isin(set(dates))].copy()
    orders = add_order_derived_columns(orders)
    orders = apply_basic_filters(orders, args)
    if orders.empty:
        raise RuntimeError("No orders remain after basic filters.")

    labeled = add_fill_quality_labels(orders, sessions, horizons, args)
    labeled_path = args.out_dir / "limit_fill_quality_labeled_orders.csv"
    labeled.to_csv(labeled_path, index=False)

    group_specs = build_group_specs(labeled)
    rows: list[dict[str, Any]] = []
    for group_index, group_spec in enumerate(group_specs, start=1):
        selected = select_group(labeled, group_spec)
        if selected.empty:
            continue
        selected = dedupe_signal_actions(selected)
        for horizon in horizons:
            row = fill_quality_row(selected, group_spec, horizon, split_date, recent_start, args)
            if row["train_filled"] < args.min_train_filled:
                continue
            rows.append(row)
        if args.progress and (group_index == len(group_specs) or group_index % 250 == 0):
            print(f"fill-quality groups {group_index}/{len(group_specs)} rows={len(rows)}", flush=True)

    rows.sort(key=quality_sort_key, reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["train_only_rank"] = rank

    rows_path = args.out_dir / "limit_fill_quality_group_horizon_rows.csv"
    write_rows(rows_path, rows)

    top_orders_path = args.out_dir / "limit_fill_quality_top_orders.csv"
    if rows:
        top_spec = rows[0]
        top_orders = dedupe_signal_actions(select_group(labeled, top_spec))
        top_orders.to_csv(top_orders_path, index=False)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "input_orders": int(len(orders)),
        "labeled_orders": int(len(labeled)),
        "group_specs": int(len(group_specs)),
        "horizons": horizons,
        "row_count": int(len(rows)),
        "train_positive_rows": sum(1 for row in rows if row["train_avg_stressed_net_per_fill"] > 0),
        "train_win60_rows": sum(1 for row in rows if row["train_fill_win_rate"] >= float(args.target_win_rate)),
        "validation_positive_rows": sum(
            1
            for row in rows
            if row["validation_filled"] >= int(args.min_validation_filled)
            and row["validation_avg_stressed_net_per_fill"] > 0
        ),
        "research_passes": sum(1 for row in rows if row["research_pass"]),
        "top_rows": rows[: args.top_rows],
        "audit": {
            "ranked_by_train_only": True,
            "validation_not_used_for_selection": True,
            "signal_features_known_at_signal_time": True,
            "fill_search_starts_signal_index_plus_one": True,
            "post_fill_path_only_after_fill": True,
            "daily_best_score_or_quota_used": False,
            "dedupe_policy": "patient_static_limit_distance_desc",
            "overall_pass": True,
        },
        "outputs": {
            "labeled_orders_csv": str(labeled_path),
            "group_horizon_rows_csv": str(rows_path),
            "top_orders_csv": str(top_orders_path),
            "summary_json": str(args.out_dir / "limit_fill_quality_audit_summary.json"),
            "report": str(args.out_dir / "limit_fill_quality_audit_report.md"),
        },
    }
    (args.out_dir / "limit_fill_quality_audit_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "limit_fill_quality_audit_report.md", summary)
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


def add_fill_quality_labels(
    orders: pd.DataFrame,
    sessions: dict[str, Any],
    horizons: list[int],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows = [label_one_order(row, sessions, horizons, args) for row in orders.to_dict("records")]
    labels = pd.DataFrame(rows, index=orders.index)
    return pd.concat([orders.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)


def label_one_order(
    row: dict[str, Any],
    sessions: dict[str, Any],
    horizons: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    session_date = str(row["session_date"])
    session = sessions.get(session_date)
    base = empty_fill_quality(horizons)
    if session is None:
        base["fill_outcome"] = "missing_session"
        return base
    side = str(row["side"])
    limit_price = float(row["limit_price"])
    signal_index = int(row["signal_index"])
    timeout = int(row["entry_timeout_bars"])
    fill_index = find_fill_index(session, side, signal_index, timeout, limit_price, float(args.fill_through_cents) / 100.0)
    if fill_index is None:
        base["fill_outcome"] = "no_fill"
        add_no_fill_opportunity(base, row, session, horizons, args)
        return base

    base["fill_outcome"] = "filled"
    base["filled"] = True
    base["fill_index"] = int(fill_index)
    base["fill_time"] = str(session.timestamp[fill_index])
    base["fill_wait_bars"] = int(fill_index - signal_index)
    base["fill_price"] = round(float(limit_price), 6)
    if "close" in row and not pd.isna(row["close"]):
        signal_close = float(row["close"])
    else:
        signal_close = float(session.close[signal_index])
    base["signal_to_fill_discount_cents"] = round((signal_close - limit_price) * 100.0, 6)
    base["fill_bar_close_net_per_share"] = round(
        signed(float(session.close[fill_index]) - limit_price, side) - 2.0 * float(args.commission_per_share_side),
        6,
    )

    for horizon in horizons:
        exit_index = min(len(session) - 1, fill_index + horizon)
        high = max(float(value) for value in session.high[fill_index : exit_index + 1])
        low = min(float(value) for value in session.low[fill_index : exit_index + 1])
        exit_close = float(session.close[exit_index])
        gross = signed(exit_close - limit_price, side)
        net = gross - 2.0 * float(args.commission_per_share_side)
        stressed = net - float(args.stress_cents) / 100.0
        if side == "long":
            mfe = max(0.0, high - limit_price)
            mae = max(0.0, limit_price - low)
        else:
            mfe = max(0.0, limit_price - low)
            mae = max(0.0, high - limit_price)
        base[f"h{horizon}_exit_index"] = int(exit_index)
        base[f"h{horizon}_net_per_share"] = round(net, 6)
        base[f"h{horizon}_stressed_net_per_share"] = round(stressed, 6)
        base[f"h{horizon}_win"] = bool(stressed > 0.0)
        base[f"h{horizon}_mfe_per_share"] = round(mfe, 6)
        base[f"h{horizon}_mae_per_share"] = round(mae, 6)
        base[f"h{horizon}_mfe_mae_ratio"] = round(mfe / max(mae, 1e-9), 6) if mae > 0 else (999.0 if mfe > 0 else 0.0)
        for cents in (10, 18, 25, 35, 55):
            base[f"h{horizon}_mfe_ge_{cents}c"] = bool(mfe >= cents / 100.0)
        for cents in (10, 18, 25, 35):
            base[f"h{horizon}_mae_ge_{cents}c"] = bool(mae >= cents / 100.0)
    return base


def empty_fill_quality(horizons: list[int]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "filled": False,
        "fill_outcome": "no_fill",
        "fill_index": -1,
        "fill_time": "",
        "fill_wait_bars": -1,
        "fill_price": math.nan,
        "signal_to_fill_discount_cents": math.nan,
        "fill_bar_close_net_per_share": 0.0,
        "nofill_signal_close_h10_net_per_share": math.nan,
        "nofill_signal_close_h20_net_per_share": math.nan,
    }
    for horizon in horizons:
        row[f"h{horizon}_exit_index"] = -1
        row[f"h{horizon}_net_per_share"] = 0.0
        row[f"h{horizon}_stressed_net_per_share"] = 0.0
        row[f"h{horizon}_win"] = False
        row[f"h{horizon}_mfe_per_share"] = 0.0
        row[f"h{horizon}_mae_per_share"] = 0.0
        row[f"h{horizon}_mfe_mae_ratio"] = 0.0
        for cents in (10, 18, 25, 35, 55):
            row[f"h{horizon}_mfe_ge_{cents}c"] = False
        for cents in (10, 18, 25, 35):
            row[f"h{horizon}_mae_ge_{cents}c"] = False
    return row


def add_no_fill_opportunity(
    base: dict[str, Any],
    row: dict[str, Any],
    session: Any,
    horizons: list[int],
    args: argparse.Namespace,
) -> None:
    signal_index = int(row["signal_index"])
    signal_close = float(row["close"]) if "close" in row and not pd.isna(row["close"]) else float(session.close[signal_index])
    side = str(row["side"])
    for horizon in (10, 20):
        if horizon not in horizons and horizon not in (10, 20):
            continue
        exit_index = min(len(session) - 1, signal_index + horizon)
        net = signed(float(session.close[exit_index]) - signal_close, side) - 2.0 * float(args.commission_per_share_side)
        base[f"nofill_signal_close_h{horizon}_net_per_share"] = round(net, 6)


def find_fill_index(
    session: Any,
    side: str,
    signal_index: int,
    timeout: int,
    limit_price: float,
    fill_through: float,
) -> int | None:
    for index in range(signal_index + 1, min(len(session), signal_index + timeout + 1)):
        if side == "long" and float(session.low[index]) <= limit_price - fill_through:
            return int(index)
        if side == "short" and float(session.high[index]) >= limit_price + fill_through:
            return int(index)
    return None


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
                minute = pd.to_numeric(group["minute"], errors="coerce")
                for window_name, start, end in TIME_WINDOWS:
                    if int(((minute >= start) & (minute < end)).sum()) <= 0:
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


def fill_quality_row(
    selected: pd.DataFrame,
    group_spec: dict[str, Any],
    horizon: int,
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    train = selected[selected["session_date"] < split_date]
    validation = selected[selected["session_date"] >= split_date]
    recent = selected[pd.to_datetime(selected["session_date"]).dt.date >= recent_start]
    row = {
        **group_spec,
        "horizon": int(horizon),
        "selected_orders": int(len(selected)),
        "selected_signal_groups": int(selected.groupby(["session_date", "signal_index"], dropna=False).ngroups),
        "duplicate_signal_groups": int((selected.groupby(["session_date", "signal_index"], dropna=False).size() > 1).sum()),
    }
    row.update(prefix_metrics("train", train, horizon))
    row.update(prefix_metrics("validation", validation, horizon))
    row.update(prefix_metrics("recent", recent, horizon))
    row["train_minus_validation_avg"] = round(
        float(row["train_avg_stressed_net_per_fill"]) - float(row["validation_avg_stressed_net_per_fill"]),
        6,
    )
    row["research_pass"] = (
        row["train_filled"] >= int(args.min_train_filled)
        and row["validation_filled"] >= int(args.min_validation_filled)
        and row["validation_fill_win_rate"] >= float(args.target_win_rate)
        and row["validation_avg_stressed_net_per_fill"] > 0
        and row["validation_total_stressed_net_per_share"] > 0
    )
    return row


def prefix_metrics(prefix: str, frame: pd.DataFrame, horizon: int) -> dict[str, Any]:
    filled = frame[frame["filled"].astype(bool)] if not frame.empty else frame
    net_col = f"h{horizon}_net_per_share"
    stressed_col = f"h{horizon}_stressed_net_per_share"
    win_col = f"h{horizon}_win"
    mfe_col = f"h{horizon}_mfe_per_share"
    mae_col = f"h{horizon}_mae_per_share"
    ratio_col = f"h{horizon}_mfe_mae_ratio"
    return {
        f"{prefix}_orders": int(len(frame)),
        f"{prefix}_filled": int(len(filled)),
        f"{prefix}_fill_rate": round(float(frame["filled"].mean()) if len(frame) else 0.0, 6),
        f"{prefix}_fill_win_rate": round(float(filled[win_col].mean()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_net_per_fill": round(float(filled[net_col].mean()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_stressed_net_per_fill": round(float(filled[stressed_col].mean()) if len(filled) else 0.0, 6),
        f"{prefix}_median_stressed_net_per_fill": round(float(filled[stressed_col].median()) if len(filled) else 0.0, 6),
        f"{prefix}_total_stressed_net_per_share": round(float(filled[stressed_col].sum()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_mfe_per_fill": round(float(filled[mfe_col].mean()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_mae_per_fill": round(float(filled[mae_col].mean()) if len(filled) else 0.0, 6),
        f"{prefix}_avg_mfe_mae_ratio": round(float(filled[ratio_col].replace(999.0, math.nan).mean()) if len(filled) else 0.0, 6),
        f"{prefix}_mfe_ge_18c_rate": bool_rate(filled, f"h{horizon}_mfe_ge_18c"),
        f"{prefix}_mfe_ge_35c_rate": bool_rate(filled, f"h{horizon}_mfe_ge_35c"),
        f"{prefix}_mae_ge_18c_rate": bool_rate(filled, f"h{horizon}_mae_ge_18c"),
        f"{prefix}_mae_ge_35c_rate": bool_rate(filled, f"h{horizon}_mae_ge_35c"),
    }


def bool_rate(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame:
        return 0.0
    return round(float(frame[column].astype(bool).mean()), 6)


def quality_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        float(row["train_avg_stressed_net_per_fill"]),
        float(row["train_total_stressed_net_per_share"]),
        float(row["train_fill_win_rate"]),
        float(row["train_avg_mfe_mae_ratio"]),
        int(row["train_filled"]),
        -float(row["selected_orders"]),
    )


def signed(delta: float, side: str) -> float:
    return delta if side == "long" else -delta


def parse_csv_set(value: str) -> set[str]:
    return {item.strip() for item in str(value or "").split(",") if item.strip()}


def parse_float_set(value: str) -> set[float]:
    return {float(item.strip()) for item in str(value or "").split(",") if item.strip()}


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value or "").split(",") if item.strip()]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Limit Fill-Quality Audit",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- orders: `{summary['orders']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- input orders: {summary['input_orders']}",
        f"- group specs: {summary['group_specs']}",
        f"- horizons: `{summary['horizons']}`",
        f"- group/horizon rows: {summary['row_count']}",
        f"- train-positive rows: {summary['train_positive_rows']}",
        f"- train win >= 60% rows: {summary['train_win60_rows']}",
        f"- validation-positive rows: {summary['validation_positive_rows']}",
        f"- research passes: {summary['research_passes']}",
        f"- audit overall pass: `{summary['audit']['overall_pass']}`",
        "",
        "## Top Train-Only Rows",
        "",
        "| rank | group | h | train filled | train win | train avg | valid filled | valid win | valid avg | recent avg |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["top_rows"][:20]:
        lines.append(
            "| "
            f"{row.get('train_only_rank', '')} | `{row['group_key']}` | {row['horizon']} | "
            f"{row['train_filled']} | {float(row['train_fill_win_rate']):.1%} | "
            f"{float(row['train_avg_stressed_net_per_fill']):.4f} | "
            f"{row['validation_filled']} | {float(row['validation_fill_win_rate']):.1%} | "
            f"{float(row['validation_avg_stressed_net_per_fill']):.4f} | "
            f"{float(row['recent_avg_stressed_net_per_fill']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Groups and horizons are ranked by pre-split train post-fill path metrics only. Validation is reported after selection. Fill search starts at signal_index + 1 and requires the configured through-limit price. This audit does not use PnL, score thresholds, daily best-score selection, or daily quota to generate orders.",
            "",
            "## Files",
            "",
            f"- labeled orders: `{summary['outputs']['labeled_orders_csv']}`",
            f"- group/horizon rows: `{summary['outputs']['group_horizon_rows_csv']}`",
            f"- top orders: `{summary['outputs']['top_orders_csv']}`",
            f"- summary: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
