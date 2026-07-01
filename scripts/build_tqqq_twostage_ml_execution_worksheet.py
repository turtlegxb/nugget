from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_spy_pre30vol_veto_daycap5_20260628_v1"
    / "limit_order_manufacturing_ml_top_orders.csv"
)
DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_twostage_spy_pre30vol_daycap5_execution_worksheet_20260628_v1"
DEFAULT_POLICY = "twostage_spy_pre30vol_daycap5_q094_limit"
DEFAULT_STRATEGY_LABEL = "tqqq_twostage_spy_pre30vol_daycap5_q094"
EXECUTION_POLICIES = (
    "as_selected",
    "strict_off10",
    "strict_off15",
    "strict_off06",
    "strict_off03",
    "strict_off00",
    "strict_most_patient",
    "strict_least_patient",
    "strict_all_highscore_patient",
    "all_variants",
)

LIVE_COLUMNS = (
    "live_broker_order_id",
    "live_submitted_at",
    "live_intended_qty",
    "live_submitted_qty",
    "live_submitted_limit_price",
    "live_status",
    "live_touched_observed",
    "live_filled_qty",
    "live_avg_fill_price",
    "live_first_fill_at",
    "live_last_fill_at",
    "live_cancel_at",
    "live_cancel_reason",
    "live_notes",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a live-paper execution worksheet for the TQQQ two-stage limit-order ML candidate. "
            "The worksheet is compatible with analyze_tqqq_live_fill_logger.py."
        )
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--strategy-label", default=DEFAULT_STRATEGY_LABEL)
    parser.add_argument(
        "--execution-policy",
        choices=EXECUTION_POLICIES,
        default="strict_off10",
        help="How to collapse same-signal selected variants into executable worksheet rows.",
    )
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_orders = pd.read_csv(args.orders)
    orders = apply_execution_policy(source_orders, args.execution_policy)
    if orders.empty:
        raise ValueError(f"Execution policy {args.execution_policy!r} produced no worksheet rows.")
    sessions = load_rth_sessions(args.data)
    worksheet = build_worksheet(orders, sessions, args)
    recent = recent_slice(worksheet, args.recent_days)

    worksheet_csv = args.out_dir / "active_execution_worksheet.csv"
    recent_csv = args.out_dir / "recent_execution_worksheet.csv"
    import_template_csv = args.out_dir / "live_fill_import_template.csv"
    report_path = args.out_dir / "execution_worksheet_report.md"
    summary_path = args.out_dir / "execution_worksheet_summary.json"

    worksheet.to_csv(worksheet_csv, index=False)
    recent.to_csv(recent_csv, index=False)
    build_import_template(recent).to_csv(import_template_csv, index=False)

    summary = build_summary(
        args=args,
        source_orders=source_orders,
        worksheet=worksheet,
        recent=recent,
        worksheet_csv=worksheet_csv,
        recent_csv=recent_csv,
        import_template_csv=import_template_csv,
        report_path=report_path,
        summary_path=summary_path,
    )
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def apply_execution_policy(orders: pd.DataFrame, policy: str) -> pd.DataFrame:
    frame = orders.copy()
    add_score_aliases(frame)
    if policy == "as_selected":
        return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)
    if policy == "all_variants":
        return frame
    if policy.startswith("strict_off"):
        off = policy.replace("strict_off", "")
        frame = frame[frame["variant"].astype(str).str.contains(f"off{off}c_", regex=False)].copy()
        return strict_one_order_per_signal(frame)
    if policy == "strict_most_patient":
        return frame.sort_values(["session_date", "signal_index", "limit_price"], ascending=[True, True, True]).drop_duplicates(
            ["session_date", "signal_index"],
            keep="first",
        )
    if policy == "strict_least_patient":
        return frame.sort_values(["session_date", "signal_index", "limit_price"], ascending=[True, True, False]).drop_duplicates(
            ["session_date", "signal_index"],
            keep="first",
        )
    if policy == "strict_all_highscore_patient":
        return strict_one_order_per_signal(frame)
    raise ValueError(f"Unsupported execution policy: {policy}")


def add_score_aliases(frame: pd.DataFrame) -> None:
    aliases = {
        "action_score": "ml_score",
        "action_threshold": "ml_threshold",
        "action_fill_probability": "ml_fill_probability",
        "action_edge_score": "ml_edge_score",
    }
    for source, target in aliases.items():
        if target not in frame.columns and source in frame.columns:
            frame[target] = frame[source]


def strict_one_order_per_signal(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["session_date", "signal_index", "ml_score", "ml_fill_probability", "limit_price"],
        ascending=[True, True, False, False, True],
    ).drop_duplicates(["session_date", "signal_index"], keep="first")


def build_worksheet(orders: pd.DataFrame, sessions: dict[str, Any], args: argparse.Namespace) -> pd.DataFrame:
    required = {
        "session_date",
        "signal_index",
        "signal_time",
        "minute",
        "side",
        "limit_price",
        "entry_timeout_bars",
        "wf_stop_per_share",
    }
    missing = sorted(required - set(orders.columns))
    if missing:
        raise ValueError(f"Orders are missing required columns: {missing}")

    frame = orders.copy()
    frame["session_date"] = frame["session_date"].astype(str)
    frame["signal_time_utc"] = pd.to_datetime(frame["signal_time"], utc=True, errors="coerce")
    frame["signal_time_et"] = frame["signal_time_utc"].dt.tz_convert("America/New_York").dt.strftime(
        "%Y-%m-%d %H:%M:%S%z"
    )
    frame["strategy_label"] = args.strategy_label
    frame["paper_policy"] = args.policy
    frame["paper_limit_price"] = pd.to_numeric(frame["limit_price"], errors="coerce").round(6)
    frame["original_limit_price"] = frame["paper_limit_price"]
    frame["paper_patient_delta_cents"] = 0.0
    frame["wf_position_scale"] = pd.to_numeric(frame.get("position_scale", 1.0), errors="coerce").fillna(1.0)
    frame["is_full_tier"] = frame["wf_position_scale"] >= 0.999
    frame["is_low_tier"] = frame["wf_position_scale"] < 0.5
    add_context_aliases(frame)

    scan_rows: list[dict[str, Any]] = []
    quantity_rows: list[dict[str, Any]] = []
    missing_sessions = 0
    for order in frame.to_dict("records"):
        session = sessions.get(str(order["session_date"]))
        if session is None:
            missing_sessions += 1
            scan_rows.append(empty_scan())
        else:
            scan_rows.append(scan_limit_path(order, session))
        quantity_rows.append(quantity_estimates(order, args))
    if missing_sessions:
        print(f"warning: {missing_sessions} orders had no matching RTH session", file=sys.stderr)

    frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(scan_rows), pd.DataFrame(quantity_rows)], axis=1)
    frame["touch_proxy"] = frame["touch_hit"].astype(bool)
    frame["through_1c_proxy"] = frame["through_1c_hit"].astype(bool)
    frame["through_2c_proxy"] = frame["through_2c_hit"].astype(bool)
    frame["through_3c_proxy"] = frame["through_3c_hit"].astype(bool)
    frame["queue_ambiguity_proxy"] = frame["touched_but_not_through_1c"].astype(bool)

    for column in LIVE_COLUMNS:
        frame[column] = ""
    frame["live_has_any_value"] = False
    frame["worksheet_status"] = "needs_live_entry"
    frame = frame.sort_values(["session_date", "signal_index", "paper_limit_price"], ascending=[False, True, True])
    frame = frame.reset_index(drop=True)
    frame.insert(0, "worksheet_id", [f"tqqq_twostage_exec_{idx:04d}" for idx in range(1, len(frame) + 1)])
    return frame[worksheet_columns(frame)]


def add_context_aliases(frame: pd.DataFrame) -> None:
    feature = first_nonblank(frame.get("context_veto_feature"), default="")
    direction = first_nonblank(frame.get("context_veto_direction"), default="")
    quantile = first_numeric(frame.get("context_veto_quantile"), default=math.nan)
    if not feature or feature == "none":
        feature, direction, quantile = infer_context_veto_from_source(frame)
    if feature == "none":
        frame["wf_ext_open_path_gate"] = "none"
        frame["wf_ext_open_path_gate_feature"] = "none"
        frame["wf_ext_open_path_gate_direction"] = ""
        frame["wf_ext_open_path_gate_quantile"] = math.nan
    else:
        quantile_text = f"q{quantile:.2f}" if math.isfinite(quantile) else "qna"
        frame["wf_ext_open_path_gate"] = f"{feature}_{direction}_{quantile_text}"
        frame["wf_ext_open_path_gate_feature"] = feature
        frame["wf_ext_open_path_gate_direction"] = direction
        frame["wf_ext_open_path_gate_quantile"] = quantile
    frame["wf_ext_open_path_gate_value"] = pd.to_numeric(frame.get("context_veto_value"), errors="coerce")
    frame["wf_ext_open_path_gate_threshold"] = pd.to_numeric(frame.get("context_veto_threshold"), errors="coerce")
    if "context_veto_keep" in frame.columns:
        frame["wf_ext_open_path_gate_pass"] = pd.to_numeric(frame.get("context_veto_keep"), errors="coerce").fillna(0) > 0
    else:
        frame["wf_ext_open_path_gate_pass"] = True
    frame["wf_ext_open_path_gate_downscaled"] = False


def infer_context_veto_from_source(frame: pd.DataFrame) -> tuple[str, str, float]:
    source = first_nonblank(frame.get("ml_selection_source"), default="")
    match = re.search(r"context_(.+)_keep_(above|below)_q([0-9]+(?:\.[0-9]+)?)", source)
    if not match:
        return "none", "", math.nan
    feature = match.group(1)
    direction = f"keep_{match.group(2)}"
    quantile = float(match.group(3))
    return feature, direction, quantile


def first_nonblank(series: Any, default: str) -> str:
    if series is None:
        return default
    values = pd.Series(series).dropna().astype(str)
    values = values[values.str.len() > 0]
    if values.empty:
        return default
    return str(values.iloc[0])


def first_numeric(series: Any, default: float) -> float:
    if series is None:
        return default
    values = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if values.empty:
        return default
    return float(values.iloc[0])


def scan_limit_path(order: dict[str, Any], session: Any) -> dict[str, Any]:
    side = str(order["side"])
    limit_price = float(order["limit_price"])
    signal_index = int(order["signal_index"])
    timeout = int(order["entry_timeout_bars"])
    end_index = min(len(session), signal_index + timeout + 1)
    output: dict[str, Any] = {}
    for cents in (0.0, 1.0, 2.0, 3.0):
        key = "touch" if cents == 0.0 else f"through_{int(cents)}c"
        hit_index = first_hit_index(session, side, limit_price, signal_index + 1, end_index, cents / 100.0)
        output[f"{key}_hit"] = hit_index is not None
        output[f"{key}_time"] = session.timestamp[hit_index] if hit_index is not None else ""
        output[f"{key}_index"] = hit_index if hit_index is not None else ""
        output[f"{key}_delay_bars"] = hit_index - signal_index if hit_index is not None else ""
        output[f"{key}_bar_volume"] = float(session.volume[hit_index]) if hit_index is not None else ""
    touch_volume = output.get("touch_bar_volume", "")
    if isinstance(touch_volume, float) and math.isfinite(touch_volume):
        output["max_touch_qty_0p10pct_volume"] = math.floor(touch_volume * 0.001)
        output["max_touch_qty_0p25pct_volume"] = math.floor(touch_volume * 0.0025)
        output["max_touch_qty_1p00pct_volume"] = math.floor(touch_volume * 0.01)
    else:
        output["max_touch_qty_0p10pct_volume"] = ""
        output["max_touch_qty_0p25pct_volume"] = ""
        output["max_touch_qty_1p00pct_volume"] = ""
    output["touched_but_not_through_1c"] = bool(output["touch_hit"]) and not bool(output["through_1c_hit"])
    output["touched_but_not_through_2c"] = bool(output["touch_hit"]) and not bool(output["through_2c_hit"])
    output["touched_but_not_through_3c"] = bool(output["touch_hit"]) and not bool(output["through_3c_hit"])
    return output


def empty_scan() -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key in ("touch", "through_1c", "through_2c", "through_3c"):
        output[f"{key}_hit"] = False
        output[f"{key}_time"] = ""
        output[f"{key}_index"] = ""
        output[f"{key}_delay_bars"] = ""
        output[f"{key}_bar_volume"] = ""
    output["max_touch_qty_0p10pct_volume"] = ""
    output["max_touch_qty_0p25pct_volume"] = ""
    output["max_touch_qty_1p00pct_volume"] = ""
    output["touched_but_not_through_1c"] = False
    output["touched_but_not_through_2c"] = False
    output["touched_but_not_through_3c"] = False
    return output


def first_hit_index(
    session: Any,
    side: str,
    limit_price: float,
    start_index: int,
    end_index: int,
    through_per_share: float,
) -> int | None:
    for index in range(start_index, end_index):
        if side == "long" and float(session.low[index]) <= limit_price - through_per_share:
            return index
        if side == "short" and float(session.high[index]) >= limit_price + through_per_share:
            return index
    return None


def quantity_estimates(order: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    limit_price = float(order["limit_price"])
    stop_distance = float(order["wf_stop_per_share"])
    commission_side = float(args.commission_per_share_side)
    commission_round_trip = 2.0 * commission_side
    max_risk_shares = math.floor(float(args.daily_loss_limit) / max(stop_distance + commission_round_trip, 1e-9))
    max_capital_shares = math.floor(float(args.initial_capital) / max(limit_price + commission_side, 1e-9))
    base_qty = max(0, min(max_risk_shares, max_capital_shares))
    scale = float(order.get("position_scale", order.get("wf_position_scale", 1.0)))
    if not math.isfinite(scale):
        scale = 1.0
    intended_qty = math.floor(base_qty * max(0.0, scale))
    return {
        "estimated_base_qty": int(base_qty),
        "estimated_full_qty": int(intended_qty),
        "estimated_intended_qty": int(intended_qty),
        "estimated_max_risk_qty": int(max_risk_shares),
        "estimated_max_capital_qty": int(max_capital_shares),
    }


def worksheet_columns(frame: pd.DataFrame) -> list[str]:
    columns = [
        "worksheet_id",
        "worksheet_status",
        "strategy_label",
        "paper_policy",
        "session_date",
        "signal_time",
        "signal_time_utc",
        "signal_time_et",
        "signal_index",
        "minute",
        "motif",
        "side",
        "variant",
        "base_key",
        "paper_limit_price",
        "original_limit_price",
        "paper_patient_delta_cents",
        "entry_timeout_bars",
        "estimated_intended_qty",
        "estimated_full_qty",
        "estimated_base_qty",
        "estimated_max_risk_qty",
        "estimated_max_capital_qty",
        "wf_position_scale",
        "is_full_tier",
        "is_low_tier",
        "ml_score",
        "ml_threshold",
        "ml_fill_probability",
        "ml_edge_score",
        "ml_selection_source",
        "ml_fill_through_cents",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "wf_ext_open_path_gate",
        "wf_ext_open_path_gate_feature",
        "wf_ext_open_path_gate_direction",
        "wf_ext_open_path_gate_quantile",
        "wf_ext_open_path_gate_value",
        "wf_ext_open_path_gate_threshold",
        "wf_ext_open_path_gate_pass",
        "wf_ext_open_path_gate_downscaled",
        "context_veto_value",
        "context_veto_threshold",
        "context_veto_keep",
        "qqq_path_pre60_return_pct",
        "qqq_path_pre60_range_pct",
        "qqq_path_pre60_close_pos",
        "qqq_path_pre60_realized_vol",
        "tqqq_path_pre60_return_pct",
        "tqqq_path_pre60_range_pct",
        "tqqq_path_pre60_close_pos",
        "tqqq_path_pre60_realized_vol",
        "uvxy_path_pre60_return_pct",
        "uvxy_path_pre60_range_pct",
        "uvxy_path_pre60_close_pos",
        "uvxy_path_pre60_realized_vol",
        "x_path_pre60_risk_on_pct",
        "x_path_tqqq_pre60_beta_residual_pct",
        "touch_hit",
        "through_1c_hit",
        "through_2c_hit",
        "through_3c_hit",
        "touched_but_not_through_1c",
        "touched_but_not_through_2c",
        "touched_but_not_through_3c",
        "touch_proxy",
        "through_1c_proxy",
        "through_2c_proxy",
        "through_3c_proxy",
        "queue_ambiguity_proxy",
        "touch_time",
        "through_1c_time",
        "through_2c_time",
        "through_3c_time",
        "touch_index",
        "through_1c_index",
        "through_2c_index",
        "through_3c_index",
        "touch_delay_bars",
        "through_1c_delay_bars",
        "through_2c_delay_bars",
        "through_3c_delay_bars",
        "touch_bar_volume",
        "through_1c_bar_volume",
        "through_2c_bar_volume",
        "through_3c_bar_volume",
        "max_touch_qty_0p10pct_volume",
        "max_touch_qty_0p25pct_volume",
        "max_touch_qty_1p00pct_volume",
        *LIVE_COLUMNS,
    ]
    return [column for column in columns if column in frame.columns]


def recent_slice(worksheet: pd.DataFrame, recent_days: int) -> pd.DataFrame:
    dates = pd.to_datetime(worksheet["session_date"], errors="coerce")
    latest = dates.max()
    if pd.isna(latest):
        return worksheet.head(0).copy()
    cutoff = latest - timedelta(days=int(recent_days))
    return worksheet[dates >= cutoff].copy()


def build_import_template(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "paper_policy",
        "session_date",
        "signal_index",
        "strategy_label",
        "signal_time",
        "side",
        "paper_limit_price",
        "estimated_intended_qty",
        "wf_ext_open_path_gate",
        "wf_ext_open_path_gate_downscaled",
        *LIVE_COLUMNS,
    ]
    columns = [column for column in keep if column in frame.columns]
    template = frame[columns].copy()
    for column in LIVE_COLUMNS:
        if column not in template.columns:
            template[column] = ""
        else:
            template[column] = ""
    return template


def build_summary(
    *,
    args: argparse.Namespace,
    source_orders: pd.DataFrame,
    worksheet: pd.DataFrame,
    recent: pd.DataFrame,
    worksheet_csv: Path,
    recent_csv: Path,
    import_template_csv: Path,
    report_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    rows = int(len(worksheet))
    recent_rows = int(len(recent))
    touch_rows = int(worksheet["touch_hit"].sum())
    through_1c_rows = int(worksheet["through_1c_hit"].sum())
    through_2c_rows = int(worksheet["through_2c_hit"].sum())
    through_3c_rows = int(worksheet["through_3c_hit"].sum())
    queue_rows = int(worksheet["touched_but_not_through_1c"].sum())
    dup_signal_groups = int((worksheet.groupby(["session_date", "signal_index"]).size() > 1).sum()) if rows else 0
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "orders": str(args.orders),
        "data": str(args.data),
        "policy": args.policy,
        "strategy_label": args.strategy_label,
        "execution_policy": args.execution_policy,
        "initial_capital": float(args.initial_capital),
        "daily_loss_limit": float(args.daily_loss_limit),
        "commission_per_share_side": float(args.commission_per_share_side),
        "source_order_rows": int(len(source_orders)),
        "rows": rows,
        "sessions": int(worksheet["session_date"].nunique()),
        "duplicate_signal_groups": dup_signal_groups,
        "recent_rows": recent_rows,
        "recent_sessions": int(recent["session_date"].nunique()) if recent_rows else 0,
        "date_start": str(worksheet["session_date"].min()) if rows else "",
        "date_end": str(worksheet["session_date"].max()) if rows else "",
        "recent_date_start": str(recent["session_date"].min()) if recent_rows else "",
        "recent_date_end": str(recent["session_date"].max()) if recent_rows else "",
        "avg_estimated_intended_qty": float(worksheet["estimated_intended_qty"].mean()) if rows else 0.0,
        "max_orders_per_session_in_worksheet": int(worksheet.groupby("session_date").size().max()) if rows else 0,
        "historical_queue_proxy": {
            "touch_rows": touch_rows,
            "through_1c_rows": through_1c_rows,
            "through_2c_rows": through_2c_rows,
            "through_3c_rows": through_3c_rows,
            "queue_ambiguous_rows": queue_rows,
            "touch_rate": safe_div(touch_rows, rows),
            "through_1c_rate": safe_div(through_1c_rows, rows),
            "through_2c_rate": safe_div(through_2c_rows, rows),
            "through_3c_rate": safe_div(through_3c_rows, rows),
            "queue_ambiguity_given_touch": safe_div(queue_rows, touch_rows),
        },
        "context_veto": {
            "feature": first_nonblank(worksheet.get("wf_ext_open_path_gate_feature"), default="none"),
            "direction": first_nonblank(worksheet.get("wf_ext_open_path_gate_direction"), default=""),
            "quantile": first_numeric(worksheet.get("wf_ext_open_path_gate_quantile"), default=math.nan),
            "pass_rows": int(worksheet["wf_ext_open_path_gate_pass"].sum()),
        },
        "audit": {
            "compatible_with_analyze_tqqq_live_fill_logger": True,
            "worksheet_rows_are_candidate_orders_not_live_submission_decisions": args.execution_policy == "all_variants",
            "strict_single_order_per_signal": args.execution_policy != "all_variants" and dup_signal_groups == 0,
            "live_executor_must_enforce_daycap5_and_flat_position_state": "daycap5" in str(args.policy).lower(),
            "live_executor_must_enforce_flat_position_state": True,
            "policy_has_no_daily_best_score_quota": "daycap" not in str(args.policy).lower(),
            "touch_scan_starts_at_signal_index_plus_one": True,
            "extended_veto_feature_known_before_rth_open": True,
        },
        "outputs": {
            "worksheet_csv": str(worksheet_csv),
            "recent_csv": str(recent_csv),
            "import_template_csv": str(import_template_csv),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    proxy = summary["historical_queue_proxy"]
    context = summary["context_veto"]
    if context["feature"] == "none":
        context_lines = [
            "- hard gate: `none`",
            "- extended-time fields, when present, are model inputs and worksheet context rather than a separate veto.",
        ]
    else:
        quantile = context["quantile"]
        quantile_text = f"{quantile:.2f}" if isinstance(quantile, (int, float)) and math.isfinite(float(quantile)) else "na"
        context_lines = [
            f"- gate: `{context['feature']} {context['direction']} train q{quantile_text}`",
            "- thresholds are already embedded from fold train sessions in the source orders.",
            "- This gate is an open-context manufacturing veto, not a standalone direction signal.",
        ]
    lines = [
        "# TQQQ Two-Stage ML Execution Worksheet",
        "",
        "## Summary",
        "",
        f"- generated at: `{summary['generated_at']}`",
        f"- policy: `{summary['policy']}`",
        f"- execution policy: `{summary['execution_policy']}`",
        f"- source candidate rows: {summary['source_order_rows']}",
        f"- rows: {summary['rows']} across {summary['sessions']} sessions "
        f"({summary['date_start']} -> {summary['date_end']})",
        f"- duplicate `session_date + signal_index` groups: {summary['duplicate_signal_groups']}",
        f"- recent rows: {summary['recent_rows']} across {summary['recent_sessions']} sessions "
        f"({summary['recent_date_start']} -> {summary['recent_date_end']})",
        f"- avg estimated intended quantity: {summary['avg_estimated_intended_qty']:.1f} shares",
        f"- max worksheet orders in one session: {summary['max_orders_per_session_in_worksheet']}",
        "",
        "## Extended-Time Gate",
        "",
        *context_lines,
        "",
        "## Historical Queue Proxy",
        "",
        f"- touch rate: {proxy['touch_rate']:.1%}",
        f"- 1c trade-through rate: {proxy['through_1c_rate']:.1%}",
        f"- 2c trade-through rate: {proxy['through_2c_rate']:.1%}",
        f"- 3c trade-through rate: {proxy['through_3c_rate']:.1%}",
        f"- touched-but-not-1c given touch: {proxy['queue_ambiguity_given_touch']:.1%}",
        "",
        "## How To Use",
        "",
        "- Fill only the `live_*` columns from paper/broker records.",
        "- `live_touched_observed` should be marked even for unfilled orders; queue miss is the main production risk.",
        "- The worksheet rows are candidate orders. The live process must still enforce flat-position state.",
        "- This branch has no daily best-score quota."
        if summary["audit"].get("policy_has_no_daily_best_score_quota")
        else "- The live process must still enforce the policy's daily quota.",
        "- Audit live fills with `scripts/analyze_tqqq_live_fill_logger.py --probe <worksheet_csv>`.",
        "",
        "## Files",
        "",
    ]
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
