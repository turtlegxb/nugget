from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROBE = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_paper_logger_v1/paper_order_probe.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_live_fill_audit_v1"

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
        description="Audit live/paper fill quality from the TQQQ paper order probe."
    )
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--primary-policy", default="original_patient_1c")
    parser.add_argument("--defense-policy", default="original_patient_1c")
    parser.add_argument("--min-live-orders", type=int, default=20)
    parser.add_argument("--min-live-touched", type=int, default=5)
    parser.add_argument("--queue-miss-margin", type=float, default=0.05)
    parser.add_argument("--adverse-cents-warning", type=float, default=1.0)
    args = parser.parse_args(argv)

    probe = pd.read_csv(args.probe)
    probe = ensure_live_columns(probe)
    historical = historical_probe_summary(probe)
    detail = live_order_detail(probe)
    audit = live_policy_audit(detail, historical, args)
    gate_audit = live_gate_audit(detail, args)
    shadow_gate_audit = live_shadow_full_tier_quality_audit(detail)
    decision = policy_decision(audit, args.primary_policy)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    detail_csv = args.out_dir / "live_fill_order_audit.csv"
    audit_csv = args.out_dir / "live_fill_policy_audit.csv"
    gate_audit_csv = args.out_dir / "live_fill_gate_audit.csv"
    shadow_gate_audit_csv = args.out_dir / "live_fill_shadow_full_tier_quality_audit.csv"
    summary_json = args.out_dir / "live_fill_audit_summary.json"
    report_path = args.out_dir / "live_fill_audit_report.md"

    detail.to_csv(detail_csv, index=False)
    audit.to_csv(audit_csv, index=False)
    gate_audit.to_csv(gate_audit_csv, index=False)
    shadow_gate_audit.to_csv(shadow_gate_audit_csv, index=False)
    summary = {
        "probe": str(args.probe),
        "out_dir": str(args.out_dir),
        "primary_policy": args.primary_policy,
        "defense_policy": args.defense_policy,
        "min_live_orders": args.min_live_orders,
        "min_live_touched": args.min_live_touched,
        "queue_miss_margin": args.queue_miss_margin,
        "adverse_cents_warning": args.adverse_cents_warning,
        "decision": decision,
        "historical_probe_summary": historical.to_dict("records"),
        "live_policy_audit": audit.to_dict("records"),
        "live_gate_audit": gate_audit.to_dict("records"),
        "live_shadow_full_tier_quality_audit": shadow_gate_audit.to_dict("records"),
        "outputs": {
            "detail_csv": str(detail_csv),
            "audit_csv": str(audit_csv),
            "gate_audit_csv": str(gate_audit_csv),
            "shadow_gate_audit_csv": str(shadow_gate_audit_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def ensure_live_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in LIVE_COLUMNS:
        if column not in out.columns:
            out[column] = ""
    if "estimated_intended_qty" not in out.columns and "estimated_full_qty" in out.columns:
        out["estimated_intended_qty"] = out["estimated_full_qty"]
    required = {
        "paper_policy",
        "session_date",
        "signal_time",
        "side",
        "paper_limit_price",
        "estimated_full_qty",
        "estimated_intended_qty",
        "touch_hit",
        "through_1c_hit",
        "touched_but_not_through_1c",
    }
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"Probe is missing required columns: {missing}")
    return out


def historical_probe_summary(probe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for policy, group in probe.groupby("paper_policy", sort=True):
        orders = len(group)
        touch = group["touch_hit"].map(parse_bool).fillna(False)
        through_1c = group["through_1c_hit"].map(parse_bool).fillna(False)
        touch_not_1c = group["touched_but_not_through_1c"].map(parse_bool).fillna(False)
        rows.append(
            {
                "paper_policy": policy,
                "probe_orders": orders,
                "historical_touch_rate": safe_div(int(touch.sum()), orders),
                "historical_through_1c_rate": safe_div(int(through_1c.sum()), orders),
                "historical_touched_not_through_1c_rate": safe_div(int(touch_not_1c.sum()), orders),
                "historical_touch_only_given_touch": safe_div(int(touch_not_1c.sum()), int(touch.sum())),
            }
        )
    return pd.DataFrame(rows)


def live_order_detail(probe: pd.DataFrame) -> pd.DataFrame:
    out = probe.copy()
    live_nonblank = out[list(LIVE_COLUMNS)].apply(lambda col: col.map(is_nonblank))
    out["live_row"] = live_nonblank.any(axis=1)
    out["live_status_norm"] = out["live_status"].map(lambda value: str(value).strip().lower() if is_nonblank(value) else "")
    out["live_touched_bool"] = out["live_touched_observed"].map(parse_bool).astype("boolean")
    out["live_touch_known"] = out["live_touched_bool"].notna()
    out["live_touched"] = out["live_touched_bool"].fillna(False).astype(bool)
    out["live_filled_qty_num"] = pd.to_numeric(out["live_filled_qty"], errors="coerce")
    out["live_intended_qty_num"] = pd.to_numeric(out["live_intended_qty"], errors="coerce")
    out["live_submitted_qty_num"] = pd.to_numeric(out["live_submitted_qty"], errors="coerce")
    out["live_submitted_limit_price_num"] = pd.to_numeric(out["live_submitted_limit_price"], errors="coerce")
    out["live_avg_fill_price_num"] = pd.to_numeric(out["live_avg_fill_price"], errors="coerce")
    out["estimated_full_qty_num"] = pd.to_numeric(out["estimated_full_qty"], errors="coerce")
    out["estimated_intended_qty_num"] = pd.to_numeric(out["estimated_intended_qty"], errors="coerce")
    out["expected_order_qty_num"] = out["estimated_intended_qty_num"].where(
        out["estimated_intended_qty_num"].notna(),
        out["estimated_full_qty_num"],
    )
    out["audit_intended_qty_num"] = out["live_intended_qty_num"].where(
        out["live_intended_qty_num"].notna(),
        out["expected_order_qty_num"],
    )
    out["audit_submitted_qty_num"] = out["live_submitted_qty_num"].where(
        out["live_submitted_qty_num"].notna(),
        out["audit_intended_qty_num"],
    )
    status_filled = out["live_status_norm"].str.contains("fill", na=False)
    out["live_filled"] = (out["live_filled_qty_num"].fillna(0) > 0) | status_filled
    out["live_submitted_qty_known"] = out["live_submitted_qty_num"].notna()
    out["live_intended_qty_known"] = out["live_intended_qty_num"].notna()
    out["live_missing_submitted_qty"] = out["live_row"] & ~out["live_submitted_qty_known"]
    out["live_qty_mismatch"] = (
        out["live_row"]
        & out["live_submitted_qty_known"]
        & out["expected_order_qty_num"].notna()
        & ((out["live_submitted_qty_num"] - out["expected_order_qty_num"]).abs() > 0.5)
    )
    out["live_submitted_vs_expected_ratio"] = out.apply(
        lambda row: safe_div(float_or_zero(row["live_submitted_qty_num"]), float_or_zero(row["expected_order_qty_num"])),
        axis=1,
    )
    out["live_touched_unfilled"] = out["live_touched"] & ~out["live_filled"]
    out["live_partial_fill"] = (
        (out["live_filled_qty_num"].fillna(0) > 0)
        & (out["audit_submitted_qty_num"].fillna(0) > 0)
        & (out["live_filled_qty_num"] < out["audit_submitted_qty_num"])
    )
    out["live_fill_fraction"] = out.apply(
        lambda row: safe_div(float_or_zero(row["live_filled_qty_num"]), float_or_zero(row["audit_submitted_qty_num"])),
        axis=1,
    )
    if "wf_ext_open_path_gate_downscaled" in out.columns:
        out["open_path_gate_downscaled"] = out["wf_ext_open_path_gate_downscaled"].map(parse_bool).fillna(False)
    else:
        out["open_path_gate_downscaled"] = False
    if "wf_ext_open_path_gate" not in out.columns:
        out["wf_ext_open_path_gate"] = ""
    if "wf_shadow_full_tier_quality_full_tier" in out.columns:
        out["shadow_full_tier_quality_full_tier"] = (
            out["wf_shadow_full_tier_quality_full_tier"].map(parse_bool).fillna(False)
        )
    else:
        out["shadow_full_tier_quality_full_tier"] = False
    if "wf_shadow_full_tier_quality_would_block" in out.columns:
        out["shadow_full_tier_quality_would_block"] = (
            out["wf_shadow_full_tier_quality_would_block"].map(parse_bool).fillna(False)
        )
    else:
        out["shadow_full_tier_quality_would_block"] = False
    if "wf_shadow_full_tier_quality_gate" not in out.columns:
        out["wf_shadow_full_tier_quality_gate"] = ""
    out["live_entry_adverse_cents"] = out.apply(entry_adverse_cents, axis=1)
    out["live_fill_latency_seconds"] = out.apply(fill_latency_seconds, axis=1)
    return out


def live_policy_audit(detail: pd.DataFrame, historical: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    historical_by_policy = {row["paper_policy"]: row for row in historical.to_dict("records")}
    rows: list[dict[str, Any]] = []
    for policy, group in detail.groupby("paper_policy", sort=True):
        live = group[group["live_row"]].copy()
        live_orders = len(live)
        touched_known = live[live["live_touch_known"]]
        touched = live[live["live_touched"]]
        filled = live[live["live_filled"]]
        touched_unfilled = live[live["live_touched_unfilled"]]
        partial = live[live["live_partial_fill"]]
        hist = historical_by_policy.get(policy, {})
        hist_touch_only = float(hist.get("historical_touch_only_given_touch") or 0.0)
        queue_threshold = hist_touch_only + float(args.queue_miss_margin)
        queue_miss_rate = safe_div(len(touched_unfilled), len(touched))
        avg_adverse = avg_number(filled["live_entry_adverse_cents"]) if len(filled) else 0.0
        recommendation = recommendation_for_policy(
            live_orders=live_orders,
            live_touched=len(touched),
            queue_miss_rate=queue_miss_rate,
            queue_threshold=queue_threshold,
            avg_adverse_cents=avg_adverse,
            args=args,
        )
        rows.append(
            {
                "paper_policy": policy,
                "historical_probe_orders": int(hist.get("probe_orders", len(group))),
                "historical_touch_rate": float(hist.get("historical_touch_rate") or 0.0),
                "historical_through_1c_rate": float(hist.get("historical_through_1c_rate") or 0.0),
                "historical_touch_only_given_touch": hist_touch_only,
                "queue_miss_warning_threshold": queue_threshold,
                "live_orders": live_orders,
                "live_touch_known_orders": len(touched_known),
                "live_touched_orders": len(touched),
                "live_filled_orders": len(filled),
                "live_touched_unfilled_orders": len(touched_unfilled),
                "live_partial_fill_orders": len(partial),
                "live_submitted_qty_known_orders": int(live["live_submitted_qty_known"].sum()),
                "live_missing_submitted_qty_orders": int(live["live_missing_submitted_qty"].sum()),
                "live_qty_mismatch_orders": int(live["live_qty_mismatch"].sum()),
                "live_fill_rate": safe_div(len(filled), live_orders),
                "live_queue_miss_rate": queue_miss_rate,
                "live_partial_fill_rate": safe_div(len(partial), len(filled)),
                "live_share_completion": safe_div(
                    live["live_filled_qty_num"].fillna(0).sum(),
                    live["audit_submitted_qty_num"].fillna(0).sum(),
                ),
                "live_submitted_vs_expected_ratio": safe_div(
                    live["live_submitted_qty_num"].fillna(0).sum(),
                    live["expected_order_qty_num"].fillna(0).sum(),
                ),
                "avg_live_fill_fraction": avg_number(filled["live_fill_fraction"]) if len(filled) else 0.0,
                "avg_live_entry_adverse_cents": avg_adverse,
                "avg_live_fill_latency_seconds": avg_number(filled["live_fill_latency_seconds"]) if len(filled) else 0.0,
                "recommendation": recommendation,
            }
        )
    return pd.DataFrame(rows)


def live_gate_audit(detail: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if detail.empty:
        return pd.DataFrame(rows)
    group_columns = ["paper_policy", "open_path_gate_downscaled"]
    for (policy, downscaled), group in detail.groupby(group_columns, sort=True):
        live = group[group["live_row"]].copy()
        touched = live[live["live_touched"]]
        filled = live[live["live_filled"]]
        rows.append(
            {
                "paper_policy": policy,
                "open_path_gate_downscaled": bool(downscaled),
                "probe_orders": int(len(group)),
                "probe_touched_orders": int(group["touch_hit"].map(parse_bool).fillna(False).sum()),
                "probe_through_2c_orders": int(group["through_2c_hit"].map(parse_bool).fillna(False).sum())
                if "through_2c_hit" in group.columns
                else 0,
                "live_orders": int(len(live)),
                "live_touched_orders": int(len(touched)),
                "live_filled_orders": int(len(filled)),
                "live_missing_submitted_qty_orders": int(live["live_missing_submitted_qty"].sum()) if len(live) else 0,
                "live_qty_mismatch_orders": int(live["live_qty_mismatch"].sum()) if len(live) else 0,
                "live_share_completion": safe_div(
                    live["live_filled_qty_num"].fillna(0).sum(),
                    live["audit_submitted_qty_num"].fillna(0).sum(),
                )
                if len(live)
                else 0.0,
                "live_queue_miss_rate": safe_div(int(live["live_touched_unfilled"].sum()), len(touched)),
            }
        )
    return pd.DataFrame(rows)


def live_shadow_full_tier_quality_audit(detail: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if detail.empty:
        return pd.DataFrame(rows)
    group_columns = [
        "paper_policy",
        "shadow_full_tier_quality_full_tier",
        "shadow_full_tier_quality_would_block",
    ]
    for (policy, full_tier, would_block), group in detail.groupby(group_columns, sort=True):
        live = group[group["live_row"]].copy()
        touched = live[live["live_touched"]]
        filled = live[live["live_filled"]]
        rows.append(
            {
                "paper_policy": policy,
                "shadow_full_tier_quality_full_tier": bool(full_tier),
                "shadow_full_tier_quality_would_block": bool(would_block),
                "shadow_gate_name": first_nonblank(group.get("wf_shadow_full_tier_quality_gate")),
                "probe_orders": int(len(group)),
                "probe_touched_orders": int(group["touch_hit"].map(parse_bool).fillna(False).sum()),
                "probe_through_2c_orders": int(group["through_2c_hit"].map(parse_bool).fillna(False).sum())
                if "through_2c_hit" in group.columns
                else 0,
                "live_orders": int(len(live)),
                "live_touched_orders": int(len(touched)),
                "live_filled_orders": int(len(filled)),
                "live_missing_submitted_qty_orders": int(live["live_missing_submitted_qty"].sum()) if len(live) else 0,
                "live_qty_mismatch_orders": int(live["live_qty_mismatch"].sum()) if len(live) else 0,
                "live_share_completion": safe_div(
                    live["live_filled_qty_num"].fillna(0).sum(),
                    live["audit_submitted_qty_num"].fillna(0).sum(),
                )
                if len(live)
                else 0.0,
                "live_queue_miss_rate": safe_div(int(live["live_touched_unfilled"].sum()), len(touched)),
            }
        )
    return pd.DataFrame(rows)


def recommendation_for_policy(
    *,
    live_orders: int,
    live_touched: int,
    queue_miss_rate: float,
    queue_threshold: float,
    avg_adverse_cents: float,
    args: argparse.Namespace,
) -> str:
    if live_orders == 0:
        return "collect_live_fills"
    if live_orders < int(args.min_live_orders) or live_touched < int(args.min_live_touched):
        return "sample_too_small_keep_collecting"
    if queue_miss_rate > queue_threshold:
        return "queue_miss_high_use_patient_or_reduce_size"
    if avg_adverse_cents > float(args.adverse_cents_warning):
        return "entry_adverse_high_review_limit_and_size"
    return "execution_ok_continue_monitoring"


def policy_decision(audit: pd.DataFrame, primary_policy: str) -> dict[str, Any]:
    if audit.empty:
        return {"policy": primary_policy, "action": "collect_live_fills", "reason": "no policies found"}
    primary = audit[audit["paper_policy"] == primary_policy]
    row = primary.iloc[0].to_dict() if len(primary) else audit.iloc[0].to_dict()
    recommendation = str(row["recommendation"])
    if recommendation == "collect_live_fills":
        action = "collect_live_fills_before_policy_change"
    elif recommendation == "sample_too_small_keep_collecting":
        action = "keep_base_policy_until_sample_is_large_enough"
    elif recommendation == "queue_miss_high_use_patient_or_reduce_size":
        action = "switch_to_patient_defense_or_reduce_size"
    elif recommendation == "entry_adverse_high_review_limit_and_size":
        action = "review_adverse_selection_before_scaling"
    else:
        action = "keep_original_limit_and_monitor"
    return {
        "policy": row["paper_policy"],
        "action": action,
        "reason": recommendation,
        "live_orders": int(row["live_orders"]),
        "live_touched_orders": int(row["live_touched_orders"]),
        "live_queue_miss_rate": float(row["live_queue_miss_rate"]),
        "queue_miss_warning_threshold": float(row["queue_miss_warning_threshold"]),
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    decision = summary["decision"]
    audit = summary["live_policy_audit"]
    gate_audit = summary["live_gate_audit"]
    shadow_gate_audit = summary["live_shadow_full_tier_quality_audit"]
    hist = summary["historical_probe_summary"]
    outputs = summary["outputs"]
    lines = [
        "# TQQQ Live Fill Policy Audit",
        "",
        "## Decision",
        "",
        f"- action: `{decision['action']}`",
        f"- policy evaluated: `{decision['policy']}`",
        f"- reason: `{decision['reason']}`",
        f"- live orders: {decision['live_orders']}",
        f"- live touched orders: {decision['live_touched_orders']}",
        f"- live queue miss rate: {decision['live_queue_miss_rate']:.1%}",
        f"- warning threshold: {decision['queue_miss_warning_threshold']:.1%}",
        "",
        "## Historical Proxy",
        "",
        "| policy | orders | touch | through1c | touch-only given touch |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in hist:
        lines.append(
            f"| `{row['paper_policy']}` | {row['probe_orders']} | "
            f"{row['historical_touch_rate']:.1%} | {row['historical_through_1c_rate']:.1%} | "
            f"{row['historical_touch_only_given_touch']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Live Audit",
            "",
            "| policy | live orders | touched | filled | touched-unfilled | missing qty | qty mismatch | submitted/expected | queue miss | fill rate | share completion | avg adverse cents | recommendation |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in audit:
        lines.append(
            f"| `{row['paper_policy']}` | {row['live_orders']} | {row['live_touched_orders']} | "
            f"{row['live_filled_orders']} | {row['live_touched_unfilled_orders']} | "
            f"{row['live_missing_submitted_qty_orders']} | {row['live_qty_mismatch_orders']} | "
            f"{row['live_submitted_vs_expected_ratio']:.1%} | "
            f"{row['live_queue_miss_rate']:.1%} | {row['live_fill_rate']:.1%} | "
            f"{row['live_share_completion']:.1%} | {row['avg_live_entry_adverse_cents']:.2f} | "
            f"`{row['recommendation']}` |"
        )
    lines.extend(
        [
            "",
            "## Gate Audit",
            "",
            "| policy | downscaled | probe orders | probe touched | probe through2c | live orders | touched | filled | missing qty | qty mismatch | share completion | queue miss |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in gate_audit:
        lines.append(
            f"| `{row['paper_policy']}` | `{row['open_path_gate_downscaled']}` | "
            f"{row['probe_orders']} | {row['probe_touched_orders']} | {row['probe_through_2c_orders']} | "
            f"{row['live_orders']} | {row['live_touched_orders']} | {row['live_filled_orders']} | "
            f"{row['live_missing_submitted_qty_orders']} | {row['live_qty_mismatch_orders']} | "
            f"{row['live_share_completion']:.1%} | {row['live_queue_miss_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Shadow Full-Tier Quality Audit",
            "",
            "| policy | full-tier | would-block | probe orders | probe touched | probe through2c | live orders | touched | filled | missing qty | qty mismatch | share completion | queue miss |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in shadow_gate_audit:
        lines.append(
            f"| `{row['paper_policy']}` | `{row['shadow_full_tier_quality_full_tier']}` | "
            f"`{row['shadow_full_tier_quality_would_block']}` | "
            f"{row['probe_orders']} | {row['probe_touched_orders']} | {row['probe_through_2c_orders']} | "
            f"{row['live_orders']} | {row['live_touched_orders']} | {row['live_filled_orders']} | "
            f"{row['live_missing_submitted_qty_orders']} | {row['live_qty_mismatch_orders']} | "
            f"{row['live_share_completion']:.1%} | {row['live_queue_miss_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Read",
            "",
            "- This is not an alpha report; it measures whether the backtest's limit-fill manufacturing assumption survives contact with broker execution.",
            "- The key metric is live touched-but-unfilled orders divided by live touched orders.",
            "- Compare that metric to historical touch-only ambiguity, not to the model win rate.",
            "- A high queue miss rate means the mark was a story: use the patient limit defense or lower size before making limits more aggressive.",
            "",
            "## Fill Columns",
            "",
            "- `live_touched_observed`: `true` if the live/paper market touched the limit while the order was working; `false` if it never touched.",
            "- `live_intended_qty`: strategy-intended shares before broker/order-entry changes.",
            "- `live_submitted_qty`: shares actually submitted to the broker; this is audited against the gate-adjusted intended size.",
            "- `live_submitted_limit_price`: limit price actually submitted; adverse-entry cents use this value when present.",
            "- `live_filled_qty`: broker-filled shares. Use 0 for explicitly unfilled orders.",
            "- `live_avg_fill_price`: broker average entry price.",
            "- `live_first_fill_at` and `live_last_fill_at`: timestamps from broker/order logs.",
            "- `live_cancel_reason`: use values like `timeout`, `manual_cancel`, `risk_stop`, or `broker_reject`.",
            "",
            "## Files",
            "",
            f"- order audit: `{outputs['detail_csv']}`",
            f"- policy audit: `{outputs['audit_csv']}`",
            f"- gate audit: `{outputs['gate_audit_csv']}`",
            f"- shadow full-tier quality audit: `{outputs['shadow_gate_audit_csv']}`",
            f"- summary JSON: `{outputs['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def entry_adverse_cents(row: pd.Series) -> float:
    fill = row.get("live_avg_fill_price_num")
    submitted_limit = row.get("live_submitted_limit_price_num")
    limit = submitted_limit if is_finite_number(submitted_limit) else row.get("paper_limit_price")
    if not is_finite_number(fill) or not is_finite_number(limit):
        return 0.0
    fill_f = float(fill)
    limit_f = float(limit)
    side = str(row.get("side", "")).lower()
    if side == "short":
        return (limit_f - fill_f) * 100.0
    return (fill_f - limit_f) * 100.0


def fill_latency_seconds(row: pd.Series) -> float:
    start = parse_timestamp(row.get("live_submitted_at"))
    first = parse_timestamp(row.get("live_first_fill_at"))
    if start is None or first is None:
        return 0.0
    return max(0.0, (first - start).total_seconds())


def parse_timestamp(value: Any) -> pd.Timestamp | None:
    if not is_nonblank(value):
        return None
    try:
        ts = pd.to_datetime(value, utc=True)
    except Exception:
        return None
    if pd.isna(ts):
        return None
    return ts


def parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "filled", "touched"}:
        return True
    if text in {"false", "0", "no", "n", "untouched", "not_touched"}:
        return False
    return None


def is_nonblank(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return str(value).strip() != ""


def first_nonblank(values: Any) -> str:
    if values is None:
        return ""
    for value in values:
        if is_nonblank(value):
            return str(value)
    return ""


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def float_or_zero(value: Any) -> float:
    return float(value) if is_finite_number(value) else 0.0


def is_finite_number(value: Any) -> bool:
    try:
        number = float(value)
    except Exception:
        return False
    return math.isfinite(number)


def avg_number(values: Any) -> float:
    nums: list[float] = []
    for value in values:
        if is_finite_number(value):
            nums.append(float(value))
    return sum(nums) / len(nums) if nums else 0.0


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, tuple):
        return [to_native(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
