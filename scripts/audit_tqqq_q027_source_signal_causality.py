from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SELECTED_SIGNALS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_ml_extended_retrain_focus_20260628_v1"
    / "selected_signals.csv"
)
DEFAULT_ACTION_INPUT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"
    / "fast_resolution_action_policy_input_summary.csv"
)
DEFAULT_ACTION_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"
    / "fast_resolution_action_policy_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_q027_source_signal_causality_audit_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether q0.27 upstream source signals are causal for intraday deployment."
    )
    parser.add_argument("--selected-signals", type=Path, default=DEFAULT_SELECTED_SIGNALS)
    parser.add_argument("--action-input-summary", type=Path, default=DEFAULT_ACTION_INPUT_SUMMARY)
    parser.add_argument("--action-orders", type=Path, default=DEFAULT_ACTION_ORDERS)
    parser.add_argument("--selection", default="top1_floor0.55")
    parser.add_argument("--bracket", default="t1.00_s0.30_h55")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    signals = pd.read_csv(args.selected_signals)
    signals["session_date"] = signals["session_date"].astype(str)
    active = signals[
        signals["selection"].astype(str).eq(args.selection)
        & signals["bracket"].astype(str).eq(args.bracket)
    ].copy()
    orders = pd.read_csv(args.action_orders, usecols=["session_date", "signal_index", "variant"])
    orders["session_date"] = orders["session_date"].astype(str)
    summary = pd.read_csv(args.action_input_summary)

    selected_per_day = active["session_date"].value_counts()
    order_groups = orders.groupby(["session_date", "signal_index"], dropna=False).size()
    audit = {
        "decision": "q027_source_signals_not_live_causal_due_to_daily_top1_quota",
        "selected_signals": str(args.selected_signals),
        "action_input_summary": str(args.action_input_summary),
        "action_orders": str(args.action_orders),
        "active_selection": args.selection,
        "active_bracket": args.bracket,
        "selected_signal_rows_total": int(len(signals)),
        "active_source_signals": int(len(active)),
        "active_source_sessions": int(active["session_date"].nunique()),
        "active_source_first_session": str(active["session_date"].min()) if len(active) else "",
        "active_source_last_session": str(active["session_date"].max()) if len(active) else "",
        "active_source_max_signals_per_day": int(selected_per_day.max()) if len(selected_per_day) else 0,
        "active_source_variant_values": sorted(str(value) for value in active.get("variant", pd.Series(dtype=str)).dropna().unique()),
        "active_source_selection_values": sorted(str(value) for value in active.get("selection", pd.Series(dtype=str)).dropna().unique()),
        "active_source_wf_prob": numeric_stats(active.get("wf_prob", pd.Series(dtype=float))),
        "action_orders_rows": int(len(orders)),
        "action_order_source_signal_groups": int(len(order_groups)),
        "action_order_max_rows_per_source_signal": int(order_groups.max()) if len(order_groups) else 0,
        "action_input_summary_row": summary.iloc[0].to_dict() if len(summary) else {},
        "causality_evidence": {
            "source_code_function": "mine_tqqq_quota_regime_ml.select_daily_quota",
            "sort_logic": "eligible.sort_values(['session_date', 'wf_prob', 'entry_index'], ascending=[True, False, True]).groupby('session_date').head(quota)",
            "why_not_intraday_causal": (
                "A signal selected at 10:00 can only be known to be the highest-scoring signal of the day "
                "after later same-day candidates have either occurred or failed to occur."
            ),
            "action_policy_layer_no_daily_quota_does_not_fix_source_layer": True,
        },
        "required_next_steps": [
            "Do not deploy q0.27 using top1_floor0.55 source signals.",
            "Retrain source selection as an online threshold/all-eligible stream or another rule known at signal time.",
            "Rebuild the action universe from that causal source stream, then rerun q0.27-style action-policy training and fill stress.",
        ],
    }
    json_path = args.out_dir / "q027_source_signal_causality_audit.json"
    md_path = args.out_dir / "q027_source_signal_causality_audit.md"
    json_path.write_text(json.dumps(to_native(audit), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_md(audit), encoding="utf-8")
    print(json.dumps({"decision": audit["decision"], "json": str(json_path), "markdown": str(md_path)}, indent=2, sort_keys=True))
    return 0


def numeric_stats(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"count": 0}
    return {
        "count": int(len(values)),
        "min": float(values.min()),
        "median": float(values.median()),
        "max": float(values.max()),
    }


def render_md(audit: dict[str, Any]) -> str:
    lines = [
        "# TQQQ q0.27 Source-Signal Causality Audit",
        "",
        "## Decision",
        "",
        f"- decision: `{audit['decision']}`",
        f"- active source selection: `{audit['active_selection']}`",
        f"- active bracket: `{audit['active_bracket']}`",
        "",
        "## Evidence",
        "",
        f"- active source signals: `{audit['active_source_signals']}` across `{audit['active_source_sessions']}` sessions",
        f"- source sessions: `{audit['active_source_first_session']}` -> `{audit['active_source_last_session']}`",
        f"- max source signals per day: `{audit['active_source_max_signals_per_day']}`",
        f"- source variant: `{audit['active_source_variant_values']}`",
        f"- action-order rows: `{audit['action_orders_rows']}`",
        f"- action rows per source signal: `{audit['action_order_max_rows_per_source_signal']}`",
        "",
        "## Causality Finding",
        "",
        f"- function: `{audit['causality_evidence']['source_code_function']}`",
        f"- logic: `{audit['causality_evidence']['sort_logic']}`",
        f"- issue: {audit['causality_evidence']['why_not_intraday_causal']}",
        "- The q0.27 action-policy layer can avoid daily quota, but that does not make the upstream `top1` source stream causal.",
        "",
        "## Required Next Steps",
        "",
    ]
    lines.extend(f"- {item}" for item in audit["required_next_steps"])
    lines.append("")
    return "\n".join(lines)


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
