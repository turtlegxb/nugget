from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SIGNALS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_online_source_ext_floor094_20260629_v1"
    / "online_source_signals_label_free.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_noquota_floor094_gap15_action_policy_inputs_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a no-daily-quota limit-action universe from online_all_floor source signals."
    )
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--selection", default="online_all_floor0.94")
    parser.add_argument("--bracket", default="t1.00_s0.30_h55")
    parser.add_argument("--offset-cents", default="3,4,5,6")
    parser.add_argument("--entry-timeout-bars", default="1,2,3,4")
    parser.add_argument("--min-gap-bars", type=int, default=15)
    parser.add_argument("--entry-start-minute", type=int, default=570)
    parser.add_argument("--entry-cutoff-minute", type=int, default=930)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    signals = pd.read_csv(args.signals)
    signals["session_date"] = signals["session_date"].astype(str)
    signals["selection"] = signals["selection"].astype(str)
    signals["bracket"] = signals["bracket"].astype(str)
    signals["side"] = signals["side"].astype(str)
    signals["minute"] = pd.to_numeric(signals["minute"], errors="coerce")
    signals["signal_index"] = pd.to_numeric(signals["signal_index"], errors="raise").astype(int)
    signals["close"] = pd.to_numeric(signals["close"], errors="raise")

    matched = signals[
        signals["selection"].eq(args.selection)
        & signals["bracket"].eq(args.bracket)
        & signals["side"].eq("long")
        & signals["minute"].between(args.entry_start_minute, args.entry_cutoff_minute - 1)
    ].copy()
    if matched.empty:
        raise RuntimeError("No signals matched the requested selection, bracket, side, and time window.")

    selected = apply_chronological_gap(matched, int(args.min_gap_bars))
    offsets = parse_int_csv(args.offset_cents)
    timeouts = parse_int_csv(args.entry_timeout_bars)
    orders = build_orders(selected, offsets, timeouts, args)
    seed = build_seed(selected, args)

    outputs = {
        "orders_csv": args.out_dir / "noquota_action_policy_orders.csv",
        "seed_universe_csv": args.out_dir / "noquota_action_policy_seed_universe.csv",
        "selected_signals_csv": args.out_dir / "noquota_gap_selected_signals.csv",
        "summary_json": args.out_dir / "noquota_action_policy_input_summary.json",
        "summary_csv": args.out_dir / "noquota_action_policy_input_summary.csv",
        "report": args.out_dir / "noquota_action_policy_input_report.md",
    }
    selected.to_csv(outputs["selected_signals_csv"], index=False)
    orders.to_csv(outputs["orders_csv"], index=False)
    seed.to_csv(outputs["seed_universe_csv"], index=False)

    summary = summarize(args, signals, matched, selected, orders, outputs)
    pd.DataFrame([flatten_for_csv(summary)]).to_csv(outputs["summary_csv"], index=False)
    outputs["summary_json"].write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs["report"].write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(to_native({"decision": summary["decision"], "selected_signals": summary["selected_signals"], "orders": summary["orders"], "report": str(outputs["report"])}), indent=2, sort_keys=True))
    return 0


def apply_chronological_gap(signals: pd.DataFrame, min_gap_bars: int) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for _, day in signals.sort_values(["session_date", "signal_index", "wf_prob"]).groupby("session_date", sort=True):
        last_kept_index: int | None = None
        for _, row in day.sort_values(["signal_index", "wf_prob"], ascending=[True, False]).iterrows():
            signal_index = int(row["signal_index"])
            if last_kept_index is None or signal_index - last_kept_index >= min_gap_bars:
                rows.append(row)
                last_kept_index = signal_index
    if not rows:
        return signals.head(0).copy()
    selected = pd.DataFrame(rows).reset_index(drop=True)
    selected["source_selection"] = selected["selection"]
    selected["selection"] = f"{selected['selection'].iloc[0]}_chronogap{min_gap_bars}"
    selected["source_is_live_causal_intraday"] = True
    selected["source_selection_rule"] = (
        f"online threshold/all eligible, chronological first signal after {min_gap_bars} bars; "
        "no daily top-score, no daily quota"
    )
    return selected


def build_orders(
    selected: pd.DataFrame,
    offsets: list[int],
    timeouts: list[int],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    base_selection = str(selected["selection"].iloc[0])
    base_key = f"noquota_online_limit|long|{base_selection}|{args.bracket}"
    motif = "noquota_online_limit"
    for signal in selected.to_dict("records"):
        close = float(signal["close"])
        for offset in offsets:
            limit_price = round_cent(close - float(offset) / 100.0)
            for timeout in timeouts:
                variant = f"noquota_gap{int(args.min_gap_bars):02d}_off{offset:02d}c_to{timeout}"
                row = dict(signal)
                row.update(
                    {
                        "motif": motif,
                        "side": "long",
                        "variant": variant,
                        "base_key": base_key,
                        "limit_price": limit_price,
                        "entry_timeout_bars": int(timeout),
                        "source_bracket": str(signal.get("bracket", args.bracket)),
                        "source_close": close,
                        "no_daily_top_score": True,
                        "no_daily_quota": True,
                        "chronological_gap_bars": int(args.min_gap_bars),
                    }
                )
                rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price", "entry_timeout_bars"])


def build_seed(selected: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    base_selection = str(selected["selection"].iloc[0])
    base_key = f"noquota_online_limit|long|{base_selection}|{args.bracket}"
    return pd.DataFrame(
        [
            {
                "base_key": base_key,
                "motif": "noquota_online_limit",
                "side": "long",
                "variant": "all_offsets_timeouts",
                "window_name": "all",
                "entry_start_minute": int(pd.to_numeric(selected["minute"], errors="coerce").min()),
                "entry_cutoff_minute": int(pd.to_numeric(selected["minute"], errors="coerce").max()) + 1,
                "base_train_signal_count": int(len(selected)),
                "filter_key": "all",
                "filter_feature": "signal_index",
                "filter_op": f"gap_ge_{int(args.min_gap_bars)}",
                "filter_quantile": 0.0,
                "threshold_train_count": int(len(selected)),
            }
        ]
    )


def summarize(
    args: argparse.Namespace,
    signals: pd.DataFrame,
    matched: pd.DataFrame,
    selected: pd.DataFrame,
    orders: pd.DataFrame,
    outputs: dict[str, Path],
) -> dict[str, Any]:
    matched_per_day = matched.groupby("session_date").size()
    selected_per_day = selected.groupby("session_date").size()
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "decision": "noquota_chronological_gap_action_policy_inputs_built",
        "signals_csv": str(args.signals),
        "selection": args.selection,
        "bracket": args.bracket,
        "min_gap_bars": int(args.min_gap_bars),
        "entry_start_minute": int(args.entry_start_minute),
        "entry_cutoff_minute": int(args.entry_cutoff_minute),
        "source_rows": int(len(signals)),
        "matched_rows_before_gap": int(len(matched)),
        "matched_sessions_before_gap": int(matched["session_date"].nunique()),
        "matched_max_signals_per_session_before_gap": int(matched_per_day.max()) if len(matched_per_day) else 0,
        "selected_signals": int(len(selected)),
        "selected_sessions": int(selected["session_date"].nunique()),
        "selected_max_signals_per_session": int(selected_per_day.max()) if len(selected_per_day) else 0,
        "selected_avg_signals_per_session": float(selected_per_day.mean()) if len(selected_per_day) else 0.0,
        "orders": int(len(orders)),
        "offset_cents": args.offset_cents,
        "entry_timeout_bars": args.entry_timeout_bars,
        "no_future_audit": {
            "source_rule": "online threshold/all eligible",
            "chronological_gap_uses_only_prior_kept_signal_index": True,
            "no_daily_top_score": True,
            "no_daily_quota": True,
            "does_not_read_future_same_day_scores_for_selection": True,
        },
        "outputs": {key: str(value) for key, value in outputs.items()},
    }


def render_report(summary: dict[str, Any]) -> str:
    audit = summary["no_future_audit"]
    lines = [
        "# TQQQ No-Quota Action-Policy Inputs",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- source selection: `{summary['selection']}`",
        f"- bracket: `{summary['bracket']}`",
        f"- chronological gap bars: `{summary['min_gap_bars']}`",
        "",
        "## Counts",
        "",
        f"- source rows: `{summary['source_rows']}`",
        f"- matched rows before gap: `{summary['matched_rows_before_gap']}`",
        f"- matched sessions before gap: `{summary['matched_sessions_before_gap']}`",
        f"- matched max signals/session before gap: `{summary['matched_max_signals_per_session_before_gap']}`",
        f"- selected signals after gap: `{summary['selected_signals']}`",
        f"- selected sessions after gap: `{summary['selected_sessions']}`",
        f"- selected max signals/session: `{summary['selected_max_signals_per_session']}`",
        f"- selected avg signals/session: `{summary['selected_avg_signals_per_session']:.2f}`",
        f"- action orders: `{summary['orders']}`",
        "",
        "## No-Future Audit",
        "",
        f"- source rule: `{audit['source_rule']}`",
        f"- chronological gap uses only prior kept signal index: `{audit['chronological_gap_uses_only_prior_kept_signal_index']}`",
        f"- no daily top-score: `{audit['no_daily_top_score']}`",
        f"- no daily quota: `{audit['no_daily_quota']}`",
        f"- does not read future same-day scores for selection: `{audit['does_not_read_future_same_day_scores_for_selection']}`",
        "",
        "## Files",
        "",
        f"- selected signals: `{summary['outputs']['selected_signals_csv']}`",
        f"- orders: `{summary['outputs']['orders_csv']}`",
        f"- seed universe: `{summary['outputs']['seed_universe_csv']}`",
        "",
        "## Next",
        "",
        "- Run `scan_tqqq_limit_action_policy_ml.py` on this no-quota action universe.",
        "- Evaluate q0.45/q0.50-style action-score gates only after the no-quota source is retrained.",
        "",
    ]
    return "\n".join(lines)


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(item.strip())) for item in raw.split(",") if item.strip()]


def round_cent(value: float) -> float:
    return round(round(value * 100.0) / 100.0, 2)


def flatten_for_csv(summary: dict[str, Any]) -> dict[str, Any]:
    out = {key: value for key, value in summary.items() if not isinstance(value, (dict, list))}
    for key, value in summary["outputs"].items():
        out[key] = value
    return out


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
