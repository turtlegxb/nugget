from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ACTION_INPUT_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"
    / "fast_resolution_action_policy_input_summary.csv"
)
DEFAULT_QUOTA_SOURCE_SIGNALS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_ml_extended_retrain_focus_20260628_v1"
    / "selected_signals.csv"
)
DEFAULT_ONLINE_FLOOR_SCAN = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_online_source_floor_scan_20260629_v1"
    / "online_source_floor_scan.csv"
)
DEFAULT_ONLINE_FLOOR_055_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_online_source_ext_floor055_20260629_v1"
    / "online_source_signal_summary.json"
)
DEFAULT_ONLINE_FLOOR_094_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_online_source_ext_floor094_20260629_v1"
    / "online_source_signal_summary.json"
)
DEFAULT_QUOTA_SCRIPT = ROOT_DIR / "scripts/mine_tqqq_quota_regime_ml.py"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_q045_upstream_quota_source_audit_20260629_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether the q0.45/q0.50 action-policy source stream depends on daily quota/top-score selection."
    )
    parser.add_argument("--action-input-summary", type=Path, default=DEFAULT_ACTION_INPUT_SUMMARY)
    parser.add_argument("--quota-source-signals", type=Path, default=DEFAULT_QUOTA_SOURCE_SIGNALS)
    parser.add_argument("--online-floor-scan", type=Path, default=DEFAULT_ONLINE_FLOOR_SCAN)
    parser.add_argument("--online-floor055-summary", type=Path, default=DEFAULT_ONLINE_FLOOR_055_SUMMARY)
    parser.add_argument("--online-floor094-summary", type=Path, default=DEFAULT_ONLINE_FLOOR_094_SUMMARY)
    parser.add_argument("--quota-script", type=Path, default=DEFAULT_QUOTA_SCRIPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    input_summary = load_single_row_csv(args.action_input_summary)
    source_path = Path(str(input_summary.get("signals") or args.quota_source_signals))
    if not source_path.is_absolute():
        source_path = ROOT_DIR / source_path
    source = pd.read_csv(source_path)
    source["session_date"] = source["session_date"].astype(str)
    source["selection"] = source["selection"].astype(str)
    source["bracket"] = source["bracket"].astype(str)

    selection = str(input_summary.get("selection", ""))
    bracket = str(input_summary.get("bracket", ""))
    matched = source[source["selection"].eq(selection) & source["bracket"].eq(bracket)].copy()
    per_day = matched.groupby("session_date").size() if len(matched) else pd.Series(dtype=int)
    selection_counts = source["selection"].value_counts().to_dict()
    matched_selection_looks_quota = bool(re.match(r"^top\d+_floor\d+\.\d+$", selection))
    quota_size = parse_quota(selection)

    quota_impl = audit_quota_implementation(args.quota_script)
    online_rows = load_online_context(args)

    no_daily_quota_goal_pass = not matched_selection_looks_quota and not quota_impl["selects_groupby_session_head_quota"]
    online_signal_time_pass = not matched_selection_looks_quota

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "decision": "q045_q050_upstream_source_uses_daily_quota_top_per_session",
        "action_policy_input": {
            "summary_csv": str(args.action_input_summary),
            "signals_csv": str(source_path),
            "selection": selection,
            "bracket": bracket,
            "source_signals": int(input_summary.get("source_signals", 0) or 0),
            "action_orders": int(input_summary.get("orders", 0) or 0),
            "offset_cents": str(input_summary.get("offset_cents", "")),
            "entry_timeout_bars": str(input_summary.get("entry_timeout_bars", "")),
        },
        "source_signal_counts": {
            "source_rows_all_selections": int(len(source)),
            "selection_counts": {str(key): int(value) for key, value in selection_counts.items()},
            "matched_rows": int(len(matched)),
            "matched_sessions": int(matched["session_date"].nunique()) if len(matched) else 0,
            "matched_max_signals_per_session": int(per_day.max()) if len(per_day) else 0,
            "matched_min_signals_per_session": int(per_day.min()) if len(per_day) else 0,
            "matched_first_session": str(matched["session_date"].min()) if len(matched) else "",
            "matched_last_session": str(matched["session_date"].max()) if len(matched) else "",
            "quota_size_from_selection_name": quota_size,
        },
        "quota_implementation_audit": quota_impl,
        "current_goal_compatibility": {
            "goal_forbids_daily_quota": True,
            "goal_forbids_daily_best_score_selector": True,
            "matched_selection_looks_like_daily_quota": matched_selection_looks_quota,
            "source_groupby_session_head_quota_detected": quota_impl["selects_groupby_session_head_quota"],
            "no_daily_quota_goal_pass": no_daily_quota_goal_pass,
            "online_signal_time_pass": online_signal_time_pass,
            "q045_q050_can_remain_historical_diagnostic": True,
            "q045_q050_promotable_under_current_goal": False,
        },
        "online_noquota_context": online_rows,
        "interpretation": [
            "The q0.45/q0.50 historical chain is reproducible, but its upstream action-policy input stream was built from top1_floor0.55 selected_signals.",
            "select_daily_quota sorts eligible rows by session_date and wf_prob, then takes groupby(session_date).head(quota).",
            "That is a session-level top-score/quota selector, so it is not compatible with the current no-daily-quota/no-daily-best-score goal as a deployable live source.",
            "The next deployable research path should start from online_all_floor source signals and then bound/retrain the action universe without same-day top-score selection.",
        ],
    }

    outputs = {
        "summary_json": args.out_dir / "q045_upstream_quota_source_audit_summary.json",
        "report": args.out_dir / "q045_upstream_quota_source_audit_report.md",
    }
    outputs["summary_json"].write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    outputs["report"].write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(to_native({"decision": summary["decision"], "report": str(outputs["report"])}), indent=2, sort_keys=True))
    return 0


def load_single_row_csv(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty:
        raise RuntimeError(f"{path} is empty")
    return frame.iloc[0].to_dict()


def parse_quota(selection: str) -> int | None:
    match = re.match(r"^top(\d+)_floor", selection)
    return int(match.group(1)) if match else None


def audit_quota_implementation(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    function = extract_function(text, "select_daily_quota")
    return {
        "script": str(path),
        "function_found": bool(function),
        "sorts_by_session_and_wf_prob": "session_date" in function and "wf_prob" in function,
        "wf_prob_descending_detected": "False" in function and "ascending=[True, False" in function,
        "selects_groupby_session_head_quota": ".groupby(\"session_date\"" in function and ".head(quota)" in function,
        "function_excerpt": "\n".join(function.splitlines()[:14]),
    }


def extract_function(text: str, name: str) -> str:
    pattern = re.compile(rf"^def {re.escape(name)}\(.*?(?=^def |\Z)", re.M | re.S)
    match = pattern.search(text)
    return match.group(0) if match else ""


def load_online_context(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, path in [
        ("floor055", args.online_floor055_summary),
        ("floor094", args.online_floor094_summary),
    ]:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            out[label] = {
                "decision": data.get("decision"),
                "rule": data.get("rule"),
                "score_floor": data.get("score_floor"),
                "selected_signals": data.get("selected_signals"),
                "selected_sessions": data.get("selected_sessions"),
                "max_signals_per_day": data.get("max_signals_per_day"),
                "signals_csv": data.get("signals_csv"),
            }
    if args.online_floor_scan.exists():
        scan = pd.read_csv(args.online_floor_scan)
        out["floor_scan"] = {
            "csv": str(args.online_floor_scan),
            "rows": int(len(scan)),
            "recommended_by_smallest_estimated_action_rows": scan.sort_values("estimated_action_rows").tail(0).to_dict("records"),
            "floor_097": scan[scan["score_floor"].round(4).eq(0.97)].to_dict("records"),
        }
    return out


def render_report(summary: dict[str, Any]) -> str:
    compat = summary["current_goal_compatibility"]
    counts = summary["source_signal_counts"]
    action = summary["action_policy_input"]
    quota = summary["quota_implementation_audit"]
    online = summary["online_noquota_context"]

    lines = [
        "# TQQQ q0.45/q0.50 Upstream Source Audit",
        "",
        "## Decision",
        "",
        f"- decision: `{summary['decision']}`",
        f"- q0.45/q0.50 promotable under current goal: `{compat['q045_q050_promotable_under_current_goal']}`",
        f"- can remain historical diagnostic: `{compat['q045_q050_can_remain_historical_diagnostic']}`",
        "",
        "## Historical q0.45 Source Input",
        "",
        f"- signals csv: `{action['signals_csv']}`",
        f"- selection: `{action['selection']}`",
        f"- bracket: `{action['bracket']}`",
        f"- source signals: `{action['source_signals']}`",
        f"- action orders: `{action['action_orders']}`",
        f"- offset cents: `{action['offset_cents']}`",
        f"- entry timeout bars: `{action['entry_timeout_bars']}`",
        "",
        "## Source Counts",
        "",
        f"- all source selected_signal rows: `{counts['source_rows_all_selections']}`",
        f"- matched rows: `{counts['matched_rows']}`",
        f"- matched sessions: `{counts['matched_sessions']}`",
        f"- matched max signals/session: `{counts['matched_max_signals_per_session']}`",
        f"- matched first/last session: `{counts['matched_first_session']}` -> `{counts['matched_last_session']}`",
        f"- quota size from selection name: `{counts['quota_size_from_selection_name']}`",
        "",
        "## Implementation Evidence",
        "",
        f"- quota function found: `{quota['function_found']}`",
        f"- sorts by session and wf_prob: `{quota['sorts_by_session_and_wf_prob']}`",
        f"- wf_prob descending detected: `{quota['wf_prob_descending_detected']}`",
        f"- groupby(session_date).head(quota): `{quota['selects_groupby_session_head_quota']}`",
        "",
        "```python",
        str(quota["function_excerpt"]),
        "```",
        "",
        "## Goal Compatibility",
        "",
        f"- goal forbids daily quota: `{compat['goal_forbids_daily_quota']}`",
        f"- goal forbids daily best-score selector: `{compat['goal_forbids_daily_best_score_selector']}`",
        f"- matched selection looks like daily quota: `{compat['matched_selection_looks_like_daily_quota']}`",
        f"- no-daily-quota goal pass: `{compat['no_daily_quota_goal_pass']}`",
        f"- online signal-time pass: `{compat['online_signal_time_pass']}`",
        "",
        "## No-Quota Context",
        "",
    ]
    for label in ["floor055", "floor094"]:
        if label in online:
            item = online[label]
            lines.extend(
                [
                    f"- {label}: `{item['selected_signals']}` signals, `{item['selected_sessions']}` sessions, max/day `{item['max_signals_per_day']}`, rule `{item['rule']}`",
                ]
            )
    floor_097 = online.get("floor_scan", {}).get("floor_097", [])
    if floor_097:
        row = floor_097[0]
        lines.append(
            f"- floor0.97 scan row: `{int(row['signals'])}` signals, `{int(row['signal_sessions'])}` sessions, estimated action rows `{int(row['estimated_action_rows'])}`"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The historical q0.45/q0.50 chain remains useful as a reproducible diagnostic artifact.",
            "- It should not be promoted under the current goal because its upstream source uses session-level top1 selection.",
            "- The next deployable path should start from `online_all_floor` source signals and use chronological replay/overlap controls instead of same-day top-score selection.",
            "",
        ]
    )
    return "\n".join(lines)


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
