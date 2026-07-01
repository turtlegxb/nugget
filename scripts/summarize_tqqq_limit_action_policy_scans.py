from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_action_policy_scan_summary_20260628_v1"
DEFAULT_RUNS = (
    ("all_win_patient", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_20260628_v1"),
    ("all_win_aggressive", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_aggressive_20260628_v1"),
    ("all_ev_patient", "tqqq_limit_action_policy_ml_twostage_ev_spy_pre30vol_veto_20260628_v1"),
    ("off10_15", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off10_15_20260628_v1"),
    ("off06_10_15", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off06_10_15_20260628_v1"),
    ("off10_only", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off10_only_20260628_v1"),
    ("off15_only", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off15_only_20260628_v1"),
    ("off10_only_hiq", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off10_only_hiq_20260628_v1"),
    ("off15_only_hiq", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off15_only_hiq_20260628_v1"),
    ("off10_15_hiq", "tqqq_limit_action_policy_ml_twostage_spy_pre30vol_veto_off10_15_hiq_20260628_v1"),
    ("fixed_off10_lb10wick_to3", "tqqq_limit_action_policy_ml_fixed_off10_lb10wick_to3_20260628_v1"),
    ("fixed_off15_lb10wick_to3", "tqqq_limit_action_policy_ml_fixed_off15_lb10wick_to3_20260628_v1"),
    ("fixed_off10_binary", "tqqq_limit_action_policy_ml_fixed_off10_lb10wick_to3_binarywin_20260628_v1"),
    ("fixed_off10_stressed_ev", "tqqq_limit_action_policy_ml_fixed_off10_lb10wick_to3_stressedev_20260628_v1"),
    ("fixed_off15_binary", "tqqq_limit_action_policy_ml_fixed_off15_lb10wick_to3_binarywin_20260628_v1"),
    ("fixed_off15_stressed_ev", "tqqq_limit_action_policy_ml_fixed_off15_lb10wick_to3_stressedev_20260628_v1"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize TQQQ limit action-policy ML scan runs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--research-root", type=Path, default=ROOT_DIR / "data/research")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = collect_rows(args.research_root)
    if summary.empty:
        raise SystemExit("No action-policy scan rows found.")

    summary_path = args.out_dir / "limit_action_policy_scan_summary.csv"
    report_path = args.out_dir / "limit_action_policy_scan_report.md"
    summary.to_csv(summary_path, index=False)
    report_path.write_text(render_report(summary, summary_path), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "report": str(report_path)}, indent=2))
    return 0


def collect_rows(research_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_label, run_dir_name in DEFAULT_RUNS:
        run_dir = research_root / run_dir_name
        path = run_dir / "limit_action_policy_ml_summary.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        offset_mix = selected_offset_mix(run_dir)
        for row in payload.get("top_rows", []):
            rows.append(
                {
                    "run_label": run_label,
                    "score_target": row.get("score_target"),
                    "allowed_offsets": row.get("allowed_offsets", "") or "all",
                    "quantile": row.get("quantile"),
                    "selected_orders": row.get("selected_orders"),
                    "validation_trades": row.get("validation_trades"),
                    "validation_win_rate": row.get("validation_win_rate"),
                    "validation_total_net_pnl": row.get("validation_total_net_pnl"),
                    "stress_validation_win_rate": row.get("stress_validation_win_rate"),
                    "stress_validation_total_net_pnl": row.get("stress_validation_total_net_pnl"),
                    "recent_trades": row.get("recent_trades"),
                    "recent_win_rate": row.get("recent_win_rate"),
                    "recent_total_net_pnl": row.get("recent_total_net_pnl"),
                    "all_total_net_pnl": row.get("all_total_net_pnl"),
                    "fold_auc_mean": row.get("fold_auc_mean"),
                    "duplicate_signal_groups": row.get("duplicate_signal_groups"),
                    "executable_research_pass": row.get("executable_research_pass"),
                    "hard_pass": row.get("hard_pass"),
                    "top_order_offset_mix": offset_mix,
                    "run_dir": str(run_dir.resolve()),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(
        ["executable_research_pass", "validation_total_net_pnl"],
        ascending=[False, False],
    )


def selected_offset_mix(run_dir: Path) -> str:
    path = run_dir / "limit_action_policy_ml_top_orders.csv"
    if not path.exists():
        return ""
    frame = pd.read_csv(path, usecols=["variant"])
    offsets = frame["variant"].astype(str).str.extract(r"off(\d+)c", expand=False).fillna("NA")
    counts = offsets.value_counts().sort_index()
    return ", ".join(f"off{key}:{int(value)}" for key, value in counts.items())


def render_report(summary: pd.DataFrame, summary_path: Path) -> str:
    gate = (
        (summary["validation_trades"] >= 50)
        & (summary["validation_win_rate"] >= 0.60)
        & (summary["validation_total_net_pnl"] > 0)
        & (summary["stress_validation_win_rate"] >= 0.60)
        & (summary["stress_validation_total_net_pnl"] > 0)
        & (summary["duplicate_signal_groups"] == 0)
    )
    best = summary.head(12)
    sample_ok = summary[summary["validation_trades"] >= 50].head(12)
    lines = [
        "# TQQQ Limit Action-Policy Scan",
        "",
        "## Conclusion",
        "",
        "No single-limit action-policy or fixed-action signal filter run passed the executable research gate.",
        "",
        "The unrestricted action model mostly chose shallow `off00` orders, which increased adverse selection. "
        "Restricting the action space to `off10`/`off15`, using higher signal-level quantiles, or fixing the dominant `lb10_move15bp_wick03c_to3` variant did not restore the old strict-off10 positive result. "
        "Direct fixed-action signal filters using `binary_win` and `stressed_ev` were also tested; sample-sufficient rows stayed negative, while high-win rows were too thin.",
        "",
        "## Gate",
        "",
        "- Validation trades >= 50",
        "- Validation win rate >= 60%",
        "- Validation net PnL > 0",
        "- Stressed validation win rate >= 60%",
        "- Stressed validation net PnL > 0",
        "- Duplicate signal groups = 0",
        "",
        "## Artifacts",
        "",
        f"- Summary CSV: `{summary_path}`",
        "- Scanner: `/Users/turtle/Code/nugget/scripts/scan_tqqq_limit_action_policy_ml.py`",
        "",
        "## Best Rows By Validation PnL",
        "",
        table(best),
        "",
        "## Rows With Validation Sample >= 50",
        "",
        table(sample_ok),
        "",
        "## Pass Count",
        "",
        f"- Executable research-pass rows: `{int(gate.sum())}`",
        "",
        "## Read",
        "",
        "- Best nominal row was `all_ev_patient q0.97`, but it had only 7 validation trades and still missed the 60% win target.",
        "- Best practical restricted row was `off10_15 q0.94`: 33 validation trades, 54.5% win, `$-325.38`; too thin and negative.",
        "- Sample-sufficient rows were consistently negative; for example `off10_only q0.97` had 50 validation trades, 44.0% win, `$-1,024.11`.",
        "- Fixed dominant variants also failed; the old strict-off10 positive result did not survive as a stable fixed-action signal classifier.",
        "- Direct fixed-action `binary_win`/`stressed_ev` filters did not repair this. Sample-sufficient rows were negative; the best high-win rows had only single-digit to low-teens validation trades.",
        "- The unrestricted model selected mostly shallow offsets (`off00`) in the top-order file, confirming adverse-selection risk.",
        "",
        "## Next Work",
        "",
        "Close the fixed `lb10_move15bp_wick03c_to3` action-policy branch as a promotion path. "
        "If action choice is revisited, use pairwise/ranking labels within each signal rather than row-level labels, because row-level fill probability over-rewards shallow orders. "
        "The higher-priority path is to return to the fast-resolution q0.45 branch and use extended-time features as conservative sizing/veto inputs only.",
        "",
    ]
    return "\n".join(lines)


def table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_None._"
    columns = [
        "run_label",
        "allowed_offsets",
        "score_target",
        "quantile",
        "selected_orders",
        "validation_trades",
        "validation_win_rate",
        "validation_total_net_pnl",
        "stress_validation_win_rate",
        "stress_validation_total_net_pnl",
        "recent_trades",
        "recent_win_rate",
        "recent_total_net_pnl",
    ]
    rows = ["|" + "|".join(columns) + "|", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame[columns].iterrows():
        rows.append("|" + "|".join(format_cell(col, row[col]) for col in columns) + "|")
    return "\n".join(rows)


def format_cell(column: str, value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if "win_rate" in column or column == "quantile":
            return f"{value:.1%}"
        return f"{value:,.2f}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
