from __future__ import annotations

import argparse
import json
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

from audit_tqqq_open_path_gate_stability import (  # noqa: E402
    aggregate,
    build_joined,
    load_gate_orders,
    load_trades,
    records_for_json,
    top_positive_share,
)
from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_yfinance_gap_patch_20260626_v1"
    / "tqqq_1m_polygon_yfinance_patch.csv"
)
DEFAULT_GATE_SCAN_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "extended_open_path_sizing_gate_summary.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_open_path_gate_stability_rank_patched_20260626_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank open-path sizing gates by trade-level stability.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--gate-scan-summary", type=Path, default=DEFAULT_GATE_SCAN_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recent-days", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=int(args.recent_days))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scan = json.loads(args.gate_scan_summary.read_text(encoding="utf-8"))
    trade_files = scan["trade_files"]
    order_files = scan["order_files"]
    baseline_name = "baseline_low02_no_extra_gate"
    baseline = load_trades(Path(trade_files[baseline_name]), "baseline")

    rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for gate_name, trade_path in trade_files.items():
        if gate_name == baseline_name:
            continue
        if gate_name not in order_files:
            continue
        gate = load_trades(Path(trade_path), "gate")
        orders = load_gate_orders(Path(order_files[gate_name]))
        joined = build_joined(baseline, gate, orders, split_date, recent_start)
        monthly = aggregate(joined, ["month"])
        folds = aggregate(joined, ["wf_fold"])
        total_delta = float(joined["net_delta"].sum())
        validation_delta = float(joined.loc[joined["scope"] == "validation", "net_delta"].sum())
        recent_delta = float(joined.loc[joined["is_recent"], "net_delta"].sum())
        positive_months = int((monthly["net_delta"] > 0).sum())
        negative_months = int((monthly["net_delta"] < 0).sum())
        positive_folds = int((folds["net_delta"] > 0).sum())
        negative_folds = int((folds["net_delta"] < 0).sum())
        top3_share = top_positive_share(joined, total_delta)
        max_negative = float(joined["net_delta"].min()) if len(joined) else 0.0
        max_positive = float(joined["net_delta"].max()) if len(joined) else 0.0
        stable_score = stability_score(
            validation_delta=validation_delta,
            recent_delta=recent_delta,
            positive_months=positive_months,
            negative_months=negative_months,
            top3_share=top3_share,
            max_negative=max_negative,
        )
        gate_row = {
            "gate_name": gate_name,
            "matched_trades": int(len(joined)),
            "downscaled_matched_trades": int(joined["gate_downscaled"].sum()),
            "total_delta": round(total_delta, 4),
            "validation_delta": round(validation_delta, 4),
            "recent_delta": round(recent_delta, 4),
            "positive_months": positive_months,
            "negative_months": negative_months,
            "positive_folds": positive_folds,
            "negative_folds": negative_folds,
            "positive_delta_trades": int((joined["net_delta"] > 0).sum()),
            "negative_delta_trades": int((joined["net_delta"] < 0).sum()),
            "largest_positive_delta": round(max_positive, 4),
            "largest_negative_delta": round(max_negative, 4),
            "top3_positive_share_of_total_delta": top3_share,
            "stable_score": round(stable_score, 4),
            "trade_file": trade_path,
            "order_file": order_files[gate_name],
        }
        rows.append(gate_row)
        for record in records_for_json(monthly):
            detail_rows.append({"gate_name": gate_name, "bucket": "month", **record})
        for record in records_for_json(folds):
            detail_rows.append({"gate_name": gate_name, "bucket": "fold", **record})

    rows.sort(key=lambda row: row["stable_score"], reverse=True)
    summary_csv = args.out_dir / "open_path_gate_stability_rank_summary.csv"
    detail_csv = args.out_dir / "open_path_gate_stability_rank_detail.csv"
    report_path = args.out_dir / "open_path_gate_stability_rank_report.md"
    summary_json = args.out_dir / "open_path_gate_stability_rank_summary.json"
    write_rows(summary_csv, rows)
    write_rows(detail_csv, detail_rows)
    summary = {
        "data": str(args.data),
        "gate_scan_summary": str(args.gate_scan_summary),
        "baseline_gate": baseline_name,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "gates_ranked": len(rows),
        "audit": {
            "uses_existing_gate_scan_trade_files": True,
            "compares_each_gate_to_same_low02_baseline": True,
            "no_refit_or_retraining": True,
            "no_future_function_added": True,
        },
        "top_rows": rows[:20],
        "outputs": {
            "summary_csv": str(summary_csv),
            "detail_csv": str(detail_csv),
            "report": str(report_path),
            "summary_json": str(summary_json),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def stability_score(
    *,
    validation_delta: float,
    recent_delta: float,
    positive_months: int,
    negative_months: int,
    top3_share: float,
    max_negative: float,
) -> float:
    concentration_penalty = max(0.0, top3_share - 1.0) * 120.0
    negative_month_penalty = max(0, negative_months - 1) * 80.0
    max_loss_penalty = abs(min(0.0, max_negative)) * 0.35
    breadth_bonus = positive_months * 25.0
    return validation_delta + 0.5 * recent_delta + breadth_bonus - concentration_penalty - negative_month_penalty - max_loss_penalty


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Open-Path Gate Stability Rank",
        "",
        "## Conclusion",
        "",
        "- This ranks saved open-path sizing gates against the same low=0.02 baseline.",
        "- The score rewards validation/recent delta and positive-month breadth, while penalizing concentrated top-trade dependence and large negative deltas.",
        "",
        "## Ranked Gates",
        "",
        "| rank | gate | validation delta | recent delta | pos/neg months | pos/neg folds | top3 share | largest neg | score |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(summary["top_rows"], start=1):
        lines.append(
            f"| {index} | `{row['gate_name']}` | ${float(row['validation_delta']):,.2f} | "
            f"${float(row['recent_delta']):,.2f} | {int(row['positive_months'])}/{int(row['negative_months'])} | "
            f"{int(row['positive_folds'])}/{int(row['negative_folds'])} | "
            f"{float(row['top3_positive_share_of_total_delta']):.1%} | "
            f"${float(row['largest_negative_delta']):,.2f} | {float(row['stable_score']):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- no refit/retraining: `{summary['audit']['no_refit_or_retraining']}`",
            f"- compares to same baseline: `{summary['audit']['compares_each_gate_to_same_low02_baseline']}`",
            f"- no future function added: `{summary['audit']['no_future_function_added']}`",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['outputs']['summary_csv']}`",
            f"- detail CSV: `{summary['outputs']['detail_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
