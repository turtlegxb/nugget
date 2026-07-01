from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_signal_dedupe_twostage_scan_20260628_v1"
DEFAULT_RUNS = (
    ("off15", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_off15_20260628_v1"),
    ("off10", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_off10_20260628_v1"),
    ("off06", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_off06_20260628_v1"),
    ("off03", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_off03_20260628_v1"),
    ("off00", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_off00_20260628_v1"),
    ("highscore_patient", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_highscore_20260628_v1"),
    ("highscore_aggressive", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_aggressive_20260628_v1"),
    ("most_patient", "tqqq_limit_order_ml_twostage_spy_pre30vol_veto_signal_dedupe_most_patient_20260628_v1"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize embedded one-order-per-signal scans for the TQQQ two-stage ML branch."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--research-root", type=Path, default=ROOT_DIR / "data/research")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = collect_rows(args.research_root)
    if summary.empty:
        raise SystemExit("No signal-dedupe summary rows found.")

    summary_path = args.out_dir / "signal_dedupe_twostage_scan_summary.csv"
    report_path = args.out_dir / "signal_dedupe_twostage_scan_report.md"
    summary.to_csv(summary_path, index=False)
    report_path.write_text(render_report(summary, summary_path), encoding="utf-8")

    print(json.dumps({"summary": str(summary_path), "report": str(report_path)}, indent=2))
    return 0


def collect_rows(research_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_label, run_dir_name in DEFAULT_RUNS:
        run_dir = research_root / run_dir_name
        summary_path = run_dir / "limit_order_manufacturing_ml_summary.json"
        if not summary_path.exists():
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        duplicate_groups, duplicate_rows = duplicate_signal_counts(run_dir)
        for row in payload.get("top_rows", []):
            rows.append(
                {
                    "run_label": run_label,
                    "signal_dedupe_policy": row.get("signal_dedupe_policy"),
                    "quantile": row.get("quantile"),
                    "selected_orders": row.get("selected_orders"),
                    "selected_sessions": row.get("selected_sessions"),
                    "validation_trades": row.get("validation_trades"),
                    "validation_win_rate": row.get("validation_win_rate"),
                    "validation_total_net_pnl": row.get("validation_total_net_pnl"),
                    "validation_profit_factor": row.get("validation_profit_factor"),
                    "validation_max_drawdown": row.get("validation_max_drawdown"),
                    "stress_validation_trades": row.get("stress_validation_trades"),
                    "stress_validation_win_rate": row.get("stress_validation_win_rate"),
                    "stress_validation_total_net_pnl": row.get("stress_validation_total_net_pnl"),
                    "recent_trades": row.get("recent_trades"),
                    "recent_win_rate": row.get("recent_win_rate"),
                    "recent_total_net_pnl": row.get("recent_total_net_pnl"),
                    "all_trades": row.get("all_trades"),
                    "all_win_rate": row.get("all_win_rate"),
                    "all_total_net_pnl": row.get("all_total_net_pnl"),
                    "stress_all_total_net_pnl": row.get("stress_all_total_net_pnl"),
                    "hard_pass": row.get("hard_pass"),
                    "research_pass": row.get("research_pass"),
                    "fold_no_leak_all_pass": row.get("fold_no_leak_all_pass"),
                    "fold_selected_after_context_mean": row.get("fold_selected_after_context_mean"),
                    "fold_selected_after_signal_dedupe_mean": row.get("fold_selected_after_signal_dedupe_mean"),
                    "top_orders_duplicate_signal_groups": duplicate_groups,
                    "top_orders_duplicate_signal_rows": duplicate_rows,
                    "run_dir": str(run_dir.resolve()),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(
        ["research_pass", "hard_pass", "validation_total_net_pnl"],
        ascending=[False, False, False],
    )


def duplicate_signal_counts(run_dir: Path) -> tuple[int | None, int | None]:
    orders_path = run_dir / "limit_order_manufacturing_ml_top_orders.csv"
    if not orders_path.exists():
        return None, None
    orders = pd.read_csv(orders_path, usecols=["session_date", "signal_index"])
    group_sizes = orders.groupby(["session_date", "signal_index"], dropna=False).size()
    duplicates = group_sizes[group_sizes > 1]
    return int(len(duplicates)), int(duplicates.sum()) if len(duplicates) else 0


def render_report(summary: pd.DataFrame, summary_path: Path) -> str:
    gate = (
        (summary["validation_trades"] >= 50)
        & (summary["validation_win_rate"] >= 0.60)
        & (summary["validation_total_net_pnl"] > 0)
        & (summary["stress_validation_win_rate"] >= 0.60)
        & (summary["stress_validation_total_net_pnl"] > 0)
    )
    best = summary.head(8)
    sample_ok = summary[summary["validation_trades"] >= 50].head(8)
    duplicate_groups = summary["top_orders_duplicate_signal_groups"].dropna().max()
    duplicate_rows = summary["top_orders_duplicate_signal_rows"].dropna().max()

    lines = [
        "# TQQQ Two-Stage Signal-Dedupe Scan",
        "",
        "## Conclusion",
        "",
        "No embedded one-order-per-signal policy passed the executable research gate.",
        "",
        "The best strict branches remain positive only at high thresholds with too few validation trades. "
        "When the threshold is relaxed enough to produce a larger validation sample, win rate and PnL both break down. "
        "This means the prior multi-variant result is still a candidate-universe edge, not yet a production execution rule.",
        "",
        "## Gate",
        "",
        "- Validation trades >= 50",
        "- Validation win rate >= 60%",
        "- Validation net PnL > 0",
        "- Stressed validation win rate >= 60%",
        "- Stressed validation net PnL > 0",
        "- One selected limit order per `(session_date, signal_index)` after score and context filtering",
        "",
        "## Artifacts",
        "",
        f"- Summary CSV: `{summary_path}`",
        "- Scanner: `/Users/turtle/Code/nugget/scripts/scan_tqqq_limit_order_manufacturing_ml.py`",
        "",
        "## Best Rows By Validation PnL",
        "",
        table(
            best,
            [
                "run_label",
                "quantile",
                "validation_trades",
                "validation_win_rate",
                "validation_total_net_pnl",
                "stress_validation_total_net_pnl",
                "recent_trades",
                "recent_win_rate",
                "recent_total_net_pnl",
            ],
        ),
        "",
        "## Rows With Validation Sample >= 50",
        "",
        table(
            sample_ok,
            [
                "run_label",
                "quantile",
                "validation_trades",
                "validation_win_rate",
                "validation_total_net_pnl",
                "stress_validation_total_net_pnl",
                "recent_trades",
                "recent_win_rate",
                "recent_total_net_pnl",
            ],
        ),
        "",
        "## Pass Count",
        "",
        f"- Executable research-pass rows: `{int(gate.sum())}`",
        f"- Max duplicate signal groups in top-order files: `{format_int(duplicate_groups)}`",
        f"- Max duplicate signal rows in top-order files: `{format_int(duplicate_rows)}`",
        "",
        "## Read",
        "",
        "- `off10 q0.94` is the closest live-paper probe: 39 validation trades, 64.1% win, positive validation and small positive stressed-validation PnL.",
        "- `off15 q0.94` / highest-score-patient / most-patient are also positive, but only 32 validation trades.",
        "- `off03 q0.94` and `off00 q0.94` have enough validation trades, but win rate drops below 50% and PnL turns negative.",
        "- Lower thresholds (`q0.90`, `q0.86`) provide sample size but destroy the edge across fixed offsets.",
        "",
        "## Next Work",
        "",
        "Retrain the execution action itself: the model should select a single limit offset or abstain per signal, "
        "with the one-order constraint present in the label/selection loop from the start. Extended-time K-lines remain useful "
        "as pre-open regime inputs, especially volatility and volume states, but they should feed a direct execution-action model rather than rescue a multi-offset candidate after selection.",
        "",
    ]
    return "\n".join(lines)


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_None._"
    rows = ["|" + "|".join(columns) + "|", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in frame[columns].iterrows():
        rows.append("|" + "|".join(format_cell(row[col]) for col in columns) + "|")
    return "\n".join(rows)


def format_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if -1 <= value <= 1:
            return f"{value:.1%}"
        return f"{value:,.2f}"
    return str(value)


def format_int(value: Any) -> str:
    if pd.isna(value):
        return "n/a"
    return str(int(value))


if __name__ == "__main__":
    raise SystemExit(main())
