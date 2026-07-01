from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT_DIR / "data/research/tqqq_snapback_h8_uvxypre60ret_stability_verify_20260629_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize UVXY pre60 return gate stability verifiers.")
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    rows = []
    for summary_path in sorted(args.root.glob("*/tqqq_action_policy_goal_summary.json")):
        rows.append(row_from_summary(summary_path))
    if not rows:
        raise RuntimeError(f"No verifier summaries found under {args.root}")

    csv_path = args.root / "uvxy_pre60ret_stability_summary.csv"
    report_path = args.root / "uvxy_pre60ret_stability_report.md"
    write_csv(csv_path, rows)
    report_path.write_text(render_report(rows, csv_path, report_path), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "csv": str(csv_path), "report": str(report_path)}, indent=2))
    return 0


def row_from_summary(path: Path) -> dict[str, Any]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    name = path.parent.name
    match = re.match(r"ge(?P<context>\d+)_q(?P<score>\d+)_split(?P<split>\d{8})", name)
    context_q = float("nan")
    score_q = float("nan")
    split_label = summary["split_date"]
    if match:
        context_q = int(match.group("context")) / 100.0
        score_q = int(match.group("score")) / 1000.0
        split_label = f"{match.group('split')[:4]}-{match.group('split')[4:6]}-{match.group('split')[6:]}"
    gates = {row["gate"]: bool(row["pass"]) for row in summary.get("gate_rows", [])}
    primary_pass = all(row["pass"] for row in summary.get("gate_rows", []) if row["gate_scope"] == "primary")
    secondary_pass = all(row["pass"] for row in summary.get("gate_rows", []) if row["gate_scope"] == "secondary")
    strict_month_pass = bool(gates.get("each_validation_calendar_month_ge_1pct", False))
    stress08 = summary.get("stress08c", {})
    stress05 = summary.get("stress05c", {})
    validation = summary["validation"]
    pre_validation = summary["pre_validation"]
    recent = summary["recent"]
    all_scope = summary["all"]
    return {
        "variant": name.rsplit("_split", 1)[0],
        "split_date": split_label,
        "context_q": context_q,
        "score_q": score_q,
        "selected_orders": summary["selected_orders"],
        "selected_sessions": summary["selected_sessions"],
        "all_trades": all_scope["trades"],
        "all_win_rate": all_scope["win_rate"],
        "all_net_pnl": all_scope["total_net_pnl"],
        "all_stress8_net_pnl": stress08.get("all", {}).get("total_net_pnl", 0.0),
        "pre_validation_trades": pre_validation["trades"],
        "pre_validation_win_rate": pre_validation["win_rate"],
        "pre_validation_net_pnl": pre_validation["total_net_pnl"],
        "validation_trades": validation["trades"],
        "validation_win_rate": validation["win_rate"],
        "validation_net_pnl": validation["total_net_pnl"],
        "validation_avg_monthly_net_pnl": summary["validation_avg_monthly_net_pnl"],
        "validation_worst_day": summary["validation_worst_day"],
        "validation_max_drawdown": validation["max_drawdown"],
        "validation_stress5_net_pnl": stress05.get("validation", {}).get("total_net_pnl", 0.0),
        "validation_stress8_net_pnl": stress08.get("validation", {}).get("total_net_pnl", 0.0),
        "recent_trades": recent["trades"],
        "recent_win_rate": recent["win_rate"],
        "recent_net_pnl": recent["total_net_pnl"],
        "primary_pass": primary_pass,
        "secondary_pass": secondary_pass,
        "strict_month_pass": strict_month_pass,
        "promotable_pass": primary_pass and secondary_pass,
        "summary_path": str(path),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_report(rows: list[dict[str, Any]], csv_path: Path, report_path: Path) -> str:
    rows = sorted(rows, key=lambda row: (row["variant"], row["split_date"]))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant"]), []).append(row)

    lines = [
        "# UVXY Pre60 Return Gate Stability",
        "",
        "## Variant Robustness",
        "",
        "| variant | splits | promotable splits | min val win | min val net | min val stress8 | all stress8 | min pre-val net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, group in grouped.items():
        lines.append(
            "| "
            f"{variant} | {len(group)} | {sum(bool(row['promotable_pass']) for row in group)} | "
            f"{min(float(row['validation_win_rate']) for row in group):.2%} | "
            f"${min(float(row['validation_net_pnl']) for row in group):,.2f} | "
            f"${min(float(row['validation_stress8_net_pnl']) for row in group):,.2f} | "
            f"${float(group[0]['all_stress8_net_pnl']):,.2f} | "
            f"${min(float(row['pre_validation_net_pnl']) for row in group):,.2f} |"
        )

    lines.extend(
        [
            "",
            "## Split Detail",
            "",
            "| variant | split | val trades | val win | val net | avg monthly | stress8 | recent net | pre-val net | pass | strict |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            f"{row['variant']} | {row['split_date']} | {int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.2%} | ${float(row['validation_net_pnl']):,.2f} | "
            f"${float(row['validation_avg_monthly_net_pnl']):,.2f} | "
            f"${float(row['validation_stress8_net_pnl']):,.2f} | "
            f"${float(row['recent_net_pnl']):,.2f} | "
            f"${float(row['pre_validation_net_pnl']):,.2f} | "
            f"{bool(row['promotable_pass'])} | {bool(row['strict_month_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- csv: `{csv_path}`",
            f"- report: `{report_path}`",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
