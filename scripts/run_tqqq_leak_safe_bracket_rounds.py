from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_leak_safe_v3_bracket_rounds"
DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_QQQ = ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv"
DEFAULT_SPY = ROOT_DIR / "data/training/spy_1m_730d_polygon.csv"
DEFAULT_UVXY = ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv"


@dataclass(frozen=True)
class Bracket:
    target: float
    stop: float
    hold: int

    @property
    def slug(self) -> str:
        return f"t{self.target:.2f}_s{self.stop:.2f}_h{self.hold}".replace(".", "p")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run leak-safe TQQQ bracket build/train rounds with audit gates."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--qqq", type=Path, default=DEFAULT_QQQ)
    parser.add_argument("--spy", type=Path, default=DEFAULT_SPY)
    parser.add_argument("--uvxy", type=Path, default=DEFAULT_UVXY)
    parser.add_argument(
        "--brackets",
        default="0.15:0.20:15,0.20:0.25:20,0.20:0.30:20,0.25:0.35:30,0.30:0.45:35,0.40:0.60:45",
    )
    parser.add_argument("--label-col", default="label_win")
    parser.add_argument(
        "--modes",
        default=(
            "first_above_threshold,noquota_flat,"
            "auction_1030_decide_then_execute,auction_1130_decide_then_execute,auction_1330_decide_then_execute"
        ),
    )
    parser.add_argument("--quantiles", default="0.80,0.85,0.90,0.93,0.95,0.97,0.99")
    parser.add_argument("--entry-start-minute", type=int, default=605)
    parser.add_argument("--entry-cutoff-minute", type=int, default=915)
    parser.add_argument("--ttl-bars", type=int, default=3)
    parser.add_argument("--limit-anchor", default="close")
    parser.add_argument("--fill-mode", default="touch")
    parser.add_argument("--keep-scored", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for bracket in parse_brackets(args.brackets):
        rows.append(run_one(args, bracket))

    rows.sort(key=summary_sort_key, reverse=True)
    write_csv(args.out_dir / "bracket_rounds_summary.csv", rows)
    (args.out_dir / "bracket_rounds_summary.json").write_text(
        json.dumps(to_native({"rounds": rows}), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "bracket_rounds_report.md", rows)
    print(json.dumps(to_native({"rounds": rows[:20]}), indent=2, sort_keys=True))
    return 0


def run_one(args: argparse.Namespace, bracket: Bracket) -> dict[str, Any]:
    dataset_dir = args.out_dir / f"dataset_{bracket.slug}"
    train_dir = args.out_dir / f"train_{bracket.slug}_{args.label_col}"
    build_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/build_tqqq_leak_safe_dataset_v2.py"),
        "--data",
        str(args.data),
        "--qqq",
        str(args.qqq),
        "--spy",
        str(args.spy),
        "--uvxy",
        str(args.uvxy),
        "--out-dir",
        str(dataset_dir),
        "--target",
        f"{bracket.target:.4f}",
        "--stop",
        f"{bracket.stop:.4f}",
        "--max-hold",
        str(bracket.hold),
        "--ttl-bars",
        str(args.ttl_bars),
        "--limit-anchor",
        args.limit_anchor,
        "--fill-mode",
        args.fill_mode,
        "--entry-start-minute",
        str(args.entry_start_minute),
        "--entry-cutoff-minute",
        str(args.entry_cutoff_minute),
    ]
    run_checked(build_cmd)
    audit_path = dataset_dir / "leak_audit_v2.json"
    dataset_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    dataset_pass = bool(dataset_audit.get("no_leak_checks", {}).get("overall_pass", False))
    if not dataset_pass:
        raise RuntimeError(f"Dataset no-leak audit failed for {bracket.slug}: {audit_path}")

    train_cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts/train_tqqq_leak_safe_v2.py"),
        "--dataset",
        str(dataset_dir / "tqqq_leak_safe_dataset_v2.csv"),
        "--manifest",
        str(dataset_dir / "feature_manifest_v2.csv"),
        "--dataset-audit",
        str(audit_path),
        "--out-dir",
        str(train_dir),
        "--label-col",
        args.label_col,
        "--modes",
        args.modes,
        "--quantiles",
        args.quantiles,
    ]
    if not args.keep_scored:
        train_cmd.append("--no-write-scored")
    run_checked(train_cmd)

    train_summary_path = train_dir / "leak_safe_v2_round1_summary.json"
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
    selection_audit = pd.read_csv(train_dir / "selection_execution_audit.csv")
    selection_pass = bool(selection_audit["selection_no_leak_pass"].astype(bool).all()) if len(selection_audit) else False
    top = train_summary.get("top_rows", [{}])[0]
    return {
        "bracket": bracket.slug,
        "target": bracket.target,
        "stop": bracket.stop,
        "hold": bracket.hold,
        "label_col": args.label_col,
        "data": str(args.data),
        "limit_anchor": args.limit_anchor,
        "fill_mode": args.fill_mode,
        "ttl_bars": int(args.ttl_bars),
        "dataset_dir": str(dataset_dir),
        "train_dir": str(train_dir),
        "dataset_no_leak_pass": dataset_pass,
        "fold_no_leak_all_pass": bool(train_summary.get("fold_no_leak_all_pass", False)),
        "selection_no_leak_all_pass": selection_pass,
        "rows": int(dataset_audit.get("rows", 0)),
        "dataset_win_rate_all_orders": float(dataset_audit.get("label_distribution", {}).get("win_rate_all_orders", 0.0)),
        "dataset_target_hit_rate_all_orders": float(
            dataset_audit.get("label_distribution", {}).get("target_hit_rate_all_orders", 0.0)
        ),
        "top_mode": top.get("mode", ""),
        "top_quantile": float(top.get("quantile", 0.0) or 0.0),
        "all_trades": int(top.get("all_trades", 0) or 0),
        "all_win_rate": float(top.get("all_win_rate", 0.0) or 0.0),
        "all_total_net_pnl": float(top.get("all_total_net_pnl", 0.0) or 0.0),
        "validation_trades": int(top.get("validation_trades", 0) or 0),
        "validation_win_rate": float(top.get("validation_win_rate", 0.0) or 0.0),
        "validation_total_net_pnl": float(top.get("validation_total_net_pnl", 0.0) or 0.0),
        "recent_trades": int(top.get("recent_trades", 0) or 0),
        "recent_win_rate": float(top.get("recent_win_rate", 0.0) or 0.0),
        "recent_total_net_pnl": float(top.get("recent_total_net_pnl", 0.0) or 0.0),
        "hard_pass": bool(top.get("hard_pass", False)),
        "research_pass": bool(top.get("research_pass", False)),
        "summary_csv": str(train_dir / "leak_safe_v2_round1_summary.csv"),
        "fold_audit_csv": str(train_dir / "fold_no_leak_audit.csv"),
        "selection_audit_csv": str(train_dir / "selection_execution_audit.csv"),
    }


def run_checked(cmd: list[str]) -> None:
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def parse_brackets(raw: str) -> list[Bracket]:
    rows = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        target, stop, hold = item.split(":")
        rows.append(Bracket(target=float(target), stop=float(stop), hold=int(hold)))
    return rows


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        float(row["validation_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["all_total_net_pnl"]),
        int(row["validation_trades"]),
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# TQQQ Leak-Safe V3 Bracket Rounds",
        "",
        "## Conclusion",
        "",
        f"- rounds: {len(rows)}",
        f"- all dataset audits pass: `{all(bool(row['dataset_no_leak_pass']) for row in rows)}`",
        f"- all fold audits pass: `{all(bool(row['fold_no_leak_all_pass']) for row in rows)}`",
        f"- all selection audits pass: `{all(bool(row['selection_no_leak_all_pass']) for row in rows)}`",
        f"- limit anchor: `{rows[0]['limit_anchor'] if rows else ''}`",
        f"- fill mode: `{rows[0]['fill_mode'] if rows else ''}`",
        f"- ttl bars: `{rows[0]['ttl_bars'] if rows else ''}`",
        "",
        "## Top Brackets",
        "",
        "| bracket | anchor | fill | label | base win | mode | q | valid trades | valid win | valid net | all win | all net | recent win | recent net | hard | research |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows[:20]:
        lines.append(
            "| "
            f"{row['bracket']} | {row['limit_anchor']} | {row['fill_mode']} | {row['label_col']} | "
            f"{float(row['dataset_win_rate_all_orders']):.1%} | "
            f"{row['top_mode']} | {float(row['top_quantile']):.3f} | "
            f"{int(row['validation_trades'])} | {float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{float(row['all_win_rate']):.1%} | ${float(row['all_total_net_pnl']):,.2f} | "
            f"{float(row['recent_win_rate']):.1%} | ${float(row['recent_total_net_pnl']):,.2f} | "
            f"{row['hard_pass']} | {row['research_pass']} |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Each bracket round rebuilds the dataset, requires the dataset audit to pass before training, then requires fold and selection audits after training.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
