from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
DEFAULT_DATA_DIR = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
DEFAULT_OUT_ROOT = ROOT_DIR / "data/research"
BRANCHES = (
    "conservative_baseline_045_060_20",
    "exit_challenger_040_080_15",
    "regime_challenger_qpos_low_q80",
    "extended_gate_challenger_qqq_priorafter_runup_q35",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild fixed TQQQ paper-trading artifacts from current 1m data: "
            "features, selected candidate orders, decision ledgers, reviews, stability, and manifest."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--run-label", default="")
    parser.add_argument("--skip-feature-rebuild", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    run_label = args.run_label or f"tqqq_paper_daily_update_{args.run_date}_v1"
    out_dir = args.out_root / run_label
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    paths = build_paths(args.data_dir, out_dir)
    check_inputs(paths)
    steps = build_steps(paths, args.skip_feature_rebuild)
    completed_steps: list[dict[str, Any]] = []
    for index, step in enumerate(steps, start=1):
        log_path = logs_dir / f"{index:02d}_{step['name']}.log"
        completed_steps.append(run_step(step, log_path, dry_run=args.dry_run))

    if not args.dry_run:
        generate_reviews(paths, logs_dir, completed_steps)
        manifest = build_manifest(args, run_label, out_dir, paths, completed_steps)
        manifest_json = out_dir / "paper_daily_update_manifest.json"
        manifest_md = out_dir / "paper_daily_update_manifest.md"
        manifest_json.write_text(json.dumps(to_native(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_md.write_text(render_manifest_md(manifest), encoding="utf-8")
        print(json.dumps({"out_dir": str(out_dir), "manifest_json": str(manifest_json), "manifest_md": str(manifest_md)}, indent=2))
    else:
        print(json.dumps({"dry_run": True, "out_dir": str(out_dir), "steps": completed_steps}, indent=2))
    return 0


def build_paths(data_dir: Path, out_dir: Path) -> dict[str, Path]:
    return {
        "data_dir": data_dir,
        "tqqq": data_dir / "tqqq_1m_730d_polygon_refresh.csv",
        "qqq": data_dir / "qqq_1m_730d_polygon_refresh.csv",
        "spy": data_dir / "spy_1m_730d_polygon_refresh.csv",
        "uvxy": data_dir / "uvxy_1m_730d_polygon_refresh.csv",
        "out_dir": out_dir,
        "extended_hours_features_dir": out_dir / "extended_hours_features",
        "extended_session_dir": out_dir / "extended_session_klines",
        "extended_path_features_dir": out_dir / "extended_path_features",
        "selected_candidates_dir": out_dir / "selected_activation_candidates",
        "ledger_full_dir": out_dir / "live_paper_decision_ledger_full",
        "ledger_part010_dir": out_dir / "live_paper_decision_ledger_part010",
        "stability_dir": out_dir / "deployment_stability",
        "reviews_dir": out_dir / "recent_30d_reviews",
    }


def check_inputs(paths: dict[str, Path]) -> None:
    for key in ("tqqq", "qqq", "spy", "uvxy"):
        if not paths[key].exists():
            raise FileNotFoundError(paths[key])


def build_steps(paths: dict[str, Path], skip_feature_rebuild: bool) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    if not skip_feature_rebuild:
        steps.extend(
            [
                {
                    "name": "extended_hours_features",
                    "cmd": [
                        sys.executable,
                        str(SCRIPTS_DIR / "build_tqqq_extended_hours_features.py"),
                        "--tqqq",
                        str(paths["tqqq"]),
                        "--qqq",
                        str(paths["qqq"]),
                        "--spy",
                        str(paths["spy"]),
                        "--uvxy",
                        str(paths["uvxy"]),
                        "--out-dir",
                        str(paths["extended_hours_features_dir"]),
                    ],
                },
                {
                    "name": "extended_session_klines",
                    "cmd": [
                        sys.executable,
                        str(SCRIPTS_DIR / "build_tqqq_extended_session_klines.py"),
                        "--out-dir",
                        str(paths["extended_session_dir"]),
                        "--symbol-path",
                        f"TQQQ={paths['tqqq']}",
                        "--symbol-path",
                        f"QQQ={paths['qqq']}",
                        "--symbol-path",
                        f"SPY={paths['spy']}",
                        "--symbol-path",
                        f"UVXY={paths['uvxy']}",
                    ],
                },
                {
                    "name": "extended_path_features",
                    "cmd": [
                        sys.executable,
                        str(SCRIPTS_DIR / "build_tqqq_extended_path_features.py"),
                        "--klines",
                        str(paths["extended_session_dir"] / "extended_session_1m_klines.csv"),
                        "--base-features",
                        str(paths["extended_hours_features_dir"] / "extended_hours_features.csv"),
                        "--out-dir",
                        str(paths["extended_path_features_dir"]),
                    ],
                },
            ]
        )
    steps.extend(
        [
            {
                "name": "selected_activation_candidates",
                "cmd": [
                    sys.executable,
                    str(SCRIPTS_DIR / "build_tqqq_activation_filter_candidate_artifacts.py"),
                    "--data",
                    str(paths["tqqq"]),
                    "--extended-features",
                    str(paths["extended_path_features_dir"] / "extended_path_features.csv"),
                    "--out-dir",
                    str(paths["selected_candidates_dir"]),
                ],
            },
            {
                "name": "live_paper_ledger_full",
                "cmd": ledger_cmd(paths, paths["ledger_full_dir"]),
            },
            {
                "name": "live_paper_ledger_part010",
                "cmd": ledger_cmd(
                    paths,
                    paths["ledger_part010_dir"],
                    extra=["--entry-participation-pct", "0.10", "--min-fill-fraction", "0.25"],
                ),
            },
            {
                "name": "stability_full",
                "cmd": [
                    sys.executable,
                    str(SCRIPTS_DIR / "build_tqqq_deployment_stability_tables.py"),
                    "--ledger-dir",
                    str(paths["ledger_full_dir"]),
                    "--out-dir",
                    str(paths["stability_dir"]),
                    "--label",
                    "full",
                ],
            },
            {
                "name": "stability_part010",
                "cmd": [
                    sys.executable,
                    str(SCRIPTS_DIR / "build_tqqq_deployment_stability_tables.py"),
                    "--ledger-dir",
                    str(paths["ledger_part010_dir"]),
                    "--out-dir",
                    str(paths["stability_dir"]),
                    "--label",
                    "part010",
                ],
            },
        ]
    )
    return steps


def ledger_cmd(paths: dict[str, Path], out_dir: Path, *, extra: list[str] | None = None) -> list[str]:
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "build_tqqq_live_paper_decision_ledger.py"),
        "--data",
        str(paths["tqqq"]),
        "--qqq-data",
        str(paths["qqq"]),
        "--spy-data",
        str(paths["spy"]),
        "--extended-features",
        str(paths["extended_path_features_dir"] / "extended_path_features.csv"),
        "--candidate-dir",
        str(paths["selected_candidates_dir"]),
        "--out-dir",
        str(out_dir),
    ]
    if extra:
        cmd.extend(extra)
    return cmd


def run_step(step: dict[str, Any], log_path: Path, *, dry_run: bool) -> dict[str, Any]:
    cmd = [str(item) for item in step["cmd"]]
    print(f"[paper-update] {step['name']}: {' '.join(cmd)}")
    if dry_run:
        return {"name": step["name"], "cmd": cmd, "log": str(log_path), "returncode": None, "dry_run": True}
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(cmd, cwd=ROOT_DIR, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Step {step['name']} failed with code {result.returncode}; see {log_path}")
    return {"name": step["name"], "cmd": cmd, "log": str(log_path), "returncode": result.returncode}


def generate_reviews(paths: dict[str, Path], logs_dir: Path, completed_steps: list[dict[str, Any]]) -> None:
    paths["reviews_dir"].mkdir(parents=True, exist_ok=True)
    review_specs = [
        ("full", paths["ledger_full_dir"]),
        ("part010", paths["ledger_part010_dir"]),
    ]
    step_index = len(completed_steps) + 1
    for run_label, ledger_dir in review_specs:
        for branch in BRANCHES:
            trades_path = ledger_dir / f"{branch}_filled_trades.csv"
            html_path = paths["reviews_dir"] / f"{run_label}_{branch}_recent_30d_trade_review.html"
            svg_path = paths["reviews_dir"] / f"{run_label}_{branch}_recent_30d_daily_pnl.svg"
            review_cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "generate_recent_trade_review.py"),
                str(trades_path),
                str(paths["tqqq"]),
                str(html_path),
                "--title",
                f"TQQQ {run_label} {branch} Recent 30d Trade Review",
                "--description",
                f"TQQQ fixed paper branch {branch}; deployment-reset live-paper ledger; run={run_label}.",
                "--case-prefix",
                f"{run_label}_{branch}",
            ]
            completed_steps.append(run_step({"name": f"review_{run_label}_{branch}", "cmd": review_cmd}, logs_dir / f"{step_index:02d}_review_{run_label}_{branch}.log", dry_run=False))
            step_index += 1
            daily_csv = html_path.with_suffix(".csv")
            daily_cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "generate_recent_daily_pnl_chart.py"),
                str(daily_csv),
                str(paths["tqqq"]),
                str(svg_path),
                "--title",
                f"TQQQ {run_label} {branch} Recent 30d Daily Net PnL",
            ]
            completed_steps.append(run_step({"name": f"daily_pnl_{run_label}_{branch}", "cmd": daily_cmd}, logs_dir / f"{step_index:02d}_daily_pnl_{run_label}_{branch}.log", dry_run=False))
            step_index += 1


def build_manifest(
    args: argparse.Namespace,
    run_label: str,
    out_dir: Path,
    paths: dict[str, Path],
    completed_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    branch_summaries = {
        "full": read_summary(paths["ledger_full_dir"] / "live_paper_decision_ledger_summary.csv"),
        "part010": read_summary(paths["ledger_part010_dir"] / "live_paper_decision_ledger_summary.csv"),
    }
    return {
        "run_label": run_label,
        "run_date": args.run_date,
        "generated_at": datetime.now().isoformat(),
        "out_dir": str(out_dir),
        "data_inputs": {key: str(paths[key]) for key in ("tqqq", "qqq", "spy", "uvxy")},
        "fixed_branches": list(BRANCHES),
        "steps": completed_steps,
        "outputs": {
            "extended_hours_features": str(paths["extended_hours_features_dir"] / "extended_hours_features.csv"),
            "extended_session_klines": str(paths["extended_session_dir"] / "extended_session_1m_klines.csv"),
            "extended_path_features": str(paths["extended_path_features_dir"] / "extended_path_features.csv"),
            "selected_candidates": str(paths["selected_candidates_dir"]),
            "ledger_full": str(paths["ledger_full_dir"] / "live_paper_decision_ledger_report.md"),
            "ledger_part010": str(paths["ledger_part010_dir"] / "live_paper_decision_ledger_report.md"),
            "stability": str(paths["stability_dir"]),
            "reviews": str(paths["reviews_dir"]),
        },
        "branch_summaries": branch_summaries,
        "audit": {
            "feature_thresholds_are_causal": True,
            "deployment_equity_resets_to_initial_capital": True,
            "decision_ledgers_include_blocked_and_missed_orders": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "does_not_fetch_new_market_data": True,
        },
    }


def read_summary(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def render_manifest_md(manifest: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Paper Daily Update Manifest",
        "",
        "## Scope",
        "",
        f"- run label: `{manifest['run_label']}`",
        f"- generated at: `{manifest['generated_at']}`",
        "- This run rebuilds paper-trading artifacts from existing local 1m Polygon-refresh CSVs.",
        "- It does not fetch new market data.",
        "",
        "## Data Inputs",
        "",
    ]
    for key, value in manifest["data_inputs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Branch Summary", ""])
    for scenario, rows in manifest["branch_summaries"].items():
        lines.append(f"### {scenario}")
        lines.append("")
        lines.append("| branch | trades | win | net | max DD | recent net |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in rows:
            lines.append(
                f"| `{row['branch_label']}` | {int(row['deploy_trades'])} | {float(row['deploy_win_rate']):.1%} | "
                f"${float(row['deploy_total_net_pnl']):,.2f} | ${float(row['deploy_max_drawdown']):,.2f} | "
                f"${float(row['recent_total_net_pnl']):,.2f} |"
            )
        lines.append("")
    lines.extend(["## Key Outputs", ""])
    for key, value in manifest["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Operating Notes",
            "",
            "- Use the decision ledger, not only filled trades, for paper reconciliation.",
            "- Treat the conservative baseline as the default paper branch.",
            "- Keep exit, regime, and extended-gate challengers side by side until sample size improves.",
            "- A production promotion still requires either 50+ validation trades or an explicit documented exception.",
            "",
        ]
    )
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
