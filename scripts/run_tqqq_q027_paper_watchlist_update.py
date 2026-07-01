from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fastres_action_policy_beta_resid_t075_s025_h45_q027_20260629_v1"
    / "limit_action_policy_ml_top_orders.csv"
)
DEFAULT_OUT_ROOT = ROOT_DIR / "data/research"
DEFAULT_POLICY = "q027_beta_resid_t075_s025_h45_as_selected"
DEFAULT_STRATEGY_LABEL = "tqqq_fastres_q027_beta_resid_t075_s025_h45"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh the current q0.27 beta-residual TQQQ paper-watchlist package: "
            "execution worksheet, optional live-fill import, live-fill audit, and manifest."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--run-label", default="")
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--strategy-label", default=DEFAULT_STRATEGY_LABEL)
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--live-import-csv", type=Path, default=None)
    parser.add_argument("--write-import", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    check_inputs(args)
    run_label = args.run_label or f"tqqq_q027_beta_resid_paper_watchlist_update_{args.run_date}_v1"
    out_dir = args.out_root / run_label
    logs_dir = out_dir / "logs"
    worksheet_dir = out_dir / "execution_worksheet"
    import_audit_dir = out_dir / "live_fill_import"
    live_audit_dir = out_dir / "live_fill_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    worksheet_csv = worksheet_dir / "active_execution_worksheet.csv"
    import_template_csv = worksheet_dir / "live_fill_import_template.csv"
    steps = [
        {
            "name": "execution_worksheet",
            "cmd": [
                sys.executable,
                str(SCRIPTS_DIR / "build_tqqq_twostage_ml_execution_worksheet.py"),
                "--orders",
                str(args.orders),
                "--data",
                str(args.data),
                "--out-dir",
                str(worksheet_dir),
                "--policy",
                args.policy,
                "--strategy-label",
                args.strategy_label,
                "--execution-policy",
                "as_selected",
                "--recent-days",
                str(args.recent_days),
                "--initial-capital",
                str(args.initial_capital),
                "--daily-loss-limit",
                str(args.daily_loss_limit),
                "--commission-per-share-side",
                str(args.commission_per_share_side),
            ],
        }
    ]
    if args.live_import_csv is not None:
        import_cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "import_tqqq_live_fills.py"),
            "--probe",
            str(worksheet_csv),
            "--import-csv",
            str(args.live_import_csv),
            "--audit-dir",
            str(import_audit_dir),
        ]
        if args.write_import:
            import_cmd.append("--write")
        if args.allow_overwrite:
            import_cmd.append("--allow-overwrite")
        steps.append({"name": "live_fill_import", "cmd": import_cmd})
    steps.append(
        {
            "name": "live_fill_audit",
            "cmd": [
                sys.executable,
                str(SCRIPTS_DIR / "analyze_tqqq_live_fill_logger.py"),
                "--probe",
                str(worksheet_csv),
                "--out-dir",
                str(live_audit_dir),
                "--primary-policy",
                args.policy,
                "--defense-policy",
                args.policy,
            ],
        }
    )

    completed_steps: list[dict[str, Any]] = []
    for index, step in enumerate(steps, start=1):
        completed_steps.append(
            run_step(
                step,
                logs_dir / f"{index:02d}_{step['name']}.log",
                dry_run=bool(args.dry_run),
            )
        )

    manifest = build_manifest(
        args=args,
        run_label=run_label,
        out_dir=out_dir,
        worksheet_dir=worksheet_dir,
        import_audit_dir=import_audit_dir,
        live_audit_dir=live_audit_dir,
        completed_steps=completed_steps,
        dry_run=bool(args.dry_run),
    )
    manifest_json = out_dir / "q027_paper_watchlist_update_manifest.json"
    manifest_md = out_dir / "q027_paper_watchlist_update_manifest.md"
    if not args.dry_run:
        manifest_json.write_text(json.dumps(to_native(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_md.write_text(render_manifest_md(manifest), encoding="utf-8")
    print(json.dumps(to_native({"manifest_json": str(manifest_json), "manifest_md": str(manifest_md), **manifest}), indent=2, sort_keys=True))
    return 0


def check_inputs(args: argparse.Namespace) -> None:
    for path in (args.data, args.orders):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.live_import_csv is not None and not args.live_import_csv.exists():
        raise FileNotFoundError(args.live_import_csv)
    if args.live_import_csv is not None and args.write_import is False:
        return


def run_step(step: dict[str, Any], log_path: Path, *, dry_run: bool) -> dict[str, Any]:
    cmd = [str(item) for item in step["cmd"]]
    print(f"[q027-update] {step['name']}: {' '.join(cmd)}")
    if dry_run:
        return {"name": step["name"], "cmd": cmd, "log": str(log_path), "returncode": None, "dry_run": True}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run(cmd, cwd=ROOT_DIR, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Step {step['name']} failed with code {result.returncode}; see {log_path}")
    return {"name": step["name"], "cmd": cmd, "log": str(log_path), "returncode": result.returncode}


def build_manifest(
    *,
    args: argparse.Namespace,
    run_label: str,
    out_dir: Path,
    worksheet_dir: Path,
    import_audit_dir: Path,
    live_audit_dir: Path,
    completed_steps: list[dict[str, Any]],
    dry_run: bool,
) -> dict[str, Any]:
    worksheet_summary_path = worksheet_dir / "execution_worksheet_summary.json"
    live_audit_summary_path = live_audit_dir / "live_fill_audit_summary.json"
    import_summary_path = import_audit_dir / "live_fill_import_summary.json"
    worksheet_summary = read_json(worksheet_summary_path)
    live_audit_summary = read_json(live_audit_summary_path)
    import_summary = read_json(import_summary_path)
    outputs = {
        "out_dir": str(out_dir),
        "worksheet_csv": str(worksheet_dir / "active_execution_worksheet.csv"),
        "recent_worksheet_csv": str(worksheet_dir / "recent_execution_worksheet.csv"),
        "live_fill_import_template": str(worksheet_dir / "live_fill_import_template.csv"),
        "worksheet_report": str(worksheet_dir / "execution_worksheet_report.md"),
        "worksheet_summary": str(worksheet_summary_path),
        "live_fill_audit_report": str(live_audit_dir / "live_fill_audit_report.md"),
        "live_fill_audit_summary": str(live_audit_summary_path),
    }
    if args.live_import_csv is not None:
        outputs.update(
            {
                "live_fill_import_report": str(import_audit_dir / "live_fill_import_report.md"),
                "live_fill_import_summary": str(import_summary_path),
            }
        )
    return {
        "run_label": run_label,
        "generated_at": datetime.now().isoformat(),
        "dry_run": dry_run,
        "strategy": {
            "strategy_label": args.strategy_label,
            "paper_policy": args.policy,
            "instrument": "TQQQ",
            "entry": "one buy-limit order per selected signal",
            "context_veto": "x_path_tqqq_pre60_beta_residual_pct keep_above train q0.10",
            "exit": "target $0.75 / stop $0.25 / max hold 45m",
            "initial_capital": float(args.initial_capital),
            "commission_per_share_side": float(args.commission_per_share_side),
        },
        "inputs": {
            "data": str(args.data),
            "orders": str(args.orders),
            "live_import_csv": str(args.live_import_csv) if args.live_import_csv is not None else "",
        },
        "outputs": outputs,
        "steps": completed_steps,
        "worksheet_summary": worksheet_summary,
        "live_fill_import_summary": import_summary,
        "live_fill_audit_summary": live_audit_summary,
        "audit": {
            "current_q027_package_not_legacy_four_branch_update": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
            "execution_worksheet_compatible_with_live_fill_audit": True,
            "does_not_fetch_new_market_data": True,
            "historical_walkforward_orders_only": True,
            "does_not_generate_unseen_next_session_signals": True,
            "live_signal_generator_required_before_automation": True,
        },
    }


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def render_manifest_md(manifest: dict[str, Any]) -> str:
    live_decision = manifest.get("live_fill_audit_summary", {}).get("decision", {})
    worksheet = manifest.get("worksheet_summary", {})
    lines = [
        "# TQQQ q0.27 Paper-Watchlist Update Manifest",
        "",
        "## Scope",
        "",
        f"- run label: `{manifest['run_label']}`",
        f"- generated at: `{manifest['generated_at']}`",
        "- This run refreshes the current q0.27 beta-residual target-0.75 paper-watchlist package.",
        "- It rebuilds historical walk-forward selected-order worksheets for review and live-fill logging.",
        "- It does not fetch new market data.",
        "- It does not generate unseen next-session trading signals.",
        "",
        "## Strategy",
        "",
    ]
    for key, value in manifest["strategy"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Worksheet",
            "",
            f"- rows: `{worksheet.get('rows', '')}`",
            f"- recent rows: `{worksheet.get('recent_rows', '')}`",
            f"- max orders per session: `{worksheet.get('max_orders_per_session_in_worksheet', '')}`",
            f"- historical touch rate: `{worksheet.get('historical_queue_proxy', {}).get('touch_rate', '')}`",
            f"- historical touched-not-1c given touch: `{worksheet.get('historical_queue_proxy', {}).get('queue_ambiguity_given_touch', '')}`",
            "",
            "## Live-Fill Gate",
            "",
            f"- decision: `{live_decision.get('action', '')}`",
            f"- reason: `{live_decision.get('reason', '')}`",
            "",
            "## Outputs",
            "",
        ]
    )
    for key, value in manifest["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Commands",
            "",
            "- Create/update live fills by editing the generated `live_fill_import_template.csv`, then rerun this script with `--live-import-csv <csv> --write-import`.",
            "- The audit reads only `live_*` columns; leave strategy columns unchanged.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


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
