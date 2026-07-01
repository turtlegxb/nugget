from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.write_tqqq_daily_manifest import build_manifest, render_markdown


SESSION = "2026-06-29"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def args_for(tmp_path: Path) -> argparse.Namespace:
    artifact = tmp_path / "strategy" / "futu_live_deployment_artifact.json"
    model_bundle = tmp_path / "strategy" / "futu_live_model_bundle.joblib"
    feature_parity = tmp_path / "strategy" / "live_feature_builder_parity.json"
    candidates = tmp_path / "daily" / "empty_candidates.csv"
    run_log = tmp_path / "daily" / "logs" / "real_runner.log"
    write_text(
        artifact,
        json.dumps(
            {
                "strategy_id": "tqqq_smc_pctclip0088_baseline",
                "profile_key": "profile",
                "exit_key": "pctclip",
                "feature_columns": ["a", "b"],
            },
            sort_keys=True,
        )
        + "\n",
    )
    write_text(model_bundle, "not a real joblib bundle\n")
    write_text(feature_parity, '{"status":"PASS"}\n')
    write_text(candidates, "exec_order_key\n")
    write_text(run_log, "started\n")
    return argparse.Namespace(
        mode="real",
        session_date=SESSION,
        out_dir=tmp_path / "daily",
        broker_dir=tmp_path / "daily" / "broker_real",
        run_log=run_log,
        candidate_orders=candidates,
        live_deployment_artifact=artifact,
        live_model_bundle=model_bundle,
        live_feature_parity_report=feature_parity,
        quote_session="ALL",
        bootstrap_bars=240,
        duration_seconds=25200,
        max_orders=0,
        broker_poll_seconds=15.0,
        broker_order_session="RTH",
        broker_max_submit_orders=1,
        broker_order_remark_prefix="nugget_tqqq_pct0088",
        broker_sync_events=tmp_path / "daily" / f"broker_sync_events_{SESSION}.jsonl",
        futu_acc_id_set=True,
        readiness_root=tmp_path / "readiness",
        pretrade_root=tmp_path / "pretrade",
        launch_preview_root=tmp_path / "launch_preview",
        launch_refusal_root=tmp_path / "launch_refusal",
        preflight_root=tmp_path / "preflight",
        health_root=tmp_path / "health",
        ops_audit_root=tmp_path / "ops",
        production_root=tmp_path / "production",
        status_root=tmp_path / "status",
        evidence_root=tmp_path / "evidence",
        rerun_archive_root=tmp_path / "archives",
        launchd_out_root=tmp_path / "launchd_events",
        launchd_rendered_agent_dir=tmp_path / "launchd_rendered",
        launchd_installed_agent_dir=tmp_path / "LaunchAgents",
        launchd_env_file=tmp_path / "config" / "tqqq_real_launchd.env",
        kill_switch_path=tmp_path / "REAL_TRADING_DISABLED.json",
        max_broker_sync_failures=3,
    )


def test_daily_manifest_records_real_runtime_paths_and_broker_sync_fuse(tmp_path: Path) -> None:
    args = args_for(tmp_path)

    manifest = build_manifest(args)

    assert manifest["config"]["broker_order_remark_prefix"] == "nugget_tqqq_pct0088"
    assert manifest["config"]["broker_max_submit_orders"] == 1
    assert manifest["config"]["max_broker_sync_failures"] == 3
    assert manifest["runtime_paths"]["launchd_env_file"] == str(args.launchd_env_file)
    assert manifest["runtime_paths"]["launchd_installed_agent_dir"] == str(args.launchd_installed_agent_dir)
    assert manifest["runtime_paths"]["launchd_rendered_agent_dir"] == str(args.launchd_rendered_agent_dir)
    assert manifest["runtime_paths"]["kill_switch_path"] == str(args.kill_switch_path)
    assert manifest["runtime_paths"]["evidence_root"] == str(args.evidence_root)
    assert manifest["expected_outputs"]["broker_sync_events"] == str(args.broker_sync_events)

    markdown = render_markdown(manifest)
    assert "## Runtime Paths" in markdown
    assert f"- launchd_env_file: `{args.launchd_env_file}`" in markdown
    assert f"- kill_switch_path: `{args.kill_switch_path}`" in markdown
