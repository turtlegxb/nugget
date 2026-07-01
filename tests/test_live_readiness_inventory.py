from __future__ import annotations

import argparse
from pathlib import Path

from scripts.check_tqqq_live_readiness import DEFAULT_ARTIFACT, DEFAULT_LIVE_BRACKET, DEFAULT_MODEL_BUNDLE
from scripts.check_tqqq_live_readiness import build_report
from scripts.check_tqqq_live_readiness import PYTHON_SCRIPTS


def test_live_readiness_checks_real_rerun_archive_script() -> None:
    assert "scripts/archive_tqqq_real_rerun_outputs.py" in PYTHON_SCRIPTS


def test_live_readiness_checks_real_safety_and_evidence_scripts() -> None:
    expected = {
        "scripts/preview_tqqq_real_daily_launch.py",
        "scripts/check_tqqq_real_completed_run_guard.py",
        "scripts/check_tqqq_real_partial_outputs_guard.py",
        "scripts/audit_tqqq_real_production_readiness.py",
        "scripts/archive_tqqq_real_daily_evidence_bundle.py",
        "scripts/write_tqqq_real_daily_exit_summary.py",
        "scripts/write_tqqq_real_refusal_report.py",
    }

    assert expected.issubset(set(PYTHON_SCRIPTS))


def args_for(tmp_path: Path, *, allow_non_today_readiness: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        session_date="1900-01-01",
        mode="real",
        out_root=tmp_path / "readiness",
        out_dir=tmp_path / "readiness" / "1900-01-01",
        live_deployment_artifact=DEFAULT_ARTIFACT,
        live_model_bundle=DEFAULT_MODEL_BUNDLE,
        live_bracket=DEFAULT_LIVE_BRACKET,
        env_file=None,
        allow_non_today_readiness=allow_non_today_readiness,
        skip_syntax_check=True,
    )


def write_real_env(path: Path, *, broker_max_submit_orders: str = "1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345678",
                f"export BROKER_MAX_SUBMIT_ORDERS={broker_max_submit_orders}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_real_readiness_requires_new_york_today_by_default(tmp_path: Path) -> None:
    report = build_report(args_for(tmp_path))

    assert report["checks"]["session_date_is_today_et"]["pass"] is False
    assert "today_et=" in report["checks"]["session_date_is_today_et"]["detail"]


def test_real_readiness_can_explicitly_allow_non_today_for_troubleshooting(tmp_path: Path) -> None:
    report = build_report(args_for(tmp_path, allow_non_today_readiness=True))

    assert report["checks"]["session_date_is_today_et"]["pass"] is True


def test_real_readiness_reports_failed_gate_names_and_action(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("FUTU_ACC_ID", raising=False)
    monkeypatch.delenv("NUGGET_TQQQ_REAL_DAILY_ENABLED", raising=False)
    monkeypatch.delenv("NUGGET_ALLOW_REAL_TRADING", raising=False)
    monkeypatch.delenv("NUGGET_REAL_TRADING_CONFIRMATION", raising=False)

    report = build_report(args_for(tmp_path, allow_non_today_readiness=True))

    failed_names = {item["name"] for item in report["failed_checks"]}
    assert {
        "real_gate_acc_id",
        "real_gate_allow_trading",
        "real_gate_confirmation",
        "real_gate_daily_enabled",
    }.issubset(failed_names)
    assert report["summary"]["failed_checks"] == len(report["failed_checks"])
    assert any("NUGGET_TQQQ_REAL_DAILY_ENABLED=1" in action for action in report["next_actions"])


def test_real_readiness_can_load_real_gates_from_env_file(tmp_path: Path, monkeypatch) -> None:
    for key in (
        "FUTU_ACC_ID",
        "NUGGET_TQQQ_REAL_DAILY_ENABLED",
        "NUGGET_ALLOW_REAL_TRADING",
        "NUGGET_REAL_TRADING_CONFIRMATION",
    ):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    write_real_env(env_file)
    args = args_for(tmp_path, allow_non_today_readiness=True)
    args.env_file = env_file

    report = build_report(args)

    assert report["real_env_source"]["source"] == "env_file_overlay"
    assert report["checks"]["real_env_file_exists"]["pass"] is True
    assert report["checks"]["real_gate_acc_id"]["pass"] is True
    assert report["checks"]["real_gate_daily_enabled"]["pass"] is True
    assert report["checks"]["real_gate_allow_trading"]["pass"] is True
    assert report["checks"]["real_gate_confirmation"]["pass"] is True


def test_real_readiness_blocks_uncapped_submit_cap_from_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / "config" / "tqqq_real_launchd.env"
    write_real_env(env_file, broker_max_submit_orders="0")
    args = args_for(tmp_path, allow_non_today_readiness=True)
    args.env_file = env_file

    report = build_report(args)

    assert report["checks"]["broker_max_submit_orders_positive"]["pass"] is False
    assert any(item["name"] == "broker_max_submit_orders_positive" for item in report["failed_checks"])
    assert any("BROKER_MAX_SUBMIT_ORDERS" in action for action in report["next_actions"])


def test_real_readiness_reports_non_today_action(tmp_path: Path) -> None:
    report = build_report(args_for(tmp_path))

    assert any(item["name"] == "session_date_is_today_et" for item in report["failed_checks"])
    assert any("--allow-non-today-readiness" in action for action in report["next_actions"])
