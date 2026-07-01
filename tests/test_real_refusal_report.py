from __future__ import annotations

from pathlib import Path

from scripts.write_tqqq_real_refusal_report import build_report


SESSION = "2026-06-29"


def test_preflight_refusal_report_records_no_broker_call(tmp_path: Path) -> None:
    report = build_report(
        kind="preflight",
        session_date=SESSION,
        out_dir=tmp_path,
        reason_code="missing_futu_acc_id",
        message="Refusing REAL preflight: set FUTU_ACC_ID.",
    )

    assert report["passed"] is False
    assert report["refusal"] == {
        "broker_calls_executed": False,
        "kind": "preflight",
        "message": "Refusing REAL preflight: set FUTU_ACC_ID.",
        "reason_code": "missing_futu_acc_id",
    }
    assert report["checks"]["launcher_refusal"]["pass"] is False


def test_health_refusal_report_keeps_expected_account_and_flat_flag(tmp_path: Path) -> None:
    report = build_report(
        kind="health",
        session_date=SESSION,
        out_dir=tmp_path,
        reason_code="session_date_not_today_et",
        message="not today",
        expected_acc_id=12345,
        require_flat=True,
    )

    assert report["broker_prefix"] == "futu_real"
    assert report["require_flat"] is True
    assert report["expected_acc_id"] == 12345
    assert report["summary"]["account"]["acc_id"] == 12345


def test_daily_launch_refusal_report_records_real_mode(tmp_path: Path) -> None:
    report = build_report(
        kind="daily_launch",
        session_date=SESSION,
        out_dir=tmp_path,
        reason_code="us_market_closed",
        message="market closed",
        expected_acc_id=12345,
    )

    assert report["mode"] == "real"
    assert report["refusal"]["kind"] == "daily_launch"
    assert report["refusal"]["broker_calls_executed"] is False
    assert report["summary"]["refused_before_broker_call"] is True
