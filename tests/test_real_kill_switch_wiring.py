from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
REAL_LAUNCHER = ROOT / "scripts/run_tqqq_daily_futu_real_trade.sh"
LAUNCHD_TICK = ROOT / "scripts/run_tqqq_real_launchd_tick.sh"


def test_real_daily_launcher_checks_kill_switch_before_real_gates() -> None:
    text = REAL_LAUNCHER.read_text(encoding="utf-8")

    kill_pos = text.index("check_tqqq_real_kill_switch.py")
    gate_pos = text.index('if [[ "${NUGGET_TQQQ_REAL_DAILY_ENABLED:-}" != "1" ]]')

    assert kill_pos < gate_pos
    assert "Refusing REAL daily run: global REAL kill switch is active." in text
    assert "NUGGET_TQQQ_REAL_KILL_SWITCH_PATH" in text


def test_launchd_tick_checks_kill_switch_after_env_enabled_before_market_calendar() -> None:
    text = LAUNCHD_TICK.read_text(encoding="utf-8")

    disabled_pos = text.index('if [[ "${NUGGET_TQQQ_REAL_LAUNCHD_DISABLED:-1}" == "1" ]]')
    gate_pos = text.index("FAILED_REAL_GATES=()")
    kill_pos = text.index("check_tqqq_real_kill_switch.py")
    calendar_args_pos = text.index("MARKET_SESSION_ARGS=(")
    calendar_pos = text.index("check_tqqq_us_market_session.py")

    assert disabled_pos < gate_pos < kill_pos < calendar_args_pos < calendar_pos
    assert 'record_tick_event "real_gate_failed" "REFUSE"' in text
    assert "BROKER_MAX_SUBMIT_ORDERS" in text
    assert "skip: global REAL kill switch is active" in text
    assert "NUGGET_TQQQ_REAL_KILL_SWITCH_PATH" in text
    assert "NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE" in text
    assert '--override-file "$NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE"' in text
    assert 'LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-${NUGGET_TQQQ_LAUNCHD_OUT_ROOT:-data/live/tqqq_launchd}}"' in text
    assert 'LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-${NUGGET_TQQQ_LAUNCHD_OUT_ROOT:-$LAUNCHD_OUT_ROOT}}"' in text


def test_launchd_tick_records_skip_refuse_and_launch_events() -> None:
    text = LAUNCHD_TICK.read_text(encoding="utf-8")

    assert "record_tqqq_real_launchd_tick_event.py" in text
    for event in [
        "missing_env_file",
        "launchd_disabled",
        "real_gate_failed",
        "kill_switch_active",
        "market_closed",
        "market_calendar_error",
        "invalid_launch_window",
        "outside_launch_window",
        "pretrade_checklist_failed",
        "pretrade_checklist_ready",
        "launching_real_daily",
        "real_daily_runner_finished",
    ]:
        assert event in text
    assert "record_tick_event_required \"launching_real_daily\"" in text
    assert "record_tick_event \"real_daily_runner_finished\" \"COMPLETE\"" in text
    assert "record_tick_event \"real_daily_runner_finished\" \"EXIT_NONZERO\"" in text


def test_launchd_tick_runs_pretrade_checklist_before_real_runner_launch() -> None:
    text = LAUNCHD_TICK.read_text(encoding="utf-8")

    window_pos = text.index("outside New York launch window")
    pretrade_pos = text.index("running TQQQ REAL read-only pretrade checklist")
    failed_pos = text.index('record_tick_event "pretrade_checklist_failed" "REFUSE"')
    ready_pos = text.index('record_tick_event "pretrade_checklist_ready" "PASS"')
    launch_pos = text.index("launching TQQQ REAL daily runner")

    assert window_pos < pretrade_pos < failed_pos < ready_pos < launch_pos
    assert ".venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py" in text
    assert '--out-root "$PRETRADE_ROOT"' in text
    assert '--readiness-root "$READINESS_ROOT"' in text
    assert '--launch-preview-root "$LAUNCH_PREVIEW_ROOT"' in text
    assert '--production-root "$PRODUCTION_ROOT"' in text
    assert '--status-root "$STATUS_ROOT"' in text
    assert '--evidence-root "$EVIDENCE_ROOT"' in text
    assert 'LAUNCHD_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR:-${HOME}/Library/LaunchAgents}"' in text
    assert '--launchd-agent-dir "$LAUNCHD_AGENT_DIR"' in text
    assert '--launchd-env-file "$ENV_FILE"' in text
    assert 'bash scripts/run_tqqq_daily_futu_real_trade.sh "$NY_DATE"' in text[launch_pos:]


def test_launchd_tick_disabled_event_records_configured_launch_window(tmp_path: Path) -> None:
    session_date = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    out_root = tmp_path / "launchd_events"
    env_file = tmp_path / "tqqq_real_launchd.env"
    env_file.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1",
                f"export NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT={out_root}",
                "export NUGGET_TQQQ_REAL_LAUNCH_NY_START_HM=0915",
                "export NUGGET_TQQQ_REAL_LAUNCH_NY_END_HM=0930",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.chmod(env_file, 0o600)
    env = os.environ.copy()
    env["NUGGET_TQQQ_REAL_ENV_FILE"] = str(env_file)

    proc = subprocess.run(
        ["bash", str(LAUNCHD_TICK)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "skip: NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1" in proc.stdout
    latest = json.loads((out_root / f"real_launchd_tick_latest_{session_date}.json").read_text(encoding="utf-8"))
    assert latest["event"] == "launchd_disabled"
    assert latest["decision"] == "SKIP"
    assert latest["launch_window"] == "0915-0930"


def test_launchd_tick_honors_market_calendar_override_without_launching_real_runner(tmp_path: Path) -> None:
    session_date = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    out_root = tmp_path / "launchd_events"
    override = tmp_path / "calendar_overrides.json"
    override.write_text(json.dumps({"closed": {session_date: "unit_test_closed_override"}}) + "\n", encoding="utf-8")
    env_file = tmp_path / "tqqq_real_launchd.env"
    env_file.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0",
                "export NUGGET_TQQQ_REAL_DAILY_ENABLED=1",
                "export NUGGET_ALLOW_REAL_TRADING=1",
                "export NUGGET_REAL_TRADING_CONFIRMATION=I_ACCEPT_REAL_TQQQ_TRADING",
                "export FUTU_ACC_ID=12345",
                f"export NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT={out_root}",
                f"export NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE={override}",
                "export NUGGET_TQQQ_REAL_LAUNCH_NY_START_HM=0000",
                "export NUGGET_TQQQ_REAL_LAUNCH_NY_END_HM=2359",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.chmod(env_file, 0o600)
    env = os.environ.copy()
    env["NUGGET_TQQQ_REAL_ENV_FILE"] = str(env_file)

    proc = subprocess.run(
        ["bash", str(LAUNCHD_TICK)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "unit_test_closed_override" in proc.stdout
    assert "skip: US market closed" in proc.stdout
    assert "launching TQQQ REAL daily runner" not in proc.stdout
    latest = json.loads((out_root / f"real_launchd_tick_latest_{session_date}.json").read_text(encoding="utf-8"))
    assert latest["event"] == "market_closed"
    assert latest["decision"] == "SKIP"
    assert latest["env_file"] == str(env_file)


def test_launchd_tick_refuses_before_runner_when_enabled_env_lacks_real_gates(tmp_path: Path) -> None:
    session_date = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    out_root = tmp_path / "launchd_events"
    override = tmp_path / "calendar_overrides.json"
    override.write_text(json.dumps({"open": {session_date: "unit_test_open_override"}}) + "\n", encoding="utf-8")
    env_file = tmp_path / "tqqq_real_launchd.env"
    env_file.write_text(
        "\n".join(
            [
                "export NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=0",
                f"export NUGGET_TQQQ_LAUNCHD_OUT_ROOT={out_root}",
                f"export NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE={override}",
                "export NUGGET_TQQQ_REAL_LAUNCH_NY_START_HM=0000",
                "export NUGGET_TQQQ_REAL_LAUNCH_NY_END_HM=2359",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    os.chmod(env_file, 0o600)
    env = os.environ.copy()
    env["NUGGET_TQQQ_REAL_ENV_FILE"] = str(env_file)

    proc = subprocess.run(
        ["bash", str(LAUNCHD_TICK)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "launching TQQQ REAL daily runner" not in proc.stdout
    assert "refuse: launchd REAL gates are not ready" in proc.stderr
    assert "running REAL read-only preflight" not in proc.stdout + proc.stderr
    rows = [
        json.loads(line)
        for line in (out_root / f"real_launchd_tick_events_{session_date}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["event"] for row in rows] == ["real_gate_failed"]
    assert rows[-1]["decision"] == "REFUSE"
    assert rows[-1]["exit_status"] == 2
    assert "NUGGET_TQQQ_REAL_DAILY_ENABLED" in rows[-1]["detail"]
