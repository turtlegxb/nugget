from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from scripts.check_tqqq_us_market_session import build_report, render_env


def test_us_market_session_open_regular_day() -> None:
    report = build_report(date(2026, 6, 29))

    assert report["is_trading_session"] is True
    assert report["closed_reason"] == ""
    assert report["early_close"] is False
    assert report["recommended_duration_seconds"] == 25200


def test_us_market_session_closed_on_weekend() -> None:
    report = build_report(date(2026, 6, 28))

    assert report["is_trading_session"] is False
    assert report["closed_reason"] == "weekend"


def test_us_market_session_closed_on_observed_independence_day() -> None:
    report = build_report(date(2026, 7, 3))

    assert report["is_trading_session"] is False
    assert report["closed_reason"] == "independence_day"


def test_us_market_session_early_close_after_thanksgiving() -> None:
    report = build_report(date(2026, 11, 27))

    assert report["is_trading_session"] is True
    assert report["early_close"] is True
    assert report["early_close_reason"] == "day_after_thanksgiving"
    assert report["regular_close_hm"] == "1300"
    assert report["recommended_duration_seconds"] == 14400


def test_us_market_session_env_output_is_shell_exportable() -> None:
    report = build_report(date(2026, 12, 24))
    env = render_env(report)

    assert "export NUGGET_US_MARKET_SESSION_DATE=2026-12-24" in env
    assert "export NUGGET_US_MARKET_EARLY_CLOSE=1" in env
    assert "export NUGGET_US_MARKET_RECOMMENDED_DURATION_SECONDS=14400" in env


def test_us_market_session_closed_override(tmp_path: Path) -> None:
    override = tmp_path / "overrides.json"
    override.write_text(json.dumps({"closed": {"2026-06-29": "special_closure"}}), encoding="utf-8")

    report = build_report(date(2026, 6, 29), override_file=override)

    assert report["is_trading_session"] is False
    assert report["closed_reason"] == "special_closure"
    assert report["override_state"] == "ok"
    assert report["override_applied"] == "closed"


def test_us_market_session_open_override_can_force_rule_holiday_open(tmp_path: Path) -> None:
    override = tmp_path / "overrides.json"
    override.write_text(json.dumps({"open": {"2026-07-03": "special_open"}}), encoding="utf-8")

    report = build_report(date(2026, 7, 3), override_file=override)

    assert report["is_trading_session"] is True
    assert report["closed_reason"] == ""
    assert report["override_applied"] == "open"
    assert report["open_override_reason"] == "special_open"


def test_us_market_session_open_plus_early_close_override(tmp_path: Path) -> None:
    override = tmp_path / "overrides.json"
    override.write_text(
        json.dumps(
            {
                "open": {"2026-07-03": "special_open"},
                "early_close": {"2026-07-03": "special_early_close"},
            }
        ),
        encoding="utf-8",
    )

    report = build_report(date(2026, 7, 3), override_file=override)

    assert report["is_trading_session"] is True
    assert report["early_close"] is True
    assert report["early_close_reason"] == "special_early_close"
    assert report["override_applied"] == "open+early_close"
    assert report["recommended_duration_seconds"] == 14400


def test_us_market_session_bad_override_reports_calendar_error(tmp_path: Path) -> None:
    override = tmp_path / "overrides.json"
    override.write_text("{bad json", encoding="utf-8")

    report = build_report(date(2026, 6, 29), override_file=override)

    assert report["calendar_error"].startswith("unreadable_override_file:")
    assert report["override_state"].startswith("unreadable_override_file:")
