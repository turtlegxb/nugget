#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OVERRIDE_FILE = ROOT_DIR / "config/tqqq_us_market_calendar_overrides.json"
NY_TZ = ZoneInfo("America/New_York")
REGULAR_DURATION_SECONDS = 25_200
EARLY_CLOSE_DURATION_SECONDS = 14_400


def main() -> int:
    args = parse_args()
    report = build_report(
        parse_date(args.session_date),
        override_file=None if args.no_overrides else args.override_file,
    )
    if args.format == "env":
        print(render_env(report))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    if report.get("calendar_error"):
        return 2
    return 1 if args.fail_if_closed and not report["is_trading_session"] else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether a date is a regular US equity market session.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--format", choices=("json", "env"), default="json")
    parser.add_argument("--override-file", type=Path, default=DEFAULT_OVERRIDE_FILE)
    parser.add_argument("--no-overrides", action="store_true")
    parser.add_argument("--fail-if-closed", action="store_true")
    return parser.parse_args()


def parse_date(value: str) -> date:
    return date.fromisoformat(str(value))


def build_report(session_date: date, *, override_file: Path | None = None) -> dict[str, Any]:
    closed_reason = closed_reason_for(session_date)
    is_trading = closed_reason == ""
    early_close_name = early_close_reason_for(session_date) if is_trading else ""
    close_hm = "1300" if early_close_name else "1600"
    report = {
        "session_date": session_date.isoformat(),
        "timezone": "America/New_York",
        "is_trading_session": is_trading,
        "closed_reason": closed_reason,
        "early_close": bool(early_close_name),
        "early_close_reason": early_close_name,
        "regular_open_hm": "0930",
        "regular_close_hm": close_hm,
        "recommended_duration_seconds": EARLY_CLOSE_DURATION_SECONDS if early_close_name else REGULAR_DURATION_SECONDS,
        "calendar_scope": "rule_based_nyse_common_holidays",
        "override_file": str(resolve(override_file)) if override_file else "",
        "override_state": "disabled" if override_file is None else "missing",
        "override_applied": "",
        "calendar_error": "",
    }
    if override_file is not None:
        apply_overrides(report, resolve(override_file))
    return report


def resolve(path: Path | None) -> Path:
    if path is None:
        return DEFAULT_OVERRIDE_FILE
    return path if path.is_absolute() else ROOT_DIR / path


def apply_overrides(report: dict[str, Any], override_file: Path) -> None:
    overrides, state = read_overrides(override_file)
    report["override_state"] = state
    if state != "ok":
        if state not in {"missing"}:
            report["calendar_error"] = state
        return
    session_date = str(report["session_date"])
    closed = overrides.get("closed", {}) if isinstance(overrides.get("closed"), dict) else {}
    open_ = overrides.get("open", {}) if isinstance(overrides.get("open"), dict) else {}
    early_close = overrides.get("early_close", {}) if isinstance(overrides.get("early_close"), dict) else {}
    if session_date in closed:
        reason = str(closed.get(session_date) or "manual_closed_override")
        report.update(
            {
                "is_trading_session": False,
                "closed_reason": reason,
                "early_close": False,
                "early_close_reason": "",
                "regular_close_hm": "1600",
                "recommended_duration_seconds": REGULAR_DURATION_SECONDS,
                "override_applied": "closed",
            }
        )
        return
    if session_date in open_:
        reason = str(open_.get(session_date) or "manual_open_override")
        early_reason = str(early_close.get(session_date) or "")
        report.update(
            {
                "is_trading_session": True,
                "closed_reason": "",
                "early_close": bool(early_reason),
                "early_close_reason": early_reason,
                "regular_close_hm": "1300" if early_reason else "1600",
                "recommended_duration_seconds": EARLY_CLOSE_DURATION_SECONDS if early_reason else REGULAR_DURATION_SECONDS,
                "override_applied": "open+early_close" if early_reason else "open",
                "open_override_reason": reason,
            }
        )
        return
    if session_date in early_close and bool(report.get("is_trading_session")):
        reason = str(early_close.get(session_date) or "manual_early_close_override")
        report.update(
            {
                "early_close": True,
                "early_close_reason": reason,
                "regular_close_hm": "1300",
                "recommended_duration_seconds": EARLY_CLOSE_DURATION_SECONDS,
                "override_applied": "early_close",
            }
        )


def read_overrides(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, "missing"
    if path.stat().st_size == 0:
        return {}, "empty_override_file"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {}, f"unreadable_override_file: {exc}"
    if not isinstance(value, dict):
        return {}, "override_file_not_object"
    for key in ("closed", "open", "early_close"):
        if key in value and not isinstance(value[key], dict):
            return {}, f"override_section_not_object:{key}"
    return value, "ok"


def closed_reason_for(day: date) -> str:
    if day.weekday() >= 5:
        return "weekend"
    holidays = market_holidays(day.year)
    return holidays.get(day, "")


def market_holidays(year: int) -> dict[date, str]:
    holidays: dict[date, str] = {}
    for holiday_year in (year - 1, year, year + 1):
        add_observed_fixed(holidays, date(holiday_year, 1, 1), "new_years_day")
        add_observed_fixed(holidays, date(holiday_year, 6, 19), "juneteenth")
        add_observed_fixed(holidays, date(holiday_year, 7, 4), "independence_day")
        add_observed_fixed(holidays, date(holiday_year, 12, 25), "christmas_day")
        holidays[nth_weekday(holiday_year, 1, 0, 3)] = "martin_luther_king_jr_day"
        holidays[nth_weekday(holiday_year, 2, 0, 3)] = "washingtons_birthday"
        holidays[easter_date(holiday_year) - timedelta(days=2)] = "good_friday"
        holidays[last_weekday(holiday_year, 5, 0)] = "memorial_day"
        holidays[nth_weekday(holiday_year, 9, 0, 1)] = "labor_day"
        holidays[nth_weekday(holiday_year, 11, 3, 4)] = "thanksgiving_day"
    return {day: name for day, name in holidays.items() if day.year == year}


def add_observed_fixed(holidays: dict[date, str], actual: date, name: str) -> None:
    if actual.weekday() == 5:
        observed = actual - timedelta(days=1)
    elif actual.weekday() == 6:
        observed = actual + timedelta(days=1)
    else:
        observed = actual
    holidays[observed] = name


def early_close_reason_for(day: date) -> str:
    if day.weekday() >= 5:
        return ""
    if day == nth_weekday(day.year, 11, 3, 4) + timedelta(days=1):
        return "day_after_thanksgiving"
    if day.month == 12 and day.day == 24:
        return "christmas_eve"
    if day.month == 7 and day.day == 3 and not closed_reason_for(day):
        return "independence_day_eve"
    return ""


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    day = date(year, month, 1)
    offset = (weekday - day.weekday()) % 7
    return day + timedelta(days=offset + 7 * (n - 1))


def last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        day = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        day = date(year, month + 1, 1) - timedelta(days=1)
    return day - timedelta(days=(day.weekday() - weekday) % 7)


def easter_date(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def render_env(report: dict[str, Any]) -> str:
    values = {
        "NUGGET_US_MARKET_SESSION_DATE": report["session_date"],
        "NUGGET_US_MARKET_IS_TRADING_SESSION": "1" if report["is_trading_session"] else "0",
        "NUGGET_US_MARKET_CLOSED_REASON": report["closed_reason"],
        "NUGGET_US_MARKET_EARLY_CLOSE": "1" if report["early_close"] else "0",
        "NUGGET_US_MARKET_EARLY_CLOSE_REASON": report["early_close_reason"],
        "NUGGET_US_MARKET_REGULAR_CLOSE_HM": report["regular_close_hm"],
        "NUGGET_US_MARKET_RECOMMENDED_DURATION_SECONDS": str(report["recommended_duration_seconds"]),
        "NUGGET_US_MARKET_OVERRIDE_STATE": report.get("override_state", ""),
        "NUGGET_US_MARKET_OVERRIDE_APPLIED": report.get("override_applied", ""),
        "NUGGET_US_MARKET_CALENDAR_ERROR": report.get("calendar_error", ""),
    }
    return "\n".join(f"export {key}={shlex.quote(str(value))}" for key, value in values.items())


if __name__ == "__main__":
    raise SystemExit(main())
