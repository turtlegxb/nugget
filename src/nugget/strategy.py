from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from nugget.config import NuggetConfig
from nugget.indicators import atr, ema, vwap
from nugget.market_data import HistoryResult, history_summary
from nugget.models import Bar


EASTERN = ZoneInfo("America/New_York")
RTH_START = time(9, 30)
RTH_END = time(16, 0)


def generate_plan(history: HistoryResult, config: NuggetConfig, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    session_date = latest_session_date(history.bars, now=now)
    session_bars = bars_for_session(history.bars, session_date=session_date)
    opening_bars = first_minutes(session_bars, minutes=config.strategy.opening_range_minutes)
    latest = session_bars[-1] if session_bars else None

    context = build_context(session_bars, opening_bars, config)
    signal = build_signal(session_bars, opening_bars, context, config, latest=latest, now=now)
    risk = build_risk(signal, context, config)

    return {
        "generated_at": now.astimezone(UTC).isoformat(),
        "instrument": {
            "symbol": config.data.symbol,
            "yfinance_symbol": config.data.yfinance_symbol,
            "tick_size": config.risk.tick_size,
            "tick_value": config.risk.tick_value,
            "dollar_per_point": config.risk.dollar_per_point,
        },
        "data": history_summary(history),
        "config": {
            "data": {
                "history_provider": config.data.history_provider,
                "fallback_history_provider": config.data.fallback_history_provider,
                "period": config.data.yfinance_period,
                "interval": config.data.interval,
                "extended_hours": config.data.extended_hours,
            },
            "strategy": asdict(config.strategy),
            "risk": {
                "account_equity": config.risk.account_equity,
                "risk_per_trade_pct": config.risk.risk_per_trade_pct,
                "max_contracts": config.risk.max_contracts,
            },
        },
        "session": {
            "date_et": session_date.isoformat() if session_date else None,
            "bar_count": len(session_bars),
            "latest_bar": latest.to_dict() if latest else None,
            "latest_et": latest.timestamp.astimezone(EASTERN).isoformat() if latest else None,
        },
        "context": context,
        "signal": signal,
        "risk": risk,
    }


def build_context(session_bars: list[Bar], opening_bars: list[Bar], config: NuggetConfig) -> dict[str, Any]:
    closes = [bar.close for bar in session_bars]
    fast_values = ema(closes, config.strategy.ema_fast_period)
    slow_values = ema(closes, config.strategy.ema_slow_period)
    opening_high = max((bar.high for bar in opening_bars), default=None)
    opening_low = min((bar.low for bar in opening_bars), default=None)
    opening_mid = (
        (opening_high + opening_low) / 2.0
        if opening_high is not None and opening_low is not None
        else None
    )
    latest_vwap = vwap(session_bars)
    latest_atr = atr(session_bars, config.strategy.atr_period)

    return {
        "opening_range": {
            "minutes": config.strategy.opening_range_minutes,
            "complete": opening_range_is_complete(opening_bars, config.strategy.opening_range_minutes),
            "high": opening_high,
            "low": opening_low,
            "mid": opening_mid,
        },
        "vwap": latest_vwap,
        "ema_fast": last_real(fast_values),
        "ema_slow": last_real(slow_values),
        "atr_points": latest_atr,
    }


def build_signal(
    session_bars: list[Bar],
    opening_bars: list[Bar],
    context: dict[str, Any],
    config: NuggetConfig,
    *,
    latest: Bar | None,
    now: datetime,
) -> dict[str, Any]:
    reasons = []
    if latest is None:
        return flat_signal("waiting_for_market_data", ["No session bars are available."])

    range_info = context["opening_range"]
    if not range_info["complete"]:
        return flat_signal(
            "opening_range_incomplete",
            [f"Need {config.strategy.opening_range_minutes} minutes of RTH bars before scanning."],
        )

    latest_et = latest.timestamp.astimezone(EASTERN)
    no_new_entry_after = parse_et_time(config.strategy.no_new_entry_after_et)
    if latest_et.time() >= no_new_entry_after:
        return flat_signal(
            "after_new_entry_cutoff",
            [f"Latest bar is after {config.strategy.no_new_entry_after_et} ET new-entry cutoff."],
        )

    opening_high = range_info["high"]
    opening_low = range_info["low"]
    latest_vwap = context["vwap"]
    ema_fast = context["ema_fast"]
    ema_slow = context["ema_slow"]
    if None in {opening_high, opening_low, latest_vwap, ema_fast, ema_slow}:
        return flat_signal("insufficient_indicators", ["VWAP, EMA, or opening range is unavailable."])

    assert opening_high is not None
    assert opening_low is not None
    assert latest_vwap is not None
    assert ema_fast is not None
    assert ema_slow is not None

    if latest.close > opening_high:
        reasons.append("Close is above opening range high.")
        if latest.close > latest_vwap:
            reasons.append("Close is above VWAP.")
        if ema_fast >= ema_slow:
            reasons.append("Fast EMA is above slow EMA.")
        if latest.close > latest_vwap and ema_fast >= ema_slow:
            return directional_signal(
                "long",
                "opening_range_breakout",
                latest.close,
                opening_high,
                reasons,
            )

    if latest.close < opening_low:
        reasons.append("Close is below opening range low.")
        if latest.close < latest_vwap:
            reasons.append("Close is below VWAP.")
        if ema_fast <= ema_slow:
            reasons.append("Fast EMA is below slow EMA.")
        if latest.close < latest_vwap and ema_fast <= ema_slow:
            return directional_signal(
                "short",
                "opening_range_breakdown",
                latest.close,
                opening_low,
                reasons,
            )

    if not reasons:
        reasons.append("Latest close is still inside the opening range.")
    return flat_signal("no_confirmed_breakout", reasons)


def build_risk(signal: dict[str, Any], context: dict[str, Any], config: NuggetConfig) -> dict[str, Any]:
    if signal["side"] == "flat":
        return {
            "status": "inactive",
            "reason": "No active directional signal.",
            "contracts": 0,
        }

    entry = signal["entry_reference"]
    atr_points = context.get("atr_points")
    raw_stop_points = (
        atr_points * config.strategy.atr_stop_multiplier
        if isinstance(atr_points, (int, float)) and atr_points > 0
        else config.strategy.min_stop_points
    )
    stop_points = clamp(raw_stop_points, config.strategy.min_stop_points, config.strategy.max_stop_points)
    stop_points = round_to_tick(stop_points, config.risk.tick_size)
    risk_dollars_per_contract = stop_points * config.risk.dollar_per_point
    risk_budget = config.risk.account_equity * config.risk.risk_per_trade_pct
    contracts = 0
    if risk_dollars_per_contract > 0:
        contracts = int(risk_budget // risk_dollars_per_contract)
    contracts = min(max(0, contracts), config.risk.max_contracts)

    side = signal["side"]
    if side == "long":
        stop = entry - stop_points
        target = entry + stop_points * config.strategy.target_r
    else:
        stop = entry + stop_points
        target = entry - stop_points * config.strategy.target_r

    return {
        "status": "ready" if contracts > 0 else "blocked",
        "risk_budget_dollars": round(risk_budget, 2),
        "risk_dollars_per_contract": round(risk_dollars_per_contract, 2),
        "contracts": contracts,
        "stop_points": stop_points,
        "stop": round_to_tick(stop, config.risk.tick_size),
        "target": round_to_tick(target, config.risk.tick_size),
        "target_r": config.strategy.target_r,
    }


def latest_session_date(bars: tuple[Bar, ...], *, now: datetime) -> date | None:
    if bars:
        return bars[-1].timestamp.astimezone(EASTERN).date()
    return now.astimezone(EASTERN).date()


def bars_for_session(bars: tuple[Bar, ...], *, session_date: date | None) -> list[Bar]:
    if session_date is None:
        return []
    output = []
    for bar in bars:
        local = bar.timestamp.astimezone(EASTERN)
        if local.date() == session_date and RTH_START <= local.time() < RTH_END:
            output.append(bar)
    return output


def first_minutes(bars: list[Bar], *, minutes: int) -> list[Bar]:
    if not bars:
        return []
    start_dt = datetime.combine(bars[0].timestamp.astimezone(EASTERN).date(), RTH_START, tzinfo=EASTERN)
    cutoff = start_dt + timedelta(minutes=minutes)
    return [bar for bar in bars if bar.timestamp.astimezone(EASTERN) < cutoff]


def opening_range_is_complete(opening_bars: list[Bar], minutes: int) -> bool:
    if not opening_bars:
        return False
    latest_et = opening_bars[-1].timestamp.astimezone(EASTERN)
    start_dt = datetime.combine(latest_et.date(), RTH_START, tzinfo=EASTERN)
    return latest_et >= start_dt + timedelta(minutes=minutes - 5)


def directional_signal(
    side: str,
    setup: str,
    entry_reference: float,
    trigger_level: float,
    reasons: list[str],
) -> dict[str, Any]:
    return {
        "side": side,
        "setup": setup,
        "status": "candidate",
        "entry_reference": entry_reference,
        "trigger_level": trigger_level,
        "reasons": reasons,
    }


def flat_signal(status: str, reasons: list[str]) -> dict[str, Any]:
    return {
        "side": "flat",
        "setup": None,
        "status": status,
        "entry_reference": None,
        "trigger_level": None,
        "reasons": reasons,
    }


def last_real(values: list[float | None]) -> float | None:
    for value in reversed(values):
        if value is not None:
            return value
    return None


def clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)


def round_to_tick(value: float, tick_size: float) -> float:
    if tick_size <= 0:
        return value
    return round(round(value / tick_size) * tick_size, 10)


def parse_et_time(value: str) -> time:
    hour_raw, minute_raw = value.split(":", 1)
    return time(int(hour_raw), int(minute_raw))
