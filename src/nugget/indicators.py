from __future__ import annotations

from nugget.models import Bar


def ema(values: list[float], period: int) -> list[float | None]:
    if period <= 0:
        raise ValueError("EMA period must be positive")
    if not values:
        return []

    output: list[float | None] = []
    alpha = 2.0 / (period + 1.0)
    current: float | None = None
    for index, value in enumerate(values):
        if index + 1 < period:
            output.append(None)
            continue
        if current is None:
            current = sum(values[index + 1 - period : index + 1]) / period
        else:
            current = alpha * value + (1.0 - alpha) * current
        output.append(current)
    return output


def vwap(bars: list[Bar]) -> float | None:
    notional = 0.0
    volume = 0
    for bar in bars:
        if bar.volume <= 0:
            continue
        typical = (bar.high + bar.low + bar.close) / 3.0
        notional += typical * bar.volume
        volume += bar.volume
    if volume <= 0:
        return None
    return notional / volume


def atr(bars: list[Bar], period: int) -> float | None:
    if period <= 0:
        raise ValueError("ATR period must be positive")
    if len(bars) < period + 1:
        return None

    true_ranges = []
    previous_close = bars[0].close
    for bar in bars[1:]:
        true_ranges.append(
            max(
                bar.high - bar.low,
                abs(bar.high - previous_close),
                abs(bar.low - previous_close),
            )
        )
        previous_close = bar.close

    if len(true_ranges) < period:
        return None
    window = true_ranges[-period:]
    return sum(window) / len(window)
