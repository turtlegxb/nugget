from __future__ import annotations

from datetime import UTC, datetime

from nugget.composite_training_data import uncovered_ranges


def test_uncovered_ranges_ignores_sub_minute_edges() -> None:
    rows = [
        {
            "timestamp": "2026-01-01T00:01:00+0000",
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1,
        }
    ]

    ranges = uncovered_ranges(
        rows,
        datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC),
        datetime(2026, 1, 1, 0, 1, 20, tzinfo=UTC),
    )

    assert ranges == []
