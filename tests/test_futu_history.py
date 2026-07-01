from __future__ import annotations

from datetime import date
from pathlib import Path

from nugget.futu_history import (
    FutuHistoryConfig,
    build_manifest,
    dataset_slug,
    iter_date_chunks,
    normalize_futu_klines,
    request_history_rows,
)


def test_iter_date_chunks_is_inclusive() -> None:
    chunks = iter_date_chunks(date(2026, 1, 1), date(2026, 1, 10), 4)

    assert chunks == [
        (date(2026, 1, 1), date(2026, 1, 4)),
        (date(2026, 1, 5), date(2026, 1, 8)),
        (date(2026, 1, 9), date(2026, 1, 10)),
    ]


def test_normalize_futu_klines_uses_new_york_market_time() -> None:
    rows = normalize_futu_klines(
        [
            {
                "code": "US.TQQQ",
                "time_key": "2026-06-05 00:00:00",
                "open": "82.00",
                "high": "82.10",
                "low": "81.90",
                "close": "82.05",
                "volume": "100",
            },
            {
                "code": "US.TQQQ",
                "time_key": "2026-06-05 09:30:00",
                "open": "80.00",
                "high": "80.10",
                "low": "79.90",
                "close": "80.05",
                "volume": "1234",
            }
        ],
        code="US.TQQQ",
    )

    assert rows == [
        {
            "timestamp": "2026-06-05T13:30:00+0000",
            "open": 80.0,
            "high": 80.1,
            "low": 79.9,
            "close": 80.05,
            "volume": 1234,
        }
    ]


def test_normalize_futu_klines_can_disable_market_minute_filter() -> None:
    rows = normalize_futu_klines(
        [
            {
                "code": "US.TQQQ",
                "time_key": "2026-06-05 00:00:00",
                "open": "82.00",
                "high": "82.10",
                "low": "81.90",
                "close": "82.05",
                "volume": "100",
            }
        ],
        code="US.TQQQ",
        market_start_minute=None,
        market_end_minute=None,
    )

    assert rows[0]["timestamp"] == "2026-06-05T04:00:00+0000"


def test_normalize_futu_klines_filters_other_codes_and_invalid_ranges() -> None:
    rows = normalize_futu_klines(
        [
            {
                "code": "US.QQQ",
                "time_key": "2026-06-05 09:30:00",
                "open": 80,
                "high": 80,
                "low": 80,
                "close": 80,
                "volume": 1,
            },
            {
                "code": "US.TQQQ",
                "time_key": "2026-06-05 09:31:00",
                "open": 80,
                "high": 79,
                "low": 78,
                "close": 80,
                "volume": 1,
            },
            {
                "code": "US.TQQQ",
                "time_key": "2026-06-05 09:32:00",
                "open": 80,
                "high": 81,
                "low": 79,
                "close": 80.5,
                "volume": 1,
            },
        ],
        code="US.TQQQ",
    )

    assert len(rows) == 1
    assert rows[0]["timestamp"] == "2026-06-05T13:32:00+0000"


class FakeEnum:
    K_1M = "K_1M"
    NONE = "NONE"
    ALL = "ALL"


class FakeFutu:
    RET_OK = 0
    KLType = FakeEnum
    AuType = FakeEnum
    Session = FakeEnum


class FakeFrame:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows

    def to_dict(self, orient: str) -> list[dict[str, object]]:
        assert orient == "records"
        return self.rows


class FakeQuoteContext:
    def __init__(self) -> None:
        self.calls = 0

    def request_history_kline(self, **kwargs: object) -> tuple[int, FakeFrame, str | None]:
        self.calls += 1
        assert kwargs["code"] == "US.TQQQ"
        assert kwargs["session"] == "ALL"
        if self.calls == 1:
            return 0, FakeFrame([{"code": "US.TQQQ", "time_key": "2026-06-05 09:30:00"}]), "next"
        return 0, FakeFrame([{"code": "US.TQQQ", "time_key": "2026-06-05 09:31:00"}]), None


def test_request_history_rows_pages_until_key_is_empty() -> None:
    quote_ctx = FakeQuoteContext()

    rows, pages = request_history_rows(
        futu=FakeFutu,
        quote_ctx=quote_ctx,
        config=FutuHistoryConfig(code="US.TQQQ"),
        start=date(2026, 6, 5),
        end=date(2026, 6, 5),
    )

    assert pages == 2
    assert quote_ctx.calls == 2
    assert [row["time_key"] for row in rows] == ["2026-06-05 09:30:00", "2026-06-05 09:31:00"]


def test_build_manifest_shape() -> None:
    config = FutuHistoryConfig(
        code="US.TQQQ",
        output_path=Path("data/training/tqqq_1m_730d_futu.csv"),
        source_map_path=Path("data/training/tqqq_1m_730d_futu_sources.csv"),
        manifest_path=Path("data/training/tqqq_1m_730d_futu_manifest.json"),
    )
    rows = [
        {
            "timestamp": "2026-06-05T13:30:00+0000",
            "open": 80.0,
            "high": 80.1,
            "low": 79.9,
            "close": 80.05,
            "volume": 1234,
        }
    ]

    manifest = build_manifest(
        config=config,
        rows=rows,
        requested_start=date(2024, 6, 5),
        requested_end=date(2026, 6, 5),
        chunks=[{"status": "ok", "bars": 1, "index": 1}],
        errors=[],
    )

    assert manifest["dataset_id"] == "us_tqqq_k_1m_730d_futu"
    assert manifest["source"] == "futu_history_kline"
    assert manifest["status"] == "ok"
    assert manifest["bars"] == 1
    assert manifest["source_map_path"] == "data/training/tqqq_1m_730d_futu_sources.csv"


def test_dataset_slug() -> None:
    assert dataset_slug("US.TQQQ", "K_1M", "730d", "futu") == "us_tqqq_k_1m_730d_futu"
