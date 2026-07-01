from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from nugget.training_data import (
    FetchTrainingConfig,
    build_manifest,
    dataset_slug,
    iter_time_chunks,
    normalize_schwab_candles,
)


def test_iter_time_chunks_splits_range() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = datetime(2026, 1, 10, tzinfo=UTC)

    chunks = list(iter_time_chunks(start=start, end=end, chunk_days=4))

    assert chunks == [
        (datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 5, tzinfo=UTC)),
        (datetime(2026, 1, 5, tzinfo=UTC), datetime(2026, 1, 9, tzinfo=UTC)),
        (datetime(2026, 1, 9, tzinfo=UTC), datetime(2026, 1, 10, tzinfo=UTC)),
    ]


def test_normalize_schwab_candles() -> None:
    rows = normalize_schwab_candles(
        {
            "candles": [
                {
                    "datetime": 1767225600000,
                    "open": 100,
                    "high": 102,
                    "low": 99,
                    "close": 101,
                    "volume": 12,
                }
            ]
        }
    )

    assert rows == [
        {
            "timestamp": "2026-01-01T00:00:00+0000",
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 12,
        }
    ]


def test_build_manifest_shape() -> None:
    config = FetchTrainingConfig(
        output_path=Path("data/training/mnq_1m_730d.csv"),
        manifest_path=Path("data/training/mnq_1m_730d_manifest.json"),
    )
    rows = [
        {
            "timestamp": "2026-01-01T00:00:00+0000",
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 12,
        }
    ]

    manifest = build_manifest(
        config=config,
        rows=rows,
        requested_start=datetime(2024, 1, 1, tzinfo=UTC),
        requested_end=datetime(2026, 1, 1, tzinfo=UTC),
        chunks=[{"status": "ok", "bars": 1}],
        errors=[],
    )

    assert manifest["dataset_id"] == "mnq_1m_730d"
    assert manifest["status"] == "ok"
    assert manifest["bars"] == 1
    assert manifest["chunks_empty"] == 0


def test_dataset_slug() -> None:
    assert dataset_slug("/MNQ", "1m", "730d") == "mnq_1m_730d"


def test_build_manifest_marks_limited_when_old_chunks_are_empty() -> None:
    config = FetchTrainingConfig()
    rows = [
        {
            "timestamp": "2026-06-01T00:00:00+0000",
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 12,
        }
    ]

    manifest = build_manifest(
        config=config,
        rows=rows,
        requested_start=datetime(2024, 6, 1, tzinfo=UTC),
        requested_end=datetime(2026, 6, 1, tzinfo=UTC),
        chunks=[
            {"status": "ok", "bars": 0, "index": 1},
            {"status": "ok", "bars": 1, "index": 2},
        ],
        errors=[],
    )

    assert manifest["status"] == "limited"
    assert manifest["chunks_empty"] == 1
    assert manifest["first_nonempty_chunk"]["index"] == 2
