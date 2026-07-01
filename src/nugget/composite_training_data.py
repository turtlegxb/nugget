from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from nugget.training_data import CSV_COLUMNS, write_csv


SOURCE_COLUMNS = ["timestamp", "source", "source_symbol", "source_path"]
EASTERN_TZ = "America/New_York"


@dataclass(frozen=True)
class CompositeConfig:
    schwab_csv_path: Path = Path("data/training/mnq_1m_730d.csv")
    schwab_manifest_path: Path = Path("data/training/mnq_1m_730d_manifest.json")
    nq_proxy_csv_path: Path = Path("~/Downloads/Dataset_NQ_1min_2022_2025.csv")
    polygon_gap_csv_path: Path = Path("data/training/mnq_1m_polygon_gap.csv")
    output_path: Path = Path("data/training/mnq_1m_730d_composite.csv")
    source_map_path: Path = Path("data/training/mnq_1m_730d_composite_sources.csv")
    manifest_path: Path = Path("data/training/mnq_1m_730d_composite_manifest.json")
    kaggle_nq_dataset: str = "tgtanalytics/nq-futures-1min-bar-2022-2025"


def build_composite_training_data(config: CompositeConfig) -> dict[str, Any]:
    schwab_manifest = read_json(config.schwab_manifest_path)
    requested_start = parse_iso_utc(str(schwab_manifest["requested_start"]))
    requested_end = parse_iso_utc(str(schwab_manifest["requested_end"]))

    source_rows: dict[str, dict[str, Any]] = {}
    source_map: dict[str, dict[str, str]] = {}
    source_summaries = []

    nq_path = config.nq_proxy_csv_path.expanduser()
    if not nq_path.exists():
        downloaded = try_download_kaggle_nq_dataset(config.kaggle_nq_dataset)
        if downloaded is not None:
            nq_path = downloaded
    if nq_path.exists():
        nq_rows = load_nq_proxy_rows(nq_path, requested_start=requested_start, requested_end=requested_end)
        for row in nq_rows:
            timestamp = str(row["timestamp"])
            source_rows[timestamp] = {key: row[key] for key in CSV_COLUMNS}
            source_map[timestamp] = {
                "timestamp": timestamp,
                "source": "local_nq_1m_proxy",
                "source_symbol": "NQ",
                "source_path": str(nq_path),
            }
        source_summaries.append(source_summary("local_nq_1m_proxy", "NQ", nq_path, nq_rows))

    polygon_path = config.polygon_gap_csv_path
    if polygon_path.exists():
        polygon_rows = load_standard_ohlcv_rows(polygon_path, requested_start=requested_start, requested_end=requested_end)
        for row in polygon_rows:
            timestamp = str(row["timestamp"])
            source_rows[timestamp] = row
            source_map[timestamp] = {
                "timestamp": timestamp,
                "source": "polygon_mnq_1m",
                "source_symbol": "MNQ",
                "source_path": str(polygon_path),
            }
        source_summaries.append(source_summary("polygon_mnq_1m", "MNQ", polygon_path, polygon_rows))

    schwab_path = config.schwab_csv_path
    if schwab_path.exists():
        schwab_rows = load_standard_ohlcv_rows(schwab_path, requested_start=requested_start, requested_end=requested_end)
        for row in schwab_rows:
            timestamp = str(row["timestamp"])
            source_rows[timestamp] = row
            source_map[timestamp] = {
                "timestamp": timestamp,
                "source": "schwab_mnq_1m",
                "source_symbol": "/MNQ",
                "source_path": str(schwab_path),
            }
        source_summaries.append(source_summary("schwab_mnq_1m", "/MNQ", schwab_path, schwab_rows))

    rows = sorted(source_rows.values(), key=lambda row: str(row["timestamp"]))
    if not rows:
        raise RuntimeError("No rows available to build composite MNQ training data.")

    write_csv(config.output_path, rows)
    write_source_map(config.source_map_path, [source_map[str(row["timestamp"])] for row in rows])

    manifest = {
        "dataset_id": "mnq_1m_730d_composite",
        "target_symbol": "/MNQ",
        "interval": "1m",
        "period": "730d",
        "status": "limited" if uncovered_ranges(rows, requested_start, requested_end) else "ok",
        "bars": len(rows),
        "start_time": rows[0]["timestamp"],
        "end_time": rows[-1]["timestamp"],
        "requested_start": requested_start.isoformat(),
        "requested_end": requested_end.isoformat(),
        "output_path": str(config.output_path),
        "source_map_path": str(config.source_map_path),
        "manifest_path": str(config.manifest_path),
        "sources": source_summaries,
        "source_counts": count_sources(source_map.values()),
        "uncovered_ranges": uncovered_ranges(rows, requested_start, requested_end),
        "notes": [
            "Rows from local_nq_1m_proxy use NQ 1-minute bars as a price proxy for MNQ. "
            "NQ and MNQ track the same Nasdaq-100 futures price with different contract multipliers, "
            "but small execution or vendor differences may exist.",
            "Rows from schwab_mnq_1m are direct /MNQ bars and override proxy rows on duplicate timestamps.",
        ],
        "generated_at": datetime.now(UTC).isoformat(),
    }
    write_json(config.manifest_path, manifest)
    return manifest


def load_nq_proxy_rows(path: Path, *, requested_start: datetime, requested_end: datetime) -> list[dict[str, Any]]:
    frame = pd.read_csv(path, usecols=["timestamp ET", "open", "high", "low", "close", "volume"])
    timestamps = pd.to_datetime(frame["timestamp ET"], format="%m/%d/%Y %H:%M", errors="raise")
    localized = timestamps.dt.tz_localize(EASTERN_TZ, ambiguous="infer", nonexistent="shift_forward")
    frame["timestamp"] = localized.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    rows = []
    for row in frame[["timestamp", "open", "high", "low", "close", "volume"]].itertuples(index=False):
        item = normalize_row(row._asdict())
        if item is None:
            continue
        timestamp = parse_compact_utc(str(item["timestamp"]))
        if requested_start <= timestamp <= requested_end:
            rows.append(item)
    return rows


def try_download_kaggle_nq_dataset(dataset: str) -> Path | None:
    try:
        import kagglehub
    except Exception:
        return None
    try:
        dataset_dir = Path(kagglehub.dataset_download(dataset))
    except Exception:
        return None

    candidates = sorted(
        path
        for path in dataset_dir.rglob("*.csv")
        if "nq" in path.name.lower() and "1min" in path.name.lower()
    )
    if not candidates:
        candidates = sorted(dataset_dir.rglob("*.csv"))
    return candidates[0] if candidates else None


def load_standard_ohlcv_rows(path: Path, *, requested_start: datetime, requested_end: datetime) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            item = normalize_row(raw_row)
            if item is None:
                continue
            timestamp = parse_compact_utc(str(item["timestamp"]))
            if requested_start <= timestamp <= requested_end:
                rows.append(item)
    return rows


def normalize_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    try:
        row = {
            "timestamp": str(raw["timestamp"]),
            "open": float(raw["open"]),
            "high": float(raw["high"]),
            "low": float(raw["low"]),
            "close": float(raw["close"]),
            "volume": int(float(raw.get("volume") or 0)),
        }
    except (KeyError, TypeError, ValueError):
        return None
    if row["high"] < max(row["open"], row["close"], row["low"]):
        return None
    if row["low"] > min(row["open"], row["close"], row["high"]):
        return None
    return row


def uncovered_ranges(rows: list[dict[str, Any]], requested_start: datetime, requested_end: datetime) -> list[dict[str, str]]:
    if not rows:
        return [{"start": requested_start.isoformat(), "end": requested_end.isoformat(), "reason": "no_rows"}]

    first = parse_compact_utc(str(rows[0]["timestamp"]))
    last = parse_compact_utc(str(rows[-1]["timestamp"]))
    ranges = []
    if first - requested_start >= timedelta(minutes=1):
        ranges.append({"start": requested_start.isoformat(), "end": (first - timedelta(minutes=1)).isoformat()})
    if requested_end - last >= timedelta(minutes=1):
        ranges.append({"start": (last + timedelta(minutes=1)).isoformat(), "end": requested_end.isoformat()})

    # This intentionally captures only source-level holes, not weekend/session closures.
    source_breaks = []
    previous = first
    for row in rows[1:]:
        current = parse_compact_utc(str(row["timestamp"]))
        if current - previous > timedelta(days=7):
            source_breaks.append(
                {
                    "start": (previous + timedelta(minutes=1)).isoformat(),
                    "end": (current - timedelta(minutes=1)).isoformat(),
                }
            )
        previous = current
    return ranges + source_breaks


def source_summary(source: str, symbol: str, path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "source": source,
        "symbol": symbol,
        "path": str(path),
        "bars": len(rows),
        "start_time": rows[0]["timestamp"] if rows else None,
        "end_time": rows[-1]["timestamp"] if rows else None,
    }


def count_sources(items: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        source = str(item["source"])
        counts[source] = counts.get(source, 0) + 1
    return counts


def write_source_map(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SOURCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def parse_iso_utc(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value).astimezone(UTC)


def parse_compact_utc(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z").astimezone(UTC)
