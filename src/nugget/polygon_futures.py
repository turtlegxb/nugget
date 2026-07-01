from __future__ import annotations

import csv
import importlib.util
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from nugget.training_data import CSV_COLUMNS, write_csv


POLYGON_BASE_URL = "https://api.massive.com"


@dataclass(frozen=True)
class PolygonGapConfig:
    contracts: tuple[str, ...] = ("MNQH6", "MNQM6")
    start: datetime = datetime(2025, 12, 12, 1, 53, tzinfo=UTC)
    end: datetime = datetime(2026, 5, 15, 1, 52, tzinfo=UTC)
    chunk_days: int = 30
    request_sleep_seconds: float = 13.0
    output_path: Path = Path("data/training/mnq_1m_polygon_gap.csv")
    source_map_path: Path = Path("data/training/mnq_1m_polygon_gap_sources.csv")
    manifest_path: Path = Path("data/training/mnq_1m_polygon_gap_manifest.json")
    force: bool = False


def fetch_polygon_gap(config: PolygonGapConfig) -> dict[str, Any]:
    api_key = polygon_api_key()
    if not api_key:
        raise RuntimeError("Missing Polygon/Massive API key. Set POLYGON_API_KEY or configure the local Polygon retriever.")

    if config.output_path.exists() and config.manifest_path.exists() and not config.force:
        return read_json(config.manifest_path)

    rows_by_timestamp: dict[str, dict[str, Any]] = {}
    sources_by_timestamp: dict[str, dict[str, str]] = {}
    contract_reports = []

    for contract in config.contracts:
        contract_rows = 0
        chunks = []
        for chunk_start, chunk_end in iter_chunks(config.start, config.end, config.chunk_days):
            payload = request_polygon_aggs(
                api_key=api_key,
                contract=contract,
                start=chunk_start,
                end=chunk_end,
            )
            rows = normalize_polygon_results(payload.get("results") or [])
            for row in rows:
                timestamp = str(row["timestamp"])
                existing = rows_by_timestamp.get(timestamp)
                if existing is None or int(row["volume"]) >= int(existing["volume"]):
                    rows_by_timestamp[timestamp] = {key: row[key] for key in CSV_COLUMNS}
                    sources_by_timestamp[timestamp] = {
                        "timestamp": timestamp,
                        "source": "polygon_mnq_1m",
                        "source_symbol": contract,
                        "source_path": str(config.output_path),
                    }
            contract_rows += len(rows)
            chunks.append(
                {
                    "start": chunk_start.isoformat(),
                    "end": chunk_end.isoformat(),
                    "bars": len(rows),
                }
            )
            if config.request_sleep_seconds > 0:
                time.sleep(config.request_sleep_seconds)
        contract_reports.append({"contract": contract, "raw_bars": contract_rows, "chunks": chunks})

    rows = sorted(rows_by_timestamp.values(), key=lambda row: str(row["timestamp"]))
    if not rows:
        raise RuntimeError("Polygon/Massive returned no MNQ rows for the configured gap.")

    write_csv(config.output_path, rows)
    write_source_map(config.source_map_path, [sources_by_timestamp[str(row["timestamp"])] for row in rows])
    manifest = {
        "dataset_id": "mnq_1m_polygon_gap",
        "source": "polygon_mnq_1m",
        "contracts": list(config.contracts),
        "status": "ok",
        "bars": len(rows),
        "start_time": rows[0]["timestamp"],
        "end_time": rows[-1]["timestamp"],
        "requested_start": config.start.isoformat(),
        "requested_end": config.end.isoformat(),
        "output_path": str(config.output_path),
        "source_map_path": str(config.source_map_path),
        "manifest_path": str(config.manifest_path),
        "contract_reports": contract_reports,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    write_json(config.manifest_path, manifest)
    return manifest


def request_polygon_aggs(
    *,
    api_key: str,
    contract: str,
    start: datetime,
    end: datetime,
) -> dict[str, Any]:
    url = f"{POLYGON_BASE_URL}/futures/v1/aggs/{contract}"
    params = {
        "resolution": "1min",
        "window_start.gte": str(to_ns(start)),
        "window_start.lte": str(to_ns(end)),
        "limit": 50000,
        "sort": "window_start.asc",
        "apiKey": api_key,
    }
    results: list[dict[str, Any]] = []
    while url:
        response = requests.get(url, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(65)
            response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        results.extend(payload.get("results") or [])
        next_url = payload.get("next_url")
        url = str(next_url) if next_url else ""
        params = {"apiKey": api_key} if url else {}
    return {"results": results}


def normalize_polygon_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in results:
        try:
            timestamp = datetime.fromtimestamp(int(item["window_start"]) / 1_000_000_000, tz=UTC)
            row = {
                "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": int(float(item.get("volume") or 0)),
            }
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if row["high"] < max(row["open"], row["close"], row["low"]):
            continue
        if row["low"] > min(row["open"], row["close"], row["high"]):
            continue
        rows.append(row)
    return rows


def iter_chunks(start: datetime, end: datetime, chunk_days: int) -> list[tuple[datetime, datetime]]:
    chunks = []
    cursor = start.astimezone(UTC)
    end = end.astimezone(UTC)
    step = timedelta(days=max(1, chunk_days))
    while cursor <= end:
        chunk_end = min(cursor + step - timedelta(minutes=1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(minutes=1)
    return chunks


def to_ns(value: datetime) -> int:
    return int(value.astimezone(UTC).timestamp() * 1_000_000_000)


def polygon_api_key() -> str | None:
    if os.getenv("POLYGON_API_KEY"):
        return os.getenv("POLYGON_API_KEY")
    local_retriever = Path.home() / "Documents/Code/michelle/dao/polygon/polygon_retriever.py"
    if not local_retriever.exists():
        return None
    spec = importlib.util.spec_from_file_location("local_polygon_retriever", local_retriever)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        return str(module.PolygonRetriever().api_key)
    except Exception:
        return None


def write_source_map(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["timestamp", "source", "source_symbol", "source_path"])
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
