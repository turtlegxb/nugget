from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from nugget.polygon_futures import polygon_api_key
from nugget.training_data import CSV_COLUMNS, write_csv


POLYGON_EQUITIES_BASE_URL = "https://api.polygon.io"


@dataclass(frozen=True)
class PolygonEquityConfig:
    symbol: str = "TQQQ"
    start: date = date(2024, 6, 26)
    end: date = date(2026, 6, 26)
    multiplier: int = 1
    timespan: str = "minute"
    adjusted: bool = True
    chunk_days: int = 30
    request_sleep_seconds: float = 1.0
    output_path: Path = Path("data/training/tqqq_1m_730d_polygon.csv")
    source_map_path: Path = Path("data/training/tqqq_1m_730d_polygon_sources.csv")
    manifest_path: Path = Path("data/training/tqqq_1m_730d_polygon_manifest.json")
    cache_dir: Path = Path("data/cache/polygon_equity_chunks")
    force: bool = False
    rebuild_output: bool = False
    max_chunks: int | None = None


def fetch_polygon_equity_history(config: PolygonEquityConfig) -> dict[str, Any]:
    api_key = polygon_api_key()
    if not api_key:
        raise RuntimeError("Missing Polygon API key. Set POLYGON_API_KEY or configure the local Polygon retriever.")
    if config.output_path.exists() and config.manifest_path.exists() and not config.force and not config.rebuild_output:
        return read_json(config.manifest_path)
    if config.start > config.end:
        raise ValueError("start must be before or equal to end")
    if config.chunk_days <= 0:
        raise ValueError("chunk_days must be positive")

    rows_by_timestamp: dict[str, dict[str, Any]] = {}
    source_by_timestamp: dict[str, dict[str, str]] = {}
    chunks = list(iter_date_chunks(config.start, config.end, config.chunk_days))
    if config.max_chunks is not None:
        chunks = chunks[: max(0, config.max_chunks)]

    chunk_reports = []
    errors = []
    for index, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        cache_path = chunk_cache_path(config, chunk_start, chunk_end)
        report = {
            "index": index,
            "start": chunk_start.isoformat(),
            "end": chunk_end.isoformat(),
            "status": "ok",
            "bars": 0,
            "cache_path": str(cache_path),
        }
        try:
            if cache_path.exists() and not config.force:
                payload = read_json(cache_path)
                source = "cache"
            else:
                payload = request_polygon_equity_aggs(
                    api_key=api_key,
                    symbol=config.symbol,
                    multiplier=config.multiplier,
                    timespan=config.timespan,
                    start=chunk_start,
                    end=chunk_end,
                    adjusted=config.adjusted,
                )
                write_json(cache_path, payload)
                source = "polygon"
            rows = normalize_polygon_equity_results(payload.get("results") or [])
            for row in rows:
                timestamp = str(row["timestamp"])
                rows_by_timestamp[timestamp] = {key: row[key] for key in CSV_COLUMNS}
                source_by_timestamp[timestamp] = {
                    "timestamp": timestamp,
                    "source": "polygon_tqqq_1m",
                    "source_symbol": config.symbol.upper(),
                    "source_path": str(config.output_path),
                }
            report["source"] = source
            report["bars"] = len(rows)
            report["results_count"] = int(payload.get("resultsCount") or len(rows))
            report["query_count"] = int(payload.get("queryCount") or 0)
        except Exception as exc:  # noqa: BLE001 - chunk-level failures belong in the manifest.
            report["status"] = "error"
            report["error"] = sanitize_error(exc)
            errors.append(report)
        chunk_reports.append(report)
        if config.request_sleep_seconds > 0 and index < len(chunks):
            time.sleep(config.request_sleep_seconds)

    rows = sorted(rows_by_timestamp.values(), key=lambda row: str(row["timestamp"]))
    if not rows:
        raise RuntimeError("Polygon returned no equity aggregate rows for the configured request.")

    write_csv(config.output_path, rows)
    write_source_map(config.source_map_path, [source_by_timestamp[str(row["timestamp"])] for row in rows])
    empty_chunks = [chunk for chunk in chunk_reports if chunk["status"] == "ok" and int(chunk.get("bars") or 0) == 0]
    nonempty_chunks = [chunk for chunk in chunk_reports if chunk["status"] == "ok" and int(chunk.get("bars") or 0) > 0]
    status = "partial" if errors else ("limited" if empty_chunks and nonempty_chunks else "ok")
    manifest = {
        "dataset_id": dataset_slug(config.symbol, config.multiplier, config.timespan, "polygon"),
        "source": "polygon_equity_agg",
        "symbol": config.symbol.upper(),
        "multiplier": config.multiplier,
        "timespan": config.timespan,
        "adjusted": config.adjusted,
        "status": status,
        "bars": len(rows),
        "start_time": rows[0]["timestamp"],
        "end_time": rows[-1]["timestamp"],
        "requested_start": config.start.isoformat(),
        "requested_end": config.end.isoformat(),
        "output_path": str(config.output_path),
        "source_map_path": str(config.source_map_path),
        "manifest_path": str(config.manifest_path),
        "cache_dir": str(config.cache_dir),
        "chunk_days": config.chunk_days,
        "chunks_total": len(chunks),
        "chunks_ok": sum(1 for chunk in chunk_reports if chunk["status"] == "ok"),
        "chunks_error": len(errors),
        "chunks_empty": len(empty_chunks),
        "first_nonempty_chunk": nonempty_chunks[0] if nonempty_chunks else None,
        "last_nonempty_chunk": nonempty_chunks[-1] if nonempty_chunks else None,
        "chunks": chunk_reports,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    write_json(config.manifest_path, manifest)
    return manifest


def request_polygon_equity_aggs(
    *,
    api_key: str,
    symbol: str,
    multiplier: int,
    timespan: str,
    start: date,
    end: date,
    adjusted: bool,
) -> dict[str, Any]:
    url = (
        f"{POLYGON_EQUITIES_BASE_URL}/v2/aggs/ticker/"
        f"{symbol.upper()}/range/{multiplier}/{timespan}/{start.isoformat()}/{end.isoformat()}"
    )
    params: dict[str, Any] = {
        "adjusted": str(adjusted).lower(),
        "sort": "asc",
        "limit": 50000,
        "apiKey": api_key,
    }
    results: list[dict[str, Any]] = []
    query_count = 0
    status = ""
    request_id = ""
    while url:
        response = requests.get(url, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(65)
            response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") == "ERROR":
            raise RuntimeError(str(payload.get("error") or payload))
        results.extend(payload.get("results") or [])
        query_count += int(payload.get("queryCount") or 0)
        status = str(payload.get("status") or status)
        request_id = str(payload.get("request_id") or request_id)
        next_url = payload.get("next_url")
        url = str(next_url) if next_url else ""
        params = {"apiKey": api_key} if url else {}
    return {
        "ticker": symbol.upper(),
        "adjusted": adjusted,
        "queryCount": query_count,
        "resultsCount": len(results),
        "status": status,
        "request_id": request_id,
        "results": results,
    }


def normalize_polygon_equity_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in results:
        try:
            timestamp = datetime.fromtimestamp(int(item["t"]) / 1000, tz=UTC)
            row = {
                "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "open": float(item["o"]),
                "high": float(item["h"]),
                "low": float(item["l"]),
                "close": float(item["c"]),
                "volume": int(float(item.get("v") or 0)),
            }
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if row["high"] < max(row["open"], row["close"], row["low"]):
            continue
        if row["low"] > min(row["open"], row["close"], row["high"]):
            continue
        rows.append(row)
    return rows


def iter_date_chunks(start: date, end: date, chunk_days: int) -> list[tuple[date, date]]:
    chunks = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def chunk_cache_path(config: PolygonEquityConfig, start: date, end: date) -> Path:
    token = "".join(char if char.isalnum() else "_" for char in config.symbol.upper()).strip("_")
    adjusted = "adj" if config.adjusted else "raw"
    name = (
        f"polygon_{token}_{config.multiplier}{config.timespan}_"
        f"{adjusted}_{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}.json"
    )
    return config.cache_dir / name


def dataset_slug(symbol: str, multiplier: int, timespan: str, source: str) -> str:
    raw = f"{symbol}_{multiplier}{timespan}_{source}".lower()
    safe = "".join(char if char.isalnum() else "_" for char in raw)
    return "_".join(part for part in safe.split("_") if part)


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


def sanitize_error(exc: Exception) -> str:
    message = str(exc)
    for marker in ("apiKey=", "apikey="):
        if marker in message:
            prefix, suffix = message.split(marker, 1)
            for separator in ("&", " ", ")"):
                if separator in suffix:
                    _, rest = suffix.split(separator, 1)
                    message = f"{prefix}{marker}<redacted>{separator}{rest}"
                    break
            else:
                message = f"{prefix}{marker}<redacted>"
    return message[:500]
