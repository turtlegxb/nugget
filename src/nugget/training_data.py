from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from nugget.cli_utils import load_env
from nugget.market_data import build_schwab_adapter, safe_cache_token, write_json


CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class FetchTrainingConfig:
    symbol: str = "/MNQ"
    days: int = 730
    interval: str = "1m"
    chunk_days: int = 7
    extended_hours: bool = True
    output_path: Path = Path("data/training/mnq_1m_730d.csv")
    manifest_path: Path = Path("data/training/mnq_1m_730d_manifest.json")
    cache_dir: Path = Path("data/cache/schwab_training_chunks")
    end: datetime | None = None
    force: bool = False
    allow_partial: bool = False
    max_chunks: int | None = None


def fetch_mnq_training_data(config: FetchTrainingConfig) -> dict[str, Any]:
    if config.interval != "1m":
        raise ValueError("Only 1m training fetch is implemented.")
    if config.days <= 0:
        raise ValueError("days must be positive.")
    if config.chunk_days <= 0:
        raise ValueError("chunk_days must be positive.")

    load_env()
    end = (config.end or datetime.now(UTC)).astimezone(UTC)
    start = end - timedelta(days=config.days)
    chunks = list(iter_time_chunks(start=start, end=end, chunk_days=config.chunk_days))
    if config.max_chunks is not None:
        chunks = chunks[: max(0, config.max_chunks)]

    adapter = build_schwab_adapter()
    rows_by_timestamp: dict[str, dict[str, Any]] = {}
    chunk_reports: list[dict[str, Any]] = []
    errors = []

    for index, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        print(
            f"fetching chunk {index}/{len(chunks)} "
            f"{chunk_start.isoformat()} -> {chunk_end.isoformat()}",
            file=sys.stderr,
            flush=True,
        )
        cache_path = chunk_cache_path(
            config.cache_dir,
            symbol=config.symbol,
            interval=config.interval,
            start=chunk_start,
            end=chunk_end,
        )
        try:
            if cache_path.exists() and not config.force:
                wrapper = json.loads(cache_path.read_text(encoding="utf-8"))
                source = "cache"
            else:
                payload = adapter.get_one_minute_history(
                    config.symbol,
                    start_datetime=chunk_start,
                    end_datetime=chunk_end,
                    extended_hours=config.extended_hours,
                )
                wrapper = {
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "symbol": config.symbol,
                    "source": "schwab",
                    "interval": config.interval,
                    "extended_hours": config.extended_hours,
                    "chunk_start": chunk_start.isoformat(),
                    "chunk_end": chunk_end.isoformat(),
                    "payload": payload,
                }
                write_json(cache_path, wrapper)
                source = "schwab"

            chunk_rows = normalize_schwab_candles(wrapper.get("payload", {}))
            for row in chunk_rows:
                rows_by_timestamp[str(row["timestamp"])] = row
            chunk_reports.append(
                {
                    "index": index,
                    "status": "ok",
                    "source": source,
                    "start": chunk_start.isoformat(),
                    "end": chunk_end.isoformat(),
                    "bars": len(chunk_rows),
                    "cache_path": str(cache_path),
                }
            )
            print(
                f"chunk {index}/{len(chunks)} ok source={source} bars={len(chunk_rows)}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - the manifest records chunk-level failure details.
            message = friendly_fetch_error(exc)
            error = {
                "index": index,
                "status": "error",
                "start": chunk_start.isoformat(),
                "end": chunk_end.isoformat(),
                "error": message,
            }
            errors.append(error)
            chunk_reports.append(error)
            if not config.allow_partial:
                raise RuntimeError(f"Failed fetching chunk {index}/{len(chunks)}: {message}") from exc

        request_sleep = env_float("NUGGET_TRAINING_FETCH_SLEEP_SECONDS", 0.1)
        if request_sleep > 0:
            time.sleep(request_sleep)

    rows = sorted(rows_by_timestamp.values(), key=lambda row: str(row["timestamp"]))
    if not rows:
        raise RuntimeError("No MNQ 1m bars were fetched.")

    write_csv(config.output_path, rows)
    manifest = build_manifest(
        config=config,
        rows=rows,
        requested_start=start,
        requested_end=end,
        chunks=chunk_reports,
        errors=errors,
    )
    write_json(config.manifest_path, manifest)
    return manifest


def iter_time_chunks(
    *,
    start: datetime,
    end: datetime,
    chunk_days: int,
) -> Iterable[tuple[datetime, datetime]]:
    cursor = start.astimezone(UTC)
    end = end.astimezone(UTC)
    step = timedelta(days=chunk_days)
    while cursor < end:
        chunk_end = min(cursor + step, end)
        yield cursor, chunk_end
        cursor = chunk_end


def normalize_schwab_candles(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candles = payload.get("candles") if isinstance(payload, dict) else None
    if not candles:
        return []

    rows = []
    for candle in candles:
        if not isinstance(candle, dict):
            continue
        try:
            timestamp_ms = int(float(candle["datetime"]))
            timestamp = datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S%z")
            row = {
                "timestamp": timestamp,
                "open": float(candle["open"]),
                "high": float(candle["high"]),
                "low": float(candle["low"]),
                "close": float(candle["close"]),
                "volume": int(float(candle.get("volume") or 0)),
            }
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if row["high"] < max(row["open"], row["close"], row["low"]):
            continue
        if row["low"] > min(row["open"], row["close"], row["high"]):
            continue
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def build_manifest(
    *,
    config: FetchTrainingConfig,
    rows: list[dict[str, Any]],
    requested_start: datetime,
    requested_end: datetime,
    chunks: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    dataset_id = dataset_slug(config.symbol, config.interval, f"{config.days}d")
    empty_chunks = [chunk for chunk in chunks if chunk.get("status") == "ok" and int(chunk.get("bars") or 0) == 0]
    nonempty_chunks = [chunk for chunk in chunks if chunk.get("status") == "ok" and int(chunk.get("bars") or 0) > 0]
    status = "partial" if errors else ("limited" if empty_chunks and nonempty_chunks else "ok")
    return {
        "dataset_id": dataset_id,
        "symbol": config.symbol,
        "interval": config.interval,
        "period": f"{config.days}d",
        "source": "schwab",
        "extended_hours": config.extended_hours,
        "status": status,
        "bars": len(rows),
        "start_time": rows[0]["timestamp"],
        "end_time": rows[-1]["timestamp"],
        "requested_start": requested_start.isoformat(),
        "requested_end": requested_end.isoformat(),
        "output_path": str(config.output_path),
        "manifest_path": str(config.manifest_path),
        "chunk_days": config.chunk_days,
        "chunks_total": len(chunks),
        "chunks_ok": sum(1 for chunk in chunks if chunk["status"] == "ok"),
        "chunks_error": len(errors),
        "chunks_empty": len(empty_chunks),
        "first_nonempty_chunk": nonempty_chunks[0] if nonempty_chunks else None,
        "last_nonempty_chunk": nonempty_chunks[-1] if nonempty_chunks else None,
        "chunks": chunks,
        "generated_at": datetime.now(UTC).isoformat(),
    }


def chunk_cache_path(
    cache_dir: Path,
    *,
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
) -> Path:
    token = safe_cache_token(symbol)
    start_token = start.strftime("%Y%m%dT%H%M%SZ")
    end_token = end.strftime("%Y%m%dT%H%M%SZ")
    return cache_dir / f"schwab_{token}_{interval}_{start_token}_{end_token}.json"


def dataset_slug(symbol: str, interval: str, period: str) -> str:
    raw = f"{symbol}_{interval}_{period}".lower()
    safe = "".join(char if char.isalnum() else "_" for char in raw)
    return "_".join(part for part in safe.split("_") if part)


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(0.0, value)


def friendly_fetch_error(exc: Exception) -> str:
    message = str(exc)
    lower = message.lower()
    if "invalid_grant" in lower or "refresh token is invalid" in lower:
        return (
            "Schwab OAuth refresh failed: refresh token is invalid, expired, or revoked. "
            "Regenerate SCHWAB_TOKEN_PATH with schwab-generate-token.py, then rerun; "
            "completed chunk caches will be reused."
        )
    if "missing required environment variable" in lower:
        return (
            f"{message}. Set SCHWAB_APP_KEY, SCHWAB_APP_SECRET, and SCHWAB_TOKEN_PATH "
            "in the environment, .env, or ~/.zshrc."
        )
    return message
