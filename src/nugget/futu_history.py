from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from nugget.training_data import CSV_COLUMNS, write_csv


NY_TZ = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class FutuHistoryConfig:
    code: str = "US.TQQQ"
    days: int = 730
    start: date | None = None
    end: date | None = None
    ktype: str = "K_1M"
    autype: str = "NONE"
    session: str = "ALL"
    extended_time: bool = True
    market_start_minute: int | None = 4 * 60
    market_end_minute: int | None = 20 * 60
    chunk_days: int = 5
    request_sleep_seconds: float = 0.25
    max_count: int = 1000
    host: str = "127.0.0.1"
    port: int = 11111
    output_path: Path = Path("data/training/tqqq_1m_730d_futu.csv")
    source_map_path: Path = Path("data/training/tqqq_1m_730d_futu_sources.csv")
    manifest_path: Path = Path("data/training/tqqq_1m_730d_futu_manifest.json")
    cache_dir: Path = Path("data/cache/futu_history_chunks")
    force: bool = False
    rebuild_output: bool = False
    allow_partial: bool = False
    max_chunks: int | None = None


def fetch_futu_history(config: FutuHistoryConfig) -> dict[str, Any]:
    if config.days <= 0:
        raise ValueError("days must be positive")
    if config.chunk_days <= 0:
        raise ValueError("chunk_days must be positive")
    if config.max_count <= 0:
        raise ValueError("max_count must be positive")
    if config.output_path.exists() and config.manifest_path.exists() and not config.force and not config.rebuild_output:
        return read_json(config.manifest_path)

    futu = import_futu()
    end = config.end or date.today()
    start = config.start or (end - timedelta(days=config.days))
    if start > end:
        raise ValueError("start must be before or equal to end")
    chunks = list(iter_date_chunks(start, end, config.chunk_days))
    if config.max_chunks is not None:
        chunks = chunks[: max(0, config.max_chunks)]

    quote_ctx = futu.OpenQuoteContext(host=config.host, port=int(config.port))
    rows_by_timestamp: dict[str, dict[str, Any]] = {}
    source_by_timestamp: dict[str, dict[str, str]] = {}
    chunk_reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        for index, (chunk_start, chunk_end) in enumerate(chunks, start=1):
            print(
                f"fetching Futu chunk {index}/{len(chunks)} {config.code} "
                f"{chunk_start.isoformat()} -> {chunk_end.isoformat()}",
                file=sys.stderr,
                flush=True,
            )
            cache_path = chunk_cache_path(config, chunk_start, chunk_end)
            report: dict[str, Any] = {
                "index": index,
                "status": "ok",
                "start": chunk_start.isoformat(),
                "end": chunk_end.isoformat(),
                "bars": 0,
                "pages": 0,
                "cache_path": str(cache_path),
            }
            try:
                if cache_path.exists() and not config.force:
                    wrapper = read_json(cache_path)
                    raw_rows = list(wrapper.get("rows") or [])
                    source = "cache"
                    report["pages"] = int(wrapper.get("pages") or 0)
                else:
                    raw_rows, pages = request_history_rows(
                        futu=futu,
                        quote_ctx=quote_ctx,
                        config=config,
                        start=chunk_start,
                        end=chunk_end,
                    )
                    wrapper = {
                        "fetched_at_utc": datetime.now(UTC).isoformat(),
                        "source": "futu_history_kline",
                        "code": config.code,
                        "ktype": config.ktype,
                        "autype": config.autype,
                        "session": config.session,
                        "extended_time": config.extended_time,
                        "market_start_minute": config.market_start_minute,
                        "market_end_minute": config.market_end_minute,
                        "chunk_start": chunk_start.isoformat(),
                        "chunk_end": chunk_end.isoformat(),
                        "pages": pages,
                        "rows": raw_rows,
                    }
                    write_json(cache_path, wrapper)
                    source = "futu"
                    report["pages"] = pages
                rows = normalize_futu_klines(
                    raw_rows,
                    code=config.code,
                    market_start_minute=config.market_start_minute,
                    market_end_minute=config.market_end_minute,
                )
                for row in rows:
                    timestamp = str(row["timestamp"])
                    rows_by_timestamp[timestamp] = {key: row[key] for key in CSV_COLUMNS}
                    source_by_timestamp[timestamp] = {
                        "timestamp": timestamp,
                        "source": "futu_history_1m",
                        "source_symbol": config.code,
                        "source_path": str(config.output_path),
                    }
                report["source"] = source
                report["bars"] = len(rows)
                chunk_reports.append(report)
                print(
                    f"Futu chunk {index}/{len(chunks)} ok source={source} bars={len(rows)} pages={report['pages']}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - chunk-level failures belong in the manifest.
                report["status"] = "error"
                report["error"] = sanitize_error(exc)
                errors.append(report)
                chunk_reports.append(report)
                if not config.allow_partial:
                    raise RuntimeError(f"Failed fetching Futu chunk {index}/{len(chunks)}: {report['error']}") from exc
            if config.request_sleep_seconds > 0 and index < len(chunks):
                time.sleep(config.request_sleep_seconds)
    finally:
        close = getattr(quote_ctx, "close", None)
        if callable(close):
            close()

    rows = sorted(rows_by_timestamp.values(), key=lambda row: str(row["timestamp"]))
    if not rows:
        raise RuntimeError("Futu returned no 1m history rows for the configured request.")
    write_csv(config.output_path, rows)
    write_source_map(config.source_map_path, [source_by_timestamp[str(row["timestamp"])] for row in rows])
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


def request_history_rows(
    *,
    futu: Any,
    quote_ctx: Any,
    config: FutuHistoryConfig,
    start: date,
    end: date,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    page_req_key = None
    pages = 0
    while True:
        kwargs = {
            "code": config.code,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "ktype": enum_value(futu.KLType, config.ktype),
            "autype": enum_value(futu.AuType, config.autype),
            "max_count": int(config.max_count),
            "page_req_key": page_req_key,
            "extended_time": bool(config.extended_time),
            "session": enum_value(futu.Session, config.session),
        }
        result = quote_ctx.request_history_kline(**kwargs)
        if not isinstance(result, tuple) or len(result) < 2:
            raise RuntimeError(f"Unexpected Futu history response: {result!r}")
        ret, data = result[0], result[1]
        page_req_key = result[2] if len(result) >= 3 else None
        if ret != futu.RET_OK:
            raise RuntimeError(str(data))
        if hasattr(data, "to_dict"):
            chunk_rows = data.to_dict("records")
        else:
            chunk_rows = list(data or [])
        rows.extend(dict(row) for row in chunk_rows)
        pages += 1
        if page_req_key is None:
            break
    return rows, pages


def normalize_futu_klines(
    rows: Iterable[dict[str, Any]],
    *,
    code: str,
    market_start_minute: int | None = 4 * 60,
    market_end_minute: int | None = 20 * 60,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        try:
            market_time = parse_futu_market_time(str(item.get("time_key", "")))
            minute = market_time.hour * 60 + market_time.minute
            if market_start_minute is not None and minute < int(market_start_minute):
                continue
            if market_end_minute is not None and minute > int(market_end_minute):
                continue
            timestamp = market_time.astimezone(UTC)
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
        if item.get("code") and str(item.get("code")) != code:
            continue
        if row["high"] < max(row["open"], row["close"], row["low"]):
            continue
        if row["low"] > min(row["open"], row["close"], row["high"]):
            continue
        out.append(row)
    return out


def parse_futu_market_time(value: str) -> datetime:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"invalid Futu time_key: {value}")
    if ts.tzinfo is None:
        return ts.to_pydatetime().replace(tzinfo=NY_TZ)
    return ts.to_pydatetime().astimezone(NY_TZ)


def iter_date_chunks(start: date, end: date, chunk_days: int) -> list[tuple[date, date]]:
    chunks = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def build_manifest(
    *,
    config: FutuHistoryConfig,
    rows: list[dict[str, Any]],
    requested_start: date,
    requested_end: date,
    chunks: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> dict[str, Any]:
    empty_chunks = [chunk for chunk in chunks if chunk.get("status") == "ok" and int(chunk.get("bars") or 0) == 0]
    nonempty_chunks = [chunk for chunk in chunks if chunk.get("status") == "ok" and int(chunk.get("bars") or 0) > 0]
    status = "partial" if errors else ("limited" if empty_chunks and nonempty_chunks else "ok")
    return {
        "dataset_id": dataset_slug(config.code, config.ktype, f"{config.days}d", "futu"),
        "source": "futu_history_kline",
        "code": config.code,
        "ktype": config.ktype,
        "autype": config.autype,
        "session": config.session,
        "extended_time": config.extended_time,
        "market_start_minute": config.market_start_minute,
        "market_end_minute": config.market_end_minute,
        "period": f"{config.days}d",
        "status": status,
        "bars": len(rows),
        "start_time": rows[0]["timestamp"],
        "end_time": rows[-1]["timestamp"],
        "requested_start": requested_start.isoformat(),
        "requested_end": requested_end.isoformat(),
        "host": config.host,
        "port": int(config.port),
        "output_path": str(config.output_path),
        "source_map_path": str(config.source_map_path),
        "manifest_path": str(config.manifest_path),
        "cache_dir": str(config.cache_dir),
        "chunk_days": int(config.chunk_days),
        "chunks_total": len(chunks),
        "chunks_ok": sum(1 for chunk in chunks if chunk.get("status") == "ok"),
        "chunks_error": len(errors),
        "chunks_empty": len(empty_chunks),
        "first_nonempty_chunk": nonempty_chunks[0] if nonempty_chunks else None,
        "last_nonempty_chunk": nonempty_chunks[-1] if nonempty_chunks else None,
        "chunks": chunks,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }


def dataset_slug(code: str, ktype: str, period: str, source: str) -> str:
    raw = f"{code}_{ktype}_{period}_{source}".lower()
    safe = "".join(char if char.isalnum() else "_" for char in raw)
    return "_".join(part for part in safe.split("_") if part)


def chunk_cache_path(config: FutuHistoryConfig, start: date, end: date) -> Path:
    code = safe_token(config.code)
    return config.cache_dir / (
        f"futu_{code}_{config.ktype.lower()}_{config.autype.lower()}_{config.session.lower()}_"
        f"{start.strftime('%Y%m%d')}_{end.strftime('%Y%m%d')}.json"
    )


def safe_token(value: str) -> str:
    safe = "".join(char.lower() if char.isalnum() else "_" for char in value)
    return "_".join(part for part in safe.split("_") if part)


def enum_value(enum: Any, raw: str) -> Any:
    token = str(raw).upper()
    if token in {"NONE", "N/A", "NA"} and hasattr(enum, "NONE"):
        return getattr(enum, "NONE")
    if hasattr(enum, token):
        return getattr(enum, token)
    return raw


def write_source_map(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["timestamp", "source", "source_symbol", "source_path"])
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sanitize_error(exc: Exception) -> str:
    return str(exc).replace("\n", " ")[:500]


def import_futu() -> Any:
    try:
        import futu
    except ImportError as exc:
        raise RuntimeError("futu-api is required. Install futu-api and make sure OpenD is running.") from exc
    return futu
