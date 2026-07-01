from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.market_data import normalize_yfinance_frame  # noqa: E402


DEFAULT_OUT = ROOT_DIR / "data/training/tqqq_1m_yfinance_60d.csv"
DEFAULT_MANIFEST = ROOT_DIR / "data/training/tqqq_1m_yfinance_60d_manifest.json"
CSV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch TQQQ 1m candles from yfinance for research samples.")
    parser.add_argument("--symbol", default="TQQQ")
    parser.add_argument("--period", default="60d")
    parser.add_argument("--start", default="", help="Optional UTC start date/datetime. Overrides --period when supplied.")
    parser.add_argument("--end", default="", help="Optional UTC end date/datetime. Defaults to now with --start.")
    parser.add_argument("--interval", default="1m")
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--prepost", action="store_true", help="Include pre-market and after-hours bars.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)

    start = parse_datetime(args.start) if args.start else None
    end = parse_datetime(args.end) if args.end else None
    rows, chunk_reports = fetch_chunked_yfinance_rows(
        args.symbol,
        period=args.period,
        interval=args.interval,
        chunk_days=args.chunk_days,
        start=start,
        end=end,
        prepost=args.prepost,
    )
    if not rows:
        raise RuntimeError(f"No {args.symbol} {args.interval} bars returned by yfinance for period={args.period}")

    write_csv(args.out, rows)
    manifest = {
        "dataset_id": dataset_slug(args.symbol, args.interval, args.period, "yfinance"),
        "symbol": args.symbol.upper(),
        "source": "yfinance",
        "interval": args.interval,
        "period": args.period,
        "start": start.isoformat() if start else "",
        "end": end.isoformat() if end else "",
        "prepost": args.prepost,
        "chunk_days": args.chunk_days,
        "bars": len(rows),
        "start_time": rows[0]["timestamp"],
        "end_time": rows[-1]["timestamp"],
        "chunks": chunk_reports,
        "chunks_total": len(chunk_reports),
        "chunks_nonempty": sum(1 for chunk in chunk_reports if int(chunk.get("bars") or 0) > 0),
        "output_path": str(args.out),
        "manifest_path": str(args.manifest),
        "generated_at": datetime.now(UTC).isoformat(),
    }
    write_json(args.manifest, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def fetch_chunked_yfinance_rows(
    symbol: str,
    *,
    period: str,
    interval: str,
    chunk_days: int,
    start: datetime | None = None,
    end: datetime | None = None,
    prepost: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import yfinance as yf

    if chunk_days <= 0:
        raise ValueError("chunk-days must be positive")
    if end is None:
        end = datetime.now(UTC)
    if start is None:
        requested_days = parse_days(period)
        start = end - timedelta(days=requested_days)
    cursor = start
    rows_by_timestamp: dict[str, dict[str, Any]] = {}
    chunk_reports: list[dict[str, Any]] = []
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=chunk_days), end)
        report: dict[str, Any] = {
            "start": cursor.isoformat(),
            "end": chunk_end.isoformat(),
            "status": "ok",
            "bars": 0,
        }
        try:
            frame = yf.download(
                symbol,
                start=cursor,
                end=chunk_end,
                interval=interval,
                progress=False,
                auto_adjust=False,
                threads=False,
                prepost=prepost,
            )
            chunk_rows = normalize_yfinance_rows(frame, symbol)
            for row in chunk_rows:
                rows_by_timestamp[str(row["timestamp"])] = row
            report["bars"] = len(chunk_rows)
        except Exception as exc:  # noqa: BLE001 - manifest should keep provider failure details.
            report["status"] = "error"
            report["error"] = str(exc)[:500]
        chunk_reports.append(report)
        cursor = chunk_end
    return sorted(rows_by_timestamp.values(), key=lambda row: str(row["timestamp"])), chunk_reports


def normalize_yfinance_rows(frame: Any, symbol: str) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    frame = normalize_yfinance_frame(frame, symbol)
    rows = []
    for index, row in frame.iterrows():
        timestamp = pd.Timestamp(index)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        timestamp = timestamp.tz_convert("UTC")
        try:
            normalized = {
                "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": int(float(row.get("Volume") or 0)),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if valid_ohlc(normalized):
            rows.append(normalized)
    return rows


def normalize_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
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
        if not valid_ohlc(row):
            continue
        rows.append(row)
    return sorted(rows, key=lambda row: str(row["timestamp"]))


def parse_days(period: str) -> int:
    value = period.strip().lower()
    if value.endswith("d"):
        return int(value[:-1])
    if value.endswith("mo"):
        return int(value[:-2]) * 30
    if value.endswith("y"):
        return int(value[:-1]) * 365
    raise ValueError(f"Unsupported period format: {period!r}")


def parse_datetime(raw: str) -> datetime:
    value = raw.strip()
    if not value:
        raise ValueError("datetime value cannot be empty")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def valid_ohlc(row: dict[str, Any]) -> bool:
    high = float(row["high"])
    low = float(row["low"])
    return high >= max(float(row["open"]), float(row["close"]), low) and low <= min(
        float(row["open"]),
        float(row["close"]),
        high,
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{datetime.now(UTC).timestamp():.0f}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def dataset_slug(symbol: str, interval: str, period: str, source: str) -> str:
    raw = f"{symbol}_{interval}_{period}_{source}".lower()
    safe = "".join(char if char.isalnum() else "_" for char in raw)
    return "_".join(part for part in safe.split("_") if part)


if __name__ == "__main__":
    raise SystemExit(main())
