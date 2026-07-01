from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nugget.cli_utils import env_float
from nugget.config import DataConfig
from nugget.models import Bar
from nugget.schwab_adapter import RetrySettings, SchwabAdapter


DEFAULT_CACHE_LOCK_TIMEOUT_SECONDS = 90.0
DEFAULT_CACHE_LOCK_STALE_SECONDS = 180.0
DEFAULT_CONCURRENT_REFRESH_REUSE_SECONDS = 60.0


@dataclass(frozen=True)
class HistoryResult:
    symbol: str
    provider: str
    payload: dict[str, Any]
    bars: tuple[Bar, ...]


class SchwabHistoryCache:
    def __init__(self, *, adapter: SchwabAdapter, cache_dir: Path, extended_hours: bool) -> None:
        self._adapter = adapter
        self._cache_dir = cache_dir
        self._extended_hours = extended_hours

    def get_history(self, symbol: str, *, refresh: bool = False) -> dict[str, Any]:
        cache_path = self.cache_path(symbol)
        if not refresh and cache_path.exists():
            cached = read_json(cache_path)
            cached.setdefault("source", "schwab")
            return cached

        try:
            with cache_refresh_lock(cache_path):
                cached = reusable_cache_after_lock(cache_path, refresh=refresh)
                if cached is not None:
                    cached.setdefault("source", "schwab")
                    return cached

                payload = self._adapter.get_five_minute_history(symbol, extended_hours=self._extended_hours)
                wrapper = {
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "symbol": symbol.upper(),
                    "source": "schwab",
                    "extended_hours": self._extended_hours,
                    "payload": payload,
                }
                write_json(cache_path, wrapper)
                return wrapper
        except TimeoutError:
            cached = stale_cache_after_lock_timeout(cache_path)
            if cached is not None:
                cached.setdefault("source", "schwab")
                return cached
            raise

    def cache_path(self, symbol: str) -> Path:
        session = "ext" if self._extended_hours else "rth"
        safe_symbol = safe_cache_token(symbol)
        return self._cache_dir / f"schwab_5m_{safe_symbol}_{session}.json"


class YFinanceHistoryCache:
    def __init__(
        self,
        *,
        cache_dir: Path,
        period: str,
        interval: str,
        max_retries: int = 2,
        retry_sleep_seconds: float = 1.0,
    ) -> None:
        self._cache_dir = cache_dir
        self._period = period
        self._interval = interval
        self._max_retries = max_retries
        self._retry_sleep_seconds = retry_sleep_seconds

    def get_history(self, symbol: str, *, refresh: bool = False) -> dict[str, Any]:
        cache_path = self.cache_path(symbol)
        if not refresh and cache_path.exists():
            cached = read_json(cache_path)
            if payload_has_candles(cached) or not payload_has_error(cached):
                return cached
            refresh = True

        try:
            with cache_refresh_lock(cache_path):
                cached = reusable_cache_after_lock(cache_path, refresh=refresh)
                if cached is not None:
                    return cached

                payload: dict[str, Any] = {"symbol": symbol.upper(), "empty": True, "candles": []}
                for attempt in range(self._max_retries + 1):
                    try:
                        payload = fetch_yfinance_history(symbol, period=self._period, interval=self._interval)
                    except Exception as exc:
                        payload = {
                            "symbol": symbol.upper(),
                            "empty": True,
                            "candles": [],
                            "error": "yfinance_fetch_failed",
                            "error_detail": str(exc)[:300],
                        }
                    if payload_has_candles(payload):
                        break
                    if attempt < self._max_retries:
                        time.sleep(self._retry_sleep_seconds * (attempt + 1))

                if not payload_has_candles(payload) and cache_path.exists():
                    cached = read_json(cache_path)
                    if payload_has_candles(cached):
                        cached["stale_due_to_empty_refresh"] = True
                        if payload.get("error"):
                            cached["stale_refresh_error"] = payload.get("error")
                            cached["stale_refresh_error_detail"] = payload.get("error_detail")
                        return cached

                wrapper = {
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "symbol": symbol.upper(),
                    "source": "yfinance",
                    "period": self._period,
                    "interval": self._interval,
                    "payload": payload,
                }
                write_json(cache_path, wrapper)
                return wrapper
        except TimeoutError:
            cached = stale_cache_after_lock_timeout(cache_path)
            if cached is not None:
                return cached
            raise

    def cache_path(self, symbol: str) -> Path:
        return self._cache_dir / f"yfinance_{self._interval}_{self._period}_{safe_cache_token(symbol)}.json"


def load_history(config: DataConfig, *, refresh: bool = False) -> HistoryResult:
    primary_payload = fetch_provider_history(config, config.history_provider, refresh=refresh)
    payload = primary_payload
    if (
        not payload_has_candles(payload)
        and config.fallback_history_provider != "none"
        and config.fallback_history_provider != config.history_provider
    ):
        fallback_payload = fetch_provider_history(config, config.fallback_history_provider, refresh=refresh)
        fallback_payload["fallback_from"] = config.history_provider
        fallback_payload["fallback_reason"] = payload.get("error") or "primary_returned_no_candles"
        if payload.get("error_detail"):
            fallback_payload["primary_error_detail"] = payload["error_detail"]
        payload = fallback_payload

    bars = tuple(candles_to_bars(extract_candles(payload)))
    return HistoryResult(
        symbol=str(payload.get("symbol") or config.symbol),
        provider=str(payload.get("source") or config.history_provider),
        payload=payload,
        bars=bars,
    )


def fetch_provider_history(config: DataConfig, provider: str, *, refresh: bool) -> dict[str, Any]:
    provider = provider.lower()
    if provider == "schwab":
        try:
            cache = SchwabHistoryCache(
                adapter=build_schwab_adapter(),
                cache_dir=config.cache_dir,
                extended_hours=config.extended_hours,
            )
            return cache.get_history(config.symbol, refresh=refresh)
        except Exception as exc:
            return {
                "symbol": config.symbol.upper(),
                "source": "schwab",
                "payload": {"candles": []},
                "error": "schwab_fetch_failed",
                "error_detail": str(exc)[:300],
            }
    if provider == "yfinance":
        cache = YFinanceHistoryCache(
            cache_dir=config.cache_dir,
            period=config.yfinance_period,
            interval=config.interval,
        )
        return cache.get_history(config.yfinance_symbol, refresh=refresh)
    raise ValueError(f"Unsupported history provider: {provider}")


def build_schwab_adapter() -> SchwabAdapter:
    app_key = first_env("SCHWAB_APP_KEY", "SCHWAB_API_KEY", "SCHWAB_CLIENT_ID")
    app_secret = first_env("SCHWAB_APP_SECRET", "SCHWAB_CLIENT_SECRET")
    token_path = first_env("SCHWAB_TOKEN_PATH", "SCHWAB_TOKEN_FILE")
    missing = [
        label
        for label, value in (
            ("SCHWAB_APP_KEY/SCHWAB_API_KEY", app_key),
            ("SCHWAB_APP_SECRET/SCHWAB_CLIENT_SECRET", app_secret),
            ("SCHWAB_TOKEN_PATH/SCHWAB_TOKEN_FILE", token_path),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"Missing required Schwab configuration: {', '.join(missing)}")
    return SchwabAdapter(
        app_key=str(app_key),
        app_secret=str(app_secret),
        token_path=Path(str(token_path)).expanduser().resolve(),
        retry_settings=RetrySettings(
            request_sleep_seconds=env_float("SCHWAB_REQUEST_SLEEP_SECONDS", 0.5),
            max_retries=max(0, int(env_float("SCHWAB_MAX_RETRIES", 3))),
            backoff_seconds=env_float("SCHWAB_BACKOFF_SECONDS", 2.0),
        ),
    )


def first_env(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def fetch_yfinance_history(symbol: str, *, period: str, interval: str) -> dict[str, Any]:
    import pandas as pd
    import yfinance as yf

    frame = yf.download(
        symbol,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if frame is None or frame.empty:
        return {"symbol": symbol.upper(), "empty": True, "candles": [], "source": "yfinance"}

    frame = normalize_yfinance_frame(frame, symbol)
    candles = []
    for index, row in frame.iterrows():
        timestamp = pd.Timestamp(index)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        timestamp = timestamp.tz_convert("UTC")
        try:
            candles.append(
                {
                    "datetime": int(timestamp.timestamp() * 1000),
                    "open": float(row["Open"]),
                    "high": float(row["High"]),
                    "low": float(row["Low"]),
                    "close": float(row["Close"]),
                    "volume": int(row.get("Volume") or 0),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue

    return {
        "symbol": symbol.upper(),
        "empty": not candles,
        "candles": candles,
        "source": "yfinance",
    }


def normalize_yfinance_frame(frame: Any, symbol: str) -> Any:
    try:
        import pandas as pd
    except Exception:
        return frame

    if isinstance(frame.columns, pd.MultiIndex):
        ticker = symbol.upper()
        if ticker in frame.columns.get_level_values(-1):
            frame = frame.xs(ticker, axis=1, level=-1)
        elif ticker in frame.columns.get_level_values(0):
            frame = frame.xs(ticker, axis=1, level=0)
        elif len(frame.columns.levels) > 1:
            frame.columns = frame.columns.get_level_values(0)
    return frame


def extract_candles(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_payload = payload.get("payload", payload)
    candles = raw_payload.get("candles") if isinstance(raw_payload, dict) else None
    return candles if isinstance(candles, list) else []


def candles_to_bars(candles: list[dict[str, Any]]) -> list[Bar]:
    bars = []
    for candle in candles:
        try:
            timestamp_ms = int(float(candle["datetime"]))
            bars.append(
                Bar(
                    timestamp=datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC),
                    open=float(candle["open"]),
                    high=float(candle["high"]),
                    low=float(candle["low"]),
                    close=float(candle["close"]),
                    volume=int(float(candle.get("volume") or 0)),
                )
            )
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return sorted(bars, key=lambda bar: bar.timestamp)


def payload_has_candles(payload: dict[str, Any]) -> bool:
    return bool(extract_candles(payload))


def payload_has_error(payload: dict[str, Any]) -> bool:
    raw_payload = payload.get("payload", payload)
    if payload.get("error") or payload.get("error_detail"):
        return True
    if isinstance(raw_payload, dict):
        return bool(raw_payload.get("error") or raw_payload.get("error_detail"))
    return False


def history_summary(result: HistoryResult) -> dict[str, Any]:
    first = result.bars[0].timestamp.isoformat() if result.bars else None
    last = result.bars[-1].timestamp.isoformat() if result.bars else None
    raw_payload = result.payload.get("payload")
    nested_error = raw_payload.get("error") if isinstance(raw_payload, dict) else None
    nested_error_detail = raw_payload.get("error_detail") if isinstance(raw_payload, dict) else None
    return {
        "symbol": result.symbol,
        "provider": result.provider,
        "candles": len(result.bars),
        "first": first,
        "last": last,
        "fallback_from": result.payload.get("fallback_from"),
        "fallback_reason": result.payload.get("fallback_reason"),
        "error": result.payload.get("error") or nested_error,
        "error_detail": result.payload.get("error_detail") or nested_error_detail,
        "primary_error_detail": result.payload.get("primary_error_detail"),
    }


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def reusable_cache_after_lock(path: Path, *, refresh: bool) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if not refresh:
        return read_json(path)
    max_age_seconds = env_float(
        "NUGGET_HISTORY_CACHE_CONCURRENT_REFRESH_REUSE_SECONDS",
        DEFAULT_CONCURRENT_REFRESH_REUSE_SECONDS,
    )
    if cache_age_seconds(path) <= max_age_seconds:
        cached = read_json(path)
        cached["reused_after_concurrent_refresh"] = True
        return cached
    return None


def stale_cache_after_lock_timeout(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    cached = read_json(path)
    cached["stale_due_to_cache_lock_timeout"] = True
    return cached


def cache_age_seconds(path: Path) -> float:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return float("inf")


@contextmanager
def cache_refresh_lock(path: Path):
    lock_dir = path.with_name(f".{path.name}.lock")
    timeout_seconds = env_float("NUGGET_HISTORY_CACHE_LOCK_TIMEOUT_SECONDS", DEFAULT_CACHE_LOCK_TIMEOUT_SECONDS)
    stale_seconds = env_float("NUGGET_HISTORY_CACHE_LOCK_STALE_SECONDS", DEFAULT_CACHE_LOCK_STALE_SECONDS)
    start = time.monotonic()
    acquired = False
    while not acquired:
        try:
            lock_dir.mkdir(parents=True)
            acquired = True
            (lock_dir / "pid").write_text(str(os.getpid()), encoding="utf-8")
        except FileExistsError:
            if cache_lock_is_stale(lock_dir, stale_seconds=stale_seconds):
                shutil.rmtree(lock_dir, ignore_errors=True)
                continue
            if time.monotonic() - start >= timeout_seconds:
                raise TimeoutError(f"Timed out waiting for history cache lock: {lock_dir}")
            time.sleep(0.2)
    try:
        yield
    finally:
        if acquired:
            shutil.rmtree(lock_dir, ignore_errors=True)


def cache_lock_is_stale(lock_dir: Path, *, stale_seconds: float) -> bool:
    try:
        return time.time() - lock_dir.stat().st_mtime > stale_seconds
    except OSError:
        return False


def safe_cache_token(value: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in value.upper()).strip("_") or "SYMBOL"
