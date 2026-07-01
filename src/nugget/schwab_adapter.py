from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class RetrySettings:
    request_sleep_seconds: float = 0.5
    max_retries: int = 3
    backoff_seconds: float = 2.0


class SchwabAdapter:
    def __init__(
        self,
        *,
        app_key: str,
        app_secret: str,
        token_path: Path,
        retry_settings: RetrySettings,
    ) -> None:
        from schwab.auth import client_from_token_file

        self._client = client_from_token_file(
            str(token_path),
            app_key,
            app_secret,
            enforce_enums=True,
        )
        self._retry = retry_settings

    def get_quotes(self, symbols: tuple[str, ...]) -> dict[str, Any]:
        response = self._request(lambda: self._client.get_quotes(symbols), "quotes")
        data = response.json()
        return data if isinstance(data, dict) else {}

    def get_five_minute_history(self, symbol: str, *, extended_hours: bool) -> dict[str, Any]:
        response = self._request(
            lambda: self._client.get_price_history_every_five_minutes(
                symbol,
                need_extended_hours_data=extended_hours,
            ),
            f"five_minute_history:{symbol}",
        )
        data = response.json()
        return data if isinstance(data, dict) else {}

    def get_one_minute_history(
        self,
        symbol: str,
        *,
        start_datetime: datetime,
        end_datetime: datetime,
        extended_hours: bool,
    ) -> dict[str, Any]:
        response = self._request(
            lambda: self._client.get_price_history_every_minute(
                symbol,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                need_extended_hours_data=extended_hours,
            ),
            f"one_minute_history:{symbol}:{start_datetime.isoformat()}:{end_datetime.isoformat()}",
        )
        data = response.json()
        return data if isinstance(data, dict) else {}

    def _request(self, call: Callable[[], Any], label: str) -> Any:
        last_response: Any | None = None
        for attempt in range(self._retry.max_retries + 1):
            response = call()
            last_response = response
            if response.status_code not in {429, 500, 502, 503, 504}:
                response.raise_for_status()
                self._sleep_between_requests()
                return response

            if attempt >= self._retry.max_retries:
                break

            retry_after = retry_after_seconds(response)
            sleep_seconds = retry_after or self._retry.backoff_seconds * (2**attempt)
            time.sleep(sleep_seconds)

        if last_response is None:
            raise RuntimeError(f"Schwab request failed before response: {label}")
        last_response.raise_for_status()
        return last_response

    def _sleep_between_requests(self) -> None:
        if self._retry.request_sleep_seconds > 0:
            time.sleep(self._retry.request_sleep_seconds)


def retry_after_seconds(response: Any) -> float | None:
    raw_value = response.headers.get("retry-after")
    if not raw_value:
        return None
    try:
        return max(0.0, float(raw_value))
    except ValueError:
        return None
