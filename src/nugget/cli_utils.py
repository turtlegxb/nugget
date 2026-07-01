from __future__ import annotations

import os
import subprocess
from pathlib import Path

try:
    from dotenv import load_dotenv as python_dotenv_load
except ModuleNotFoundError:
    python_dotenv_load = None


SHELL_ENV_NAMES = (
    "NUGGET_SYMBOL",
    "NUGGET_YFINANCE_SYMBOL",
    "NUGGET_HISTORY_PROVIDER",
    "NUGGET_FALLBACK_HISTORY_PROVIDER",
    "NUGGET_YFINANCE_PERIOD",
    "NUGGET_INTERVAL",
    "NUGGET_EXTENDED_HOURS",
    "NUGGET_CACHE_DIR",
    "NUGGET_OUTPUT_DIR",
    "NUGGET_SESSION",
    "NUGGET_OPENING_RANGE_MINUTES",
    "NUGGET_NO_NEW_ENTRY_AFTER_ET",
    "NUGGET_ACCOUNT_EQUITY",
    "NUGGET_RISK_PER_TRADE_PCT",
    "NUGGET_MAX_CONTRACTS",
    "NUGGET_MIN_STOP_POINTS",
    "NUGGET_MAX_STOP_POINTS",
    "NUGGET_ATR_STOP_MULTIPLIER",
    "NUGGET_TARGET_R",
    "SCHWAB_APP_KEY",
    "SCHWAB_APP_SECRET",
    "SCHWAB_TOKEN_PATH",
    "SCHWAB_REQUEST_SLEEP_SECONDS",
    "SCHWAB_MAX_RETRIES",
    "SCHWAB_BACKOFF_SECONDS",
    "DISCORD_WEBHOOK_URL",
)


def load_env(
    *,
    shell_env_path: Path | None = None,
    shell_env_names: tuple[str, ...] = SHELL_ENV_NAMES,
) -> None:
    if python_dotenv_load is not None:
        python_dotenv_load(override=False)
    else:
        load_plain_dotenv(Path.cwd() / ".env")
    missing = tuple(name for name in shell_env_names if not os.getenv(name))
    if missing:
        load_zshrc_env_vars(missing, path=shell_env_path)


def load_plain_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}

    loaded = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = strip_env_value(value.strip())
        if is_safe_env_name(name) and not os.getenv(name):
            os.environ[name] = value
            loaded[name] = value
    return loaded


def strip_env_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_zshrc_env_vars(
    names: tuple[str, ...],
    *,
    path: Path | None = None,
    timeout_seconds: float = 5.0,
) -> dict[str, str]:
    zshrc_path = (path or Path.home() / ".zshrc").expanduser()
    names = tuple(name for name in names if is_safe_env_name(name))
    if not names or not zshrc_path.exists():
        return {}

    keys = " ".join(names)
    script = (
        f"source {shell_quote(str(zshrc_path))} >/dev/null 2>&1 || true\n"
        f"keys=({keys})\n"
        "for key in $keys; do\n"
        "  if (( ${+parameters[$key]} )); then\n"
        "    value=${(P)key}\n"
        "    if [[ -n \"$value\" ]]; then\n"
        "      printf '%s\\0%s\\0' \"$key\" \"$value\"\n"
        "    fi\n"
        "  fi\n"
        "done\n"
    )
    try:
        result = subprocess.run(
            ["/bin/zsh", "-lc", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}

    values = parse_null_delimited_env(result.stdout)
    loaded = {}
    for name, value in values.items():
        if name in names and value and not os.getenv(name):
            os.environ[name] = value
            loaded[name] = value
    return loaded


def parse_null_delimited_env(raw: bytes) -> dict[str, str]:
    parts = raw.split(b"\0")
    values = {}
    for index in range(0, len(parts) - 1, 2):
        if not parts[index]:
            continue
        try:
            name = parts[index].decode("utf-8")
            value = parts[index + 1].decode("utf-8")
        except UnicodeDecodeError:
            continue
        if is_safe_env_name(name):
            values[name] = value
    return values


def is_safe_env_name(name: str) -> bool:
    return bool(name) and all(char.isalnum() or char == "_" for char in name)


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def first_value(*values: object) -> object | None:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value
