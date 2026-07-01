from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from nugget.cli_utils import env_bool, env_float, env_int, first_value, load_env
from nugget.models import MNQ_SPEC


@dataclass(frozen=True)
class DataConfig:
    symbol: str
    yfinance_symbol: str
    history_provider: str
    fallback_history_provider: str
    yfinance_period: str
    interval: str
    extended_hours: bool
    cache_dir: Path
    output_dir: Path


@dataclass(frozen=True)
class StrategyConfig:
    session: str
    opening_range_minutes: int
    no_new_entry_after_et: str
    ema_fast_period: int
    ema_slow_period: int
    atr_period: int
    atr_stop_multiplier: float
    min_stop_points: float
    max_stop_points: float
    target_r: float


@dataclass(frozen=True)
class RiskConfig:
    account_equity: float
    risk_per_trade_pct: float
    max_contracts: int
    tick_size: float
    tick_value: float
    dollar_per_point: float


@dataclass(frozen=True)
class NuggetConfig:
    data: DataConfig
    strategy: StrategyConfig
    risk: RiskConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MNQ intraday trading plan generator.")
    parser.add_argument("--symbol", default=None, help="Broker symbol, e.g. /MNQ.")
    parser.add_argument("--yfinance-symbol", default=None, help="Yahoo Finance symbol, e.g. MNQ=F.")
    parser.add_argument(
        "--history-provider",
        choices=("schwab", "yfinance"),
        default=None,
        help="Primary 5-minute candle provider.",
    )
    parser.add_argument(
        "--fallback-history-provider",
        choices=("none", "yfinance"),
        default=None,
        help="Fallback provider when the primary source has no candles.",
    )
    parser.add_argument("--yfinance-period", default=None, help="yfinance period, e.g. 5d, 30d, 60d.")
    parser.add_argument("--interval", default=None, help="History interval. Default: 5m.")
    parser.add_argument(
        "--extended-hours",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Request extended-hours data when provider supports it.",
    )
    parser.add_argument("--cache-dir", default=None, help="History cache directory.")
    parser.add_argument("--output-dir", default=None, help="Plan output directory.")
    parser.add_argument("--opening-range-minutes", type=int, default=None)
    parser.add_argument("--no-new-entry-after-et", default=None)
    parser.add_argument("--account-equity", type=float, default=None)
    parser.add_argument("--risk-per-trade-pct", type=float, default=None)
    parser.add_argument("--max-contracts", type=int, default=None)
    parser.add_argument("--min-stop-points", type=float, default=None)
    parser.add_argument("--max-stop-points", type=float, default=None)
    parser.add_argument("--atr-stop-multiplier", type=float, default=None)
    parser.add_argument("--target-r", type=float, default=None)
    return parser


def load_config(argv: list[str] | None = None) -> NuggetConfig:
    load_env()
    args = build_parser().parse_args(argv)

    return NuggetConfig(
        data=DataConfig(
            symbol=str(first_value(args.symbol, os.getenv("NUGGET_SYMBOL"), MNQ_SPEC.symbol)),
            yfinance_symbol=str(
                first_value(args.yfinance_symbol, os.getenv("NUGGET_YFINANCE_SYMBOL"), MNQ_SPEC.yfinance_symbol)
            ),
            history_provider=str(
                first_value(args.history_provider, os.getenv("NUGGET_HISTORY_PROVIDER"), "yfinance")
            ).lower(),
            fallback_history_provider=str(
                first_value(args.fallback_history_provider, os.getenv("NUGGET_FALLBACK_HISTORY_PROVIDER"), "yfinance")
            ).lower(),
            yfinance_period=str(first_value(args.yfinance_period, os.getenv("NUGGET_YFINANCE_PERIOD"), "5d")),
            interval=str(first_value(args.interval, os.getenv("NUGGET_INTERVAL"), "5m")),
            extended_hours=(
                args.extended_hours
                if args.extended_hours is not None
                else env_bool("NUGGET_EXTENDED_HOURS", True)
            ),
            cache_dir=expand_path(str(first_value(args.cache_dir, os.getenv("NUGGET_CACHE_DIR"), "data/cache"))),
            output_dir=expand_path(str(first_value(args.output_dir, os.getenv("NUGGET_OUTPUT_DIR"), "data/exports"))),
        ),
        strategy=StrategyConfig(
            session=str(first_value(None, os.getenv("NUGGET_SESSION"), "RTH")).upper(),
            opening_range_minutes=max(
                5,
                int(first_value(args.opening_range_minutes, os.getenv("NUGGET_OPENING_RANGE_MINUTES"), 30)),
            ),
            no_new_entry_after_et=str(
                first_value(args.no_new_entry_after_et, os.getenv("NUGGET_NO_NEW_ENTRY_AFTER_ET"), "15:30")
            ),
            ema_fast_period=env_int("NUGGET_EMA_FAST_PERIOD", 9),
            ema_slow_period=env_int("NUGGET_EMA_SLOW_PERIOD", 21),
            atr_period=env_int("NUGGET_ATR_PERIOD", 14),
            atr_stop_multiplier=float(
                first_value(args.atr_stop_multiplier, os.getenv("NUGGET_ATR_STOP_MULTIPLIER"), 1.2)
            ),
            min_stop_points=float(first_value(args.min_stop_points, os.getenv("NUGGET_MIN_STOP_POINTS"), 12.0)),
            max_stop_points=float(first_value(args.max_stop_points, os.getenv("NUGGET_MAX_STOP_POINTS"), 45.0)),
            target_r=float(first_value(args.target_r, os.getenv("NUGGET_TARGET_R"), 1.5)),
        ),
        risk=RiskConfig(
            account_equity=float(first_value(args.account_equity, os.getenv("NUGGET_ACCOUNT_EQUITY"), 100_000.0)),
            risk_per_trade_pct=float(first_value(args.risk_per_trade_pct, os.getenv("NUGGET_RISK_PER_TRADE_PCT"), 0.0025)),
            max_contracts=max(0, int(first_value(args.max_contracts, os.getenv("NUGGET_MAX_CONTRACTS"), 4))),
            tick_size=env_float("NUGGET_TICK_SIZE", MNQ_SPEC.tick_size),
            tick_value=env_float("NUGGET_TICK_VALUE", MNQ_SPEC.tick_value),
            dollar_per_point=env_float("NUGGET_DOLLAR_PER_POINT", MNQ_SPEC.dollar_per_point),
        ),
    )


def expand_path(raw_path: str) -> Path:
    return Path(raw_path).expanduser().resolve()
