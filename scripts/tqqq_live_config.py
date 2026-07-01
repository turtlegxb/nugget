from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
CURRENT_STRATEGY_DIR_NAME = "tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
CURRENT_STRATEGY_DIR = ROOT_DIR / "data/research" / CURRENT_STRATEGY_DIR_NAME
CURRENT_STRATEGY_LABEL = "tqqq_smc_pctclip0088_baseline"
DEFAULT_BROKER_REMARK_PREFIX = "nugget_tqqq_pct0088"


def broker_remark_prefix_from_env() -> str:
    return normalize_broker_remark_prefix(
        os.environ.get("NUGGET_TQQQ_BROKER_REMARK_PREFIX", DEFAULT_BROKER_REMARK_PREFIX)
    )


def normalize_broker_remark_prefix(value: str | None) -> str:
    prefix = str(value or DEFAULT_BROKER_REMARK_PREFIX).strip().rstrip(":")
    if not prefix:
        return DEFAULT_BROKER_REMARK_PREFIX
    return prefix


def broker_remark_prefix_with_colon(value: str | None) -> str:
    return f"{normalize_broker_remark_prefix(value)}:"
