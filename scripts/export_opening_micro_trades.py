from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_opening_micro_scalp import (  # noqa: E402
    DEFAULT_DATA,
    SCENARIOS,
    apply_filter_set,
    enrich_opening_micro_context,
    group_signals,
    parse_filter_set,
    select_base_group,
)
from stress_scalp_execution import backtest_execution_scenario, write_stress_trades  # noqa: E402


DEFAULT_CANDIDATES = (
    ROOT_DIR
    / "data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_opening_micro_candidates.csv"
)
DEFAULT_SIGNALS = (
    ROOT_DIR
    / "data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_opening_micro_signals.csv"
)
DEFAULT_OUT = (
    ROOT_DIR
    / "data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_opening_micro_selected_trades.csv"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export stress-scenario trades for an opening micro scalp candidate.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--filter-key", required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=65.0)
    parser.add_argument("--max-trades-per-day", type=int, default=2)
    args = parser.parse_args(argv)

    candidate = load_candidate(args.candidates, args.filter_key)
    signals = pd.read_csv(args.signals)
    sessions = load_rth_sessions(args.data)
    signals = enrich_opening_micro_context(signals, sessions)
    selected = select_base_group(signals, candidate)
    selected = apply_filter_set(selected, parse_filter_set(str(candidate["filter_spec"])))
    grouped = group_signals(selected)

    scenario_trades: dict[str, Any] = {}
    for scenario in SCENARIOS:
        scenario_trades[scenario["name"]] = backtest_execution_scenario(
            grouped,
            sessions,
            candidate,
            scenario,
            max_daily_floating_loss=args.max_daily_floating_loss,
            realized_daily_loss_limit=args.realized_daily_loss_limit,
            max_trades_per_day=args.max_trades_per_day,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_stress_trades(args.out, scenario_trades)
    print(
        {
            "out": str(args.out),
            "filter_key": candidate["filter_key"],
            "selected_signals": len(selected),
            "scenario_counts": {name: len(trades) for name, trades in scenario_trades.items()},
        }
    )
    return 0


def load_candidate(path: Path, filter_key: str) -> dict[str, Any]:
    frame = pd.read_csv(path)
    matches = frame[frame["filter_key"] == filter_key]
    if matches.empty:
        raise ValueError(f"filter_key not found in {path}: {filter_key}")
    return matches.iloc[0].to_dict()


if __name__ == "__main__":
    raise SystemExit(main())
