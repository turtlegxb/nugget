from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nugget.strategy_research import load_rth_sessions, write_trades_csv  # noqa: E402
from scripts.mine_scalp_reversal_features import (  # noqa: E402
    DEFAULT_DATA,
    apply_filter,
    build_events,
    reevaluate_with_trade_path,
)


DEFAULT_CANDIDATES = (
    ROOT_DIR / "data/research/scalp_feature_miner_wr60/mnq_scalp_feature_path_candidates.csv"
)
DEFAULT_OUT = ROOT_DIR / "data/research/scalp_feature_miner_wr60/mnq_feature_candidate_trades.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export trades for a mined scalp feature filter.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rank", type=int, default=1, help="1-based row rank in the candidate CSV.")
    parser.add_argument("--filter-key", default="")
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    args = parser.parse_args(argv)

    candidates = pd.read_csv(args.candidates)
    if args.filter_key:
        matches = candidates[candidates["filter_key"] == args.filter_key]
        if matches.empty:
            raise ValueError(f"No candidate found for filter key: {args.filter_key}")
        row = matches.iloc[0].to_dict()
    else:
        if args.rank < 1 or args.rank > len(candidates):
            raise ValueError(f"Rank must be between 1 and {len(candidates)}")
        row = candidates.iloc[args.rank - 1].to_dict()

    sessions = load_rth_sessions(args.data)
    events = build_events(sessions)
    filtered = apply_filter(events, row)
    trades = reevaluate_with_trade_path(filtered, sessions, row, args.max_daily_floating_loss)
    write_trades_csv(args.out, trades)
    print(
        {
            "out": str(args.out),
            "filter_key": row["filter_key"],
            "events": len(filtered),
            "trades": len(trades),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
