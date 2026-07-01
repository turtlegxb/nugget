from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import run_research  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search MNQ intraday strategies on 1m training data.")
    parser.add_argument("--data", type=Path, default=Path("data/training/mnq_1m_730d_composite.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/research"))
    parser.add_argument("--min-validation-trades", type=int, default=40)
    parser.add_argument("--min-all-trades", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--target-payoff-ratio", type=float, default=None)
    parser.add_argument("--target-single-trade-rr", type=float, default=None)
    parser.add_argument("--max-concurrent-positions", type=int, default=None)
    parser.add_argument("--max-daily-floating-loss", type=float, default=None)
    parser.add_argument(
        "--grid-mode",
        choices=(
            "coarse",
            "focused",
            "full",
            "refine",
            "multi",
            "event",
            "event_bracket",
            "event_bracket_rr",
            "protective_momentum",
            "barrier_composite",
            "scalp",
            "scalp_refine",
            "scalp_event",
            "scalp_event_refine",
            "scalp_micro",
            "scalp_fixed",
            "scalp_fixed_event",
            "scalp_orderflow",
            "theory",
            "theory_vwap",
        ),
        default="coarse",
    )
    args = parser.parse_args(argv)

    report = run_research(
        data_path=args.data,
        output_dir=args.out_dir,
        min_validation_trades=args.min_validation_trades,
        min_all_trades=args.min_all_trades,
        target_win_rate=args.target_win_rate,
        target_avg_net_pnl=args.target_avg_net_pnl,
        target_payoff_ratio=args.target_payoff_ratio,
        target_single_trade_rr=args.target_single_trade_rr,
        grid_mode=args.grid_mode,
        max_concurrent_positions=args.max_concurrent_positions,
        max_daily_floating_loss=args.max_daily_floating_loss,
    )
    print(
        json.dumps(
            {
                "sessions": report["sessions"],
                "split_date": report["split_date"],
                "strategies_tested": report["strategies_tested"],
                "strategies_with_trades": report["strategies_with_trades"],
                "target_win_rate": report["target_win_rate"],
                "target_avg_net_pnl": report["target_avg_net_pnl"],
                "target_payoff_ratio": report["target_payoff_ratio"],
                "target_single_trade_rr": report["target_single_trade_rr"],
                "min_all_trades": report["min_all_trades"],
                "max_concurrent_positions": report["max_concurrent_positions"],
                "max_daily_floating_loss": report["max_daily_floating_loss"],
                "candidates": len(report["candidates"]),
                "best": report["candidates"][0] if report["candidates"] else None,
                "output_files": report["output_files"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
