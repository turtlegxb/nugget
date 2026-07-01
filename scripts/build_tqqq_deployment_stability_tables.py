from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_DIR = ROOT_DIR / "data/research/tqqq_live_paper_decision_ledger_20260627_v1"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_deployment_stability_20260627_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build monthly and quarterly stability tables from deployment-reset trades.")
    parser.add_argument("--ledger-dir", type=Path, default=DEFAULT_LEDGER_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--label", default="full")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, str]] = {}
    for trade_path in sorted(args.ledger_dir.glob("*_filled_trades.csv")):
        branch = trade_path.name.removesuffix("_filled_trades.csv")
        trades = pd.read_csv(trade_path)
        monthly = stability_rows(trades, "month")
        quarterly = stability_rows(trades, "quarter")
        monthly_path = args.out_dir / f"{args.label}_{branch}_monthly_stability.csv"
        quarterly_path = args.out_dir / f"{args.label}_{branch}_quarterly_stability.csv"
        monthly.to_csv(monthly_path, index=False)
        quarterly.to_csv(quarterly_path, index=False)
        outputs[branch] = {"monthly": str(monthly_path), "quarterly": str(quarterly_path)}
        summary_rows.append(
            {
                "run_label": args.label,
                "branch": branch,
                "trades": int(len(trades)),
                "net_pnl": round(float(trades["net_pnl"].sum()), 6) if len(trades) else 0.0,
                "months": int(len(monthly)),
                "positive_months": int((monthly["net_pnl"] > 0).sum()) if len(monthly) else 0,
                "worst_month": round(float(monthly["net_pnl"].min()), 6) if len(monthly) else 0.0,
                "quarters": int(len(quarterly)),
                "positive_quarters": int((quarterly["net_pnl"] > 0).sum()) if len(quarterly) else 0,
                "worst_quarter": round(float(quarterly["net_pnl"].min()), 6) if len(quarterly) else 0.0,
            }
        )

    summary_csv = args.out_dir / f"{args.label}_deployment_stability_summary.csv"
    summary_json = args.out_dir / f"{args.label}_deployment_stability_summary.json"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    summary = {
        "ledger_dir": str(args.ledger_dir),
        "out_dir": str(args.out_dir),
        "label": args.label,
        "rows": summary_rows,
        "outputs": {"summary_csv": str(summary_csv), "summary_json": str(summary_json), "branches": outputs},
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def stability_rows(trades: pd.DataFrame, period: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            columns=[
                "period",
                "trades",
                "win_rate",
                "net_pnl",
                "avg_net_pnl",
                "worst_day",
                "best_day",
                "target_exits",
                "stop_exits",
                "time_exits",
            ]
        )
    frame = trades.copy()
    frame["session_date"] = pd.to_datetime(frame["session_date"])
    if period == "month":
        frame["period"] = frame["session_date"].dt.to_period("M").astype(str)
    elif period == "quarter":
        frame["period"] = frame["session_date"].dt.to_period("Q").astype(str)
    else:
        raise ValueError(period)
    rows = []
    for key, group in frame.groupby("period", sort=True):
        daily = group.groupby(frame.loc[group.index, "session_date"].dt.date)["net_pnl"].sum()
        outcomes = group["outcome"].astype(str)
        rows.append(
            {
                "period": key,
                "trades": int(len(group)),
                "win_rate": round(float((group["net_pnl"] > 0).mean()), 6),
                "net_pnl": round(float(group["net_pnl"].sum()), 6),
                "avg_net_pnl": round(float(group["net_pnl"].mean()), 6),
                "worst_day": round(float(daily.min()), 6),
                "best_day": round(float(daily.max()), 6),
                "target_exits": int((outcomes == "target").sum()),
                "stop_exits": int(outcomes.isin(["stop", "stop_gap_open", "ambiguous_stop"]).sum()),
                "time_exits": int((outcomes == "time_exit").sum()),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(main())
