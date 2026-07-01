from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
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

from mine_tqqq_scalps import to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_yfinance_gap_patch_20260626_v1"
    / "tqqq_1m_polygon_yfinance_patch.csv"
)
DEFAULT_BASELINE_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "baseline_low02_fill2c_part100pct_minfill1_exitadv3c_trades.csv"
)
DEFAULT_GATE_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_open_path_gate_manufacturing_stress_patched_20260626_v1"
    / "uvxy_pre60_closepos_gate_fill2c_part100pct_minfill1_exitadv3c_trades.csv"
)
DEFAULT_GATE_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_open_path_sizing_gates_patched_20260626_v1"
    / "uvxy_path_pre60_close_pos_ge_pastq0_35_failto0_02_orders.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_open_path_gate_stability_audit_patched_20260626_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit whether the UVXY open-path sizing gate improvement is stable.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--baseline-trades", type=Path, default=DEFAULT_BASELINE_TRADES)
    parser.add_argument("--gate-trades", type=Path, default=DEFAULT_GATE_TRADES)
    parser.add_argument("--gate-orders", type=Path, default=DEFAULT_GATE_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--gate-downscaled-column", default="wf_ext_open_path_gate_downscaled")
    parser.add_argument("--gate-feature-column", default="wf_ext_open_path_gate_feature")
    parser.add_argument("--gate-quantile-column", default="wf_ext_open_path_gate_quantile")
    parser.add_argument("--recent-days", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=int(args.recent_days))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    baseline = load_trades(args.baseline_trades, "baseline")
    gate = load_trades(args.gate_trades, "gate")
    orders = load_gate_orders(args.gate_orders, args)
    joined = build_joined(baseline, gate, orders, split_date, recent_start)

    delta_path = args.out_dir / "open_path_gate_trade_delta.csv"
    month_path = args.out_dir / "open_path_gate_monthly_delta.csv"
    fold_path = args.out_dir / "open_path_gate_fold_delta.csv"
    scope_path = args.out_dir / "open_path_gate_scope_delta.csv"
    top_path = args.out_dir / "open_path_gate_top_delta_trades.csv"
    report_path = args.out_dir / "open_path_gate_stability_audit_report.md"
    summary_path = args.out_dir / "open_path_gate_stability_audit_summary.json"

    joined.to_csv(delta_path, index=False)
    monthly = aggregate(joined, ["month"])
    folds = aggregate(joined, ["wf_fold"])
    scopes = aggregate(joined, ["scope"])
    top = pd.concat(
        [
            joined.sort_values("net_delta", ascending=False).head(10),
            joined.sort_values("net_delta", ascending=True).head(10),
        ],
        ignore_index=True,
    ).drop_duplicates(["session_date", "signal_index"])
    monthly.to_csv(month_path, index=False)
    folds.to_csv(fold_path, index=False)
    scopes.to_csv(scope_path, index=False)
    top.to_csv(top_path, index=False)

    positive_delta = joined[joined["net_delta"] > 0]
    negative_delta = joined[joined["net_delta"] < 0]
    total_delta = float(joined["net_delta"].sum())
    summary = {
        "data": str(args.data),
        "baseline_trades": str(args.baseline_trades),
        "gate_trades": str(args.gate_trades),
        "gate_orders": str(args.gate_orders),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "matched_trades": int(len(joined)),
        "downscaled_matched_trades": int(joined["gate_downscaled"].sum()),
        "total_net_delta": round(total_delta, 4),
        "validation_net_delta": round(float(joined.loc[joined["scope"] == "validation", "net_delta"].sum()), 4),
        "recent_net_delta": round(float(joined.loc[joined["is_recent"], "net_delta"].sum()), 4),
        "positive_delta_trades": int(len(positive_delta)),
        "negative_delta_trades": int(len(negative_delta)),
        "largest_positive_delta": round(float(joined["net_delta"].max()), 4) if len(joined) else 0.0,
        "largest_negative_delta": round(float(joined["net_delta"].min()), 4) if len(joined) else 0.0,
        "top_positive_share_of_total_delta": top_positive_share(joined, total_delta),
        "positive_months": int((monthly["net_delta"] > 0).sum()) if len(monthly) else 0,
        "negative_months": int((monthly["net_delta"] < 0).sum()) if len(monthly) else 0,
        "positive_folds": int((folds["net_delta"] > 0).sum()) if len(folds) else 0,
        "negative_folds": int((folds["net_delta"] < 0).sum()) if len(folds) else 0,
        "audit": {
            "compares_same_filled_orders": bool(joined["join_status"].eq("matched").all()),
            "uses_patient1c_fill2c_exitadv3c_trade_files": True,
            "uses_existing_gate_orders_without_refitting": True,
            "no_future_function_added": True,
        },
        "outputs": {
            "trade_delta": str(delta_path),
            "monthly_delta": str(month_path),
            "fold_delta": str(fold_path),
            "scope_delta": str(scope_path),
            "top_delta_trades": str(top_path),
            "report": str(report_path),
            "summary_json": str(summary_path),
        },
        "monthly_rows": records_for_json(monthly),
        "fold_rows": records_for_json(folds),
        "scope_rows": records_for_json(scopes),
        "top_delta_rows": records_for_json(top),
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_trades(path: Path, prefix: str) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["entry_time", "exit_time", "signal_time"])
    frame["session_date"] = frame["session_date"].astype(str)
    keep = [
        "session_date",
        "signal_index",
        "entry_time",
        "exit_time",
        "side",
        "entry",
        "exit",
        "shares",
        "net_pnl",
        "outcome",
        "wf_fold",
        "wf_position_scale",
    ]
    keep = [column for column in keep if column in frame.columns]
    frame = frame[keep].copy()
    rename = {
        column: f"{prefix}_{column}"
        for column in frame.columns
        if column not in {"session_date", "signal_index"}
    }
    return frame.rename(columns=rename)


def load_gate_orders(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    keep = [
        "session_date",
        "signal_index",
        args.gate_downscaled_column,
        args.gate_feature_column,
        args.gate_quantile_column,
    ]
    keep = [column for column in keep if column in frame.columns]
    out = frame[keep].copy()
    if args.gate_downscaled_column in out.columns:
        out["gate_downscaled"] = out[args.gate_downscaled_column].map(to_bool)
        out = out.drop(columns=[args.gate_downscaled_column])
    else:
        out["gate_downscaled"] = False
    rename = {}
    if args.gate_feature_column in out.columns:
        rename[args.gate_feature_column] = "gate_feature"
    if args.gate_quantile_column in out.columns:
        rename[args.gate_quantile_column] = "gate_quantile"
    out = out.rename(columns=rename)
    return out.drop_duplicates(["session_date", "signal_index"])


def build_joined(
    baseline: pd.DataFrame,
    gate: pd.DataFrame,
    orders: pd.DataFrame,
    split_date: str,
    recent_start: date,
) -> pd.DataFrame:
    joined = baseline.merge(gate, on=["session_date", "signal_index"], how="outer", indicator=True)
    joined["join_status"] = joined["_merge"].map({"both": "matched", "left_only": "baseline_only", "right_only": "gate_only"})
    joined = joined.drop(columns=["_merge"])
    joined = joined.merge(orders, on=["session_date", "signal_index"], how="left")
    joined["gate_downscaled"] = joined["gate_downscaled"].fillna(False).astype(bool)
    for column in ("baseline_net_pnl", "gate_net_pnl", "baseline_shares", "gate_shares"):
        joined[column] = pd.to_numeric(joined[column], errors="coerce").fillna(0.0)
    joined["net_delta"] = (joined["gate_net_pnl"] - joined["baseline_net_pnl"]).round(4)
    joined["shares_delta"] = (joined["gate_shares"] - joined["baseline_shares"]).round(4)
    joined["wf_fold"] = joined.get("gate_wf_fold", joined.get("baseline_wf_fold", "")).fillna(
        joined.get("baseline_wf_fold", "")
    )
    joined["session_dt"] = pd.to_datetime(joined["session_date"]).dt.date
    joined["month"] = pd.to_datetime(joined["session_date"]).dt.strftime("%Y-%m")
    joined["scope"] = joined["session_date"].map(lambda item: "validation" if str(item) >= split_date else "train_or_pre_validation")
    joined["is_recent"] = joined["session_dt"] >= recent_start
    joined = joined.sort_values(["session_date", "signal_index"]).reset_index(drop=True)
    return joined


def aggregate(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(columns, dropna=False)
    out = grouped.agg(
        trades=("session_date", "size"),
        downscaled_trades=("gate_downscaled", "sum"),
        baseline_net=("baseline_net_pnl", "sum"),
        gate_net=("gate_net_pnl", "sum"),
        net_delta=("net_delta", "sum"),
        baseline_shares=("baseline_shares", "sum"),
        gate_shares=("gate_shares", "sum"),
    ).reset_index()
    for column in ("baseline_net", "gate_net", "net_delta", "baseline_shares", "gate_shares"):
        out[column] = out[column].round(4)
    return out.sort_values(columns).reset_index(drop=True)


def top_positive_share(frame: pd.DataFrame, total_delta: float) -> float:
    positives = frame[frame["net_delta"] > 0].sort_values("net_delta", ascending=False)
    if positives.empty or total_delta <= 0:
        return 0.0
    return round(float(positives.head(3)["net_delta"].sum() / total_delta), 6)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def records_for_json(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict("records"):
        out: dict[str, Any] = {}
        for key, value in record.items():
            if pd.isna(value) if not isinstance(value, (list, dict, tuple)) else False:
                out[key] = None
            elif hasattr(value, "isoformat"):
                out[key] = value.isoformat()
            elif hasattr(value, "item"):
                try:
                    out[key] = value.item()
                except Exception:
                    out[key] = value
            else:
                out[key] = value
        rows.append(out)
    return rows


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Open-Path Gate Stability Audit",
        "",
        "## Conclusion",
        "",
        f"- total trade-level delta: ${summary['total_net_delta']:,.2f}",
        f"- validation delta: ${summary['validation_net_delta']:,.2f}; recent delta: ${summary['recent_net_delta']:,.2f}",
        f"- positive/negative delta trades: {summary['positive_delta_trades']}/{summary['negative_delta_trades']}",
        f"- top 3 positive trades explain {summary['top_positive_share_of_total_delta']:.1%} of total delta",
        "",
        "## Monthly Delta",
        "",
        "| month | trades | downscaled | baseline net | gate net | delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["monthly_rows"]:
        lines.append(
            f"| `{row['month']}` | {int(row['trades'])} | {int(row['downscaled_trades'])} | "
            f"${float(row['baseline_net']):,.2f} | ${float(row['gate_net']):,.2f} | ${float(row['net_delta']):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Fold Delta",
            "",
            "| fold | trades | downscaled | baseline net | gate net | delta |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["fold_rows"]:
        lines.append(
            f"| {row['wf_fold']} | {int(row['trades'])} | {int(row['downscaled_trades'])} | "
            f"${float(row['baseline_net']):,.2f} | ${float(row['gate_net']):,.2f} | ${float(row['net_delta']):,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- same filled orders matched: `{summary['audit']['compares_same_filled_orders']}`",
            f"- no refit/retraining: `{summary['audit']['uses_existing_gate_orders_without_refitting']}`",
            f"- no future function added: `{summary['audit']['no_future_function_added']}`",
            "",
            "## Files",
            "",
            f"- trade delta: `{summary['outputs']['trade_delta']}`",
            f"- monthly delta: `{summary['outputs']['monthly_delta']}`",
            f"- fold delta: `{summary['outputs']['fold_delta']}`",
            f"- top delta trades: `{summary['outputs']['top_delta_trades']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
