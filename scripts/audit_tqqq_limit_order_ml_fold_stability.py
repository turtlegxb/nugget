from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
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


DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_limit_order_ml_twostage_fold_stability_20260628_v1"
DEFAULT_RUNS = [
    (
        "base_cap20_q094",
        ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_20260628_v1",
    ),
    (
        "daycap3_q094",
        ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_daycap3_20260628_v1",
    ),
    (
        "daycap5_q094",
        ROOT_DIR / "data/research/tqqq_limit_order_manufacturing_ml_twostage_win_snaplong_t035s040h3_daycap5_20260628_v1",
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit fold-level stability for TQQQ limit-order ML candidate artifacts.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Run as label:path. Defaults to base/daycap3/daycap5 two-stage q0.94 runs.",
    )
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - pd.Timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = parse_runs(args.run) if args.run else DEFAULT_RUNS
    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for label, run_dir in runs:
        rows = audit_run(
            label=label,
            run_dir=run_dir,
            dates=dates,
            split_date=split_date,
            recent_start=recent_start,
            warmup_sessions=args.warmup_sessions,
            train_sessions=args.train_sessions,
            test_sessions=args.test_sessions,
        )
        fold_rows.extend(rows["fold_rows"])
        summary_rows.append(rows["summary"])

    fold_path = args.out_dir / "limit_order_ml_fold_stability_rows.csv"
    summary_path = args.out_dir / "limit_order_ml_fold_stability_summary.csv"
    report_path = args.out_dir / "limit_order_ml_fold_stability_report.md"
    write_rows(fold_path, fold_rows)
    write_rows(summary_path, summary_rows)
    write_report(report_path, summary_rows, fold_rows, split_date)
    payload = {
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "runs": [{"label": label, "run_dir": str(run_dir)} for label, run_dir in runs],
        "outputs": {
            "fold_rows": str(fold_path),
            "summary": str(summary_path),
            "report": str(report_path),
        },
        "summary_rows": summary_rows,
    }
    (args.out_dir / "limit_order_ml_fold_stability_summary.json").write_text(
        json.dumps(to_native(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(payload), indent=2, sort_keys=True))
    return 0


def parse_runs(values: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for value in values:
        if ":" not in value:
            raise ValueError("--run must be label:path")
        label, path = value.split(":", 1)
        out.append((label, Path(path)))
    return out


def audit_run(
    *,
    label: str,
    run_dir: Path,
    dates: list[str],
    split_date: str,
    recent_start: date,
    warmup_sessions: int,
    train_sessions: int,
    test_sessions: int,
) -> dict[str, Any]:
    orders_path = run_dir / "limit_order_manufacturing_ml_top_orders.csv"
    trades_path = run_dir / "limit_order_manufacturing_ml_top_trades.csv"
    candidates_path = run_dir / "limit_order_manufacturing_ml_candidates.csv"
    summary_json_path = run_dir / "limit_order_manufacturing_ml_summary.json"
    if not orders_path.exists() or not trades_path.exists():
        raise FileNotFoundError(f"Missing top order/trade artifacts in {run_dir}")

    orders = pd.read_csv(orders_path)
    trades = pd.read_csv(trades_path, parse_dates=["entry_time", "exit_time"])
    candidates = pd.read_csv(candidates_path) if candidates_path.exists() else pd.DataFrame()
    summary_json = json.loads(summary_json_path.read_text(encoding="utf-8")) if summary_json_path.exists() else {}
    adverse = float(summary_json.get("audit", {}).get("label_exit_adverse_per_share", 0.03))
    strategy_key = str(trades["strategy_key"].iloc[0]) if not trades.empty and "strategy_key" in trades else ""
    candidate = candidate_row(candidates, strategy_key)

    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    orders["date_ord"] = orders["session_date"].astype(str).map(date_ord).fillna(-1).astype(int)
    trades["date_ord"] = trades["session_date"].astype(str).map(date_ord).fillna(-1).astype(int)
    trades["stress_net_per_share"] = trades["net_per_share"].astype(float) - adverse
    trades["stress_net_pnl"] = trades["stress_net_per_share"] * trades["shares"].astype(float)

    rows: list[dict[str, Any]] = []
    for fold_index, test_start in enumerate(range(warmup_sessions, len(dates), test_sessions), start=1):
        train_start = max(0, test_start - train_sessions)
        test_end = min(len(dates), test_start + test_sessions)
        fold_orders = orders[(orders["date_ord"] >= test_start) & (orders["date_ord"] < test_end)].copy()
        fold_trades = trades[(trades["date_ord"] >= test_start) & (trades["date_ord"] < test_end)].copy()
        validation_trades = fold_trades[fold_trades["session_date"].astype(str) >= split_date].copy()
        recent_trades = fold_trades[pd.to_datetime(fold_trades["session_date"]).dt.date >= recent_start].copy()
        row = {
            "run_label": label,
            "run_dir": str(run_dir),
            "strategy_key": strategy_key,
            "fold": fold_index,
            "train_start": dates[train_start],
            "train_end": dates[test_start - 1],
            "test_start": dates[test_start],
            "test_end": dates[test_end - 1],
            "touches_validation": bool(any(str(day) >= split_date for day in dates[test_start:test_end])),
            "selected_orders": int(len(fold_orders)),
            "selected_sessions": int(fold_orders["session_date"].nunique()) if not fold_orders.empty else 0,
            "label_filled_orders": int(bool_series(fold_orders, "label_filled").sum()) if "label_filled" in fold_orders else 0,
            "label_win_orders": int(bool_series(fold_orders, "label_win").sum()) if "label_win" in fold_orders else 0,
            "label_fill_rate": safe_mean(bool_series(fold_orders, "label_filled")) if "label_filled" in fold_orders else 0.0,
            "label_win_rate": safe_mean(bool_series(fold_orders, "label_win")) if "label_win" in fold_orders else 0.0,
            "avg_ml_score": safe_numeric_mean(fold_orders, "ml_score"),
            "avg_fill_probability": safe_numeric_mean(fold_orders, "ml_fill_probability"),
            "avg_edge_score": safe_numeric_mean(fold_orders, "ml_edge_score"),
        }
        row.update(prefix_metrics("fold", trade_metrics(fold_trades, adverse)))
        row.update(prefix_metrics("fold_validation", trade_metrics(validation_trades, adverse)))
        row.update(prefix_metrics("fold_recent", trade_metrics(recent_trades, adverse)))
        rows.append(row)

    summary = build_summary(label, run_dir, rows, trades, adverse, candidate)
    return {"fold_rows": rows, "summary": summary}


def candidate_row(candidates: pd.DataFrame, strategy_key: str) -> dict[str, Any]:
    if candidates.empty:
        return {}
    if strategy_key and "strategy_key" in candidates:
        match = candidates[candidates["strategy_key"].astype(str).eq(strategy_key)]
        if not match.empty:
            return match.iloc[0].to_dict()
    return candidates.iloc[0].to_dict()


def bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=bool)
    values = frame[column]
    if values.dtype == bool:
        return values
    return values.astype(str).str.lower().isin({"true", "1", "yes"})


def safe_mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else 0.0


def safe_numeric_mean(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame:
        return 0.0
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if len(values) else 0.0


def trade_metrics(frame: pd.DataFrame, adverse: float) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "sessions": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "stress_win_rate": 0.0,
            "stress_total_net_pnl": 0.0,
            "avg_net_pnl": 0.0,
            "avg_stress_net_pnl": 0.0,
            "target_exits": 0,
            "stop_exits": 0,
            "time_exits": 0,
            "worst_day": 0.0,
            "positive_days": 0,
            "negative_days": 0,
            "avg_hold_minutes": 0.0,
        }
    net = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    stress = pd.to_numeric(frame.get("stress_net_pnl", frame["net_per_share"].astype(float) - adverse), errors="coerce").fillna(0.0)
    daily = frame.assign(_net=net).groupby("session_date")["_net"].sum()
    outcomes = frame["outcome"].astype(str).value_counts()
    return {
        "trades": int(len(frame)),
        "sessions": int(frame["session_date"].nunique()),
        "win_rate": float((net > 0).mean()),
        "total_net_pnl": float(net.sum()),
        "stress_win_rate": float((stress > 0).mean()),
        "stress_total_net_pnl": float(stress.sum()),
        "avg_net_pnl": float(net.mean()),
        "avg_stress_net_pnl": float(stress.mean()),
        "target_exits": int(outcomes.get("target", 0)),
        "stop_exits": int(outcomes.get("stop", 0)),
        "time_exits": int(outcomes.get("time_exit", 0)),
        "worst_day": float(daily.min()) if len(daily) else 0.0,
        "positive_days": int((daily > 0).sum()),
        "negative_days": int((daily < 0).sum()),
        "avg_hold_minutes": float(pd.to_numeric(frame["hold_minutes"], errors="coerce").fillna(0.0).mean()),
    }


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def build_summary(
    label: str,
    run_dir: Path,
    rows: list[dict[str, Any]],
    trades: pd.DataFrame,
    adverse: float,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    active = [row for row in rows if int(row["fold_trades"]) > 0]
    validation_active = [row for row in rows if int(row["fold_validation_trades"]) > 0]
    positive = [row for row in active if float(row["fold_total_net_pnl"]) > 0]
    stress_positive = [row for row in active if float(row["fold_stress_total_net_pnl"]) > 0]
    validation_positive = [row for row in validation_active if float(row["fold_validation_total_net_pnl"]) > 0]
    validation_stress_positive = [
        row for row in validation_active if float(row["fold_validation_stress_total_net_pnl"]) > 0
    ]
    total_net = sum(float(row["fold_total_net_pnl"]) for row in rows)
    total_stress = sum(float(row["fold_stress_total_net_pnl"]) for row in rows)
    validation_net = sum(float(row["fold_validation_total_net_pnl"]) for row in rows)
    validation_stress = sum(float(row["fold_validation_stress_total_net_pnl"]) for row in rows)
    worst = min(active, key=lambda row: float(row["fold_total_net_pnl"])) if active else {}
    best = max(active, key=lambda row: float(row["fold_total_net_pnl"])) if active else {}
    top_abs = max((abs(float(row["fold_total_net_pnl"])) for row in active), default=0.0)
    return {
        "run_label": label,
        "run_dir": str(run_dir),
        "strategy_key": str(trades["strategy_key"].iloc[0]) if not trades.empty and "strategy_key" in trades else "",
        "candidate_quantile": float(candidate.get("quantile", math.nan)) if candidate else math.nan,
        "candidate_hard_pass": bool(candidate.get("hard_pass", False)) if candidate else False,
        "candidate_validation_trades": int(candidate.get("validation_trades", 0) or 0) if candidate else 0,
        "candidate_validation_win_rate": float(candidate.get("validation_win_rate", 0.0) or 0.0) if candidate else 0.0,
        "candidate_validation_net": float(candidate.get("validation_total_net_pnl", 0.0) or 0.0) if candidate else 0.0,
        "candidate_stress_validation_win_rate": float(candidate.get("stress_validation_win_rate", 0.0) or 0.0) if candidate else 0.0,
        "candidate_stress_validation_net": float(candidate.get("stress_validation_total_net_pnl", 0.0) or 0.0) if candidate else 0.0,
        "exit_adverse_per_share": adverse,
        "folds": len(rows),
        "active_folds": len(active),
        "positive_fold_rate": len(positive) / len(active) if active else 0.0,
        "stress_positive_fold_rate": len(stress_positive) / len(active) if active else 0.0,
        "validation_active_folds": len(validation_active),
        "validation_positive_fold_rate": len(validation_positive) / len(validation_active) if validation_active else 0.0,
        "validation_stress_positive_fold_rate": len(validation_stress_positive) / len(validation_active) if validation_active else 0.0,
        "total_net_pnl_from_folds": round(total_net, 6),
        "total_stress_net_pnl_from_folds": round(total_stress, 6),
        "validation_net_pnl_from_folds": round(validation_net, 6),
        "validation_stress_net_pnl_from_folds": round(validation_stress, 6),
        "worst_fold": int(worst.get("fold", 0) or 0),
        "worst_fold_net": float(worst.get("fold_total_net_pnl", 0.0) or 0.0),
        "worst_fold_stress_net": float(worst.get("fold_stress_total_net_pnl", 0.0) or 0.0),
        "best_fold": int(best.get("fold", 0) or 0),
        "best_fold_net": float(best.get("fold_total_net_pnl", 0.0) or 0.0),
        "largest_abs_fold_net_share": abs(float(best.get("fold_total_net_pnl", 0.0) or 0.0)) / max(abs(total_net), 1.0)
        if abs(float(best.get("fold_total_net_pnl", 0.0) or 0.0)) >= top_abs
        else top_abs / max(abs(total_net), 1.0),
    }


def write_report(path: Path, summaries: list[dict[str, Any]], fold_rows: list[dict[str, Any]], split_date: str) -> None:
    lines = [
        "# TQQQ Limit-Order ML Fold Stability Audit",
        "",
        "## Summary",
        "",
        f"- validation split date: `{split_date}`",
        "",
        "| run | q | hard | validation | stress validation | active folds | positive folds | validation positive folds | worst fold | best fold | concentration |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| `{row['run_label']}` | {row['candidate_quantile']:.3f} | {row['candidate_hard_pass']} | "
            f"{row['candidate_validation_trades']} / {row['candidate_validation_win_rate']:.1%} / ${row['candidate_validation_net']:,.2f} | "
            f"{row['candidate_stress_validation_win_rate']:.1%} / ${row['candidate_stress_validation_net']:,.2f} | "
            f"{row['active_folds']} | {row['positive_fold_rate']:.1%} | {row['validation_positive_fold_rate']:.1%} | "
            f"{row['worst_fold']} ${row['worst_fold_net']:,.2f} | {row['best_fold']} ${row['best_fold_net']:,.2f} | "
            f"{row['largest_abs_fold_net_share']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Worst Folds",
            "",
            "| run | fold | test window | trades | win | net | stress net | selected orders |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(fold_rows, key=lambda item: (item["run_label"], float(item["fold_total_net_pnl"])))[:15]:
        lines.append(
            f"| `{row['run_label']}` | {row['fold']} | {row['test_start']} to {row['test_end']} | "
            f"{row['fold_trades']} | {row['fold_win_rate']:.1%} | ${row['fold_total_net_pnl']:,.2f} | "
            f"${row['fold_stress_total_net_pnl']:,.2f} | {row['selected_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Read",
            "",
            "A candidate is healthier when fold PnL is not dominated by one fold, validation folds are mostly positive, and stress-positive fold rate remains high. This audit does not retrain or reselect orders; it only decomposes existing candidate artifacts.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
