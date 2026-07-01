from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import write_rows  # noqa: E402


DEFAULT_DATASET = ROOT_DIR / "data/research/tqqq_leak_safe_v2/tqqq_leak_safe_dataset_v2.csv"
DEFAULT_MANIFEST = ROOT_DIR / "data/research/tqqq_leak_safe_v2/feature_manifest_v2.csv"
DEFAULT_AUDIT = ROOT_DIR / "data/research/tqqq_leak_safe_v2/leak_audit_v2.json"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_leak_safe_v2_train_round1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and backtest leak-safe TQQQ v2 walk-forward models."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--label-col", default="label_target_hit")
    parser.add_argument("--model-kind", choices=("classifier", "ev_regressor"), default="classifier")
    parser.add_argument("--quantiles", default="0.80,0.85,0.90,0.93,0.95,0.97,0.99")
    parser.add_argument("--modes", default="first_above_threshold,noquota_flat")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--exit-adverse-per-share", type=float, default=0.03)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=180)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.035)
    parser.add_argument("--l2", type=float, default=0.10)
    parser.add_argument("--write-scored", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset)
    frame = frame[frame["side"].astype(str).eq(args.side)].copy().reset_index(drop=True)
    manifest = pd.read_csv(args.manifest)
    feature_columns = [
        str(row.feature)
        for row in manifest.itertuples(index=False)
        if bool(row.model_use) and str(row.feature) in frame.columns
    ]
    if not feature_columns:
        raise RuntimeError("No feature columns found from manifest")
    quantiles = parse_float_csv(args.quantiles)
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    dates = sorted(str(value) for value in frame["session_date"].unique())
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    frame["date_ord"] = frame["session_date"].map(date_ord).astype(int)
    split_date = validation_split_date(dates)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)

    dataset_audit = json.loads(args.dataset_audit.read_text(encoding="utf-8")) if args.dataset_audit.exists() else {}
    leak_precheck = no_leak_frame_check(frame)
    if not leak_precheck["overall_pass"]:
        raise RuntimeError(f"Dataset no-leak precheck failed: {leak_precheck}")

    scored, fold_rows = walk_forward_score(frame, feature_columns, quantiles, dates, args)
    scored_path = args.out_dir / "scored_dataset_v2.csv"
    if args.write_scored:
        scored.to_csv(scored_path, index=False)
    write_rows(args.out_dir / "fold_no_leak_audit.csv", fold_rows)

    summary_rows: list[dict[str, Any]] = []
    trades_by_key: dict[str, list[dict[str, Any]]] = {}
    selection_rows: list[dict[str, Any]] = []
    for mode in modes:
        for quantile in quantiles:
            selected = select_scored(scored, mode, quantile)
            trades, execution_audit = backtest_selected(selected, args, mode=mode, quantile=quantile)
            key = f"{mode}_q{quantile:.3f}"
            trades_by_key[key] = trades
            selection_no_leak = selection_no_leak_check(selected, mode)
            selection_rows.append(
                {
                    "mode": mode,
                    "quantile": quantile,
                    "selected_rows": len(selected),
                    "selected_days": int(selected["session_date"].nunique()) if len(selected) else 0,
                    **selection_no_leak,
                    **execution_audit,
                }
            )
            row = {
                "mode": mode,
                "quantile": quantile,
                "selected_rows": len(selected),
                "selected_days": int(selected["session_date"].nunique()) if len(selected) else 0,
                **selection_no_leak,
                **execution_audit,
                **flatten_metrics(summarize(trades, split_date, recent_start)),
            }
            row["research_pass"] = research_pass(row)
            row["hard_pass"] = hard_pass(row)
            summary_rows.append(row)

    summary_rows.sort(key=summary_sort_key, reverse=True)
    write_rows(args.out_dir / "leak_safe_v2_round1_summary.csv", summary_rows)
    write_rows(args.out_dir / "selection_execution_audit.csv", selection_rows)

    best_key = ""
    if summary_rows:
        best = summary_rows[0]
        best_key = f"{best['mode']}_q{float(best['quantile']):.3f}"
        write_rows(args.out_dir / "leak_safe_v2_round1_best_trades.csv", trades_by_key.get(best_key, []))

    summary = {
        "dataset": str(args.dataset),
        "manifest": str(args.manifest),
        "dataset_audit": str(args.dataset_audit),
        "out_dir": str(args.out_dir),
        "rows": len(frame),
        "sessions": len(dates),
        "first_session": min(dates),
        "last_session": max(dates),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "label_col": args.label_col,
        "model_kind": args.model_kind,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "dataset_no_leak_precheck": leak_precheck,
        "dataset_audit_overall_pass": bool(dataset_audit.get("no_leak_checks", {}).get("overall_pass", False)),
        "folds": len(fold_rows),
        "fold_no_leak_all_pass": all(bool(row["no_leak_pass"]) for row in fold_rows),
        "summary_csv": str(args.out_dir / "leak_safe_v2_round1_summary.csv"),
        "fold_audit_csv": str(args.out_dir / "fold_no_leak_audit.csv"),
        "selection_audit_csv": str(args.out_dir / "selection_execution_audit.csv"),
        "best_trades": str(args.out_dir / "leak_safe_v2_round1_best_trades.csv") if best_key else "",
        "report": str(args.out_dir / "leak_safe_v2_round1_report.md"),
        "top_rows": summary_rows[:20],
    }
    (args.out_dir / "leak_safe_v2_round1_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "leak_safe_v2_round1_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def walk_forward_score(
    frame: pd.DataFrame,
    feature_columns: list[str],
    quantiles: list[float],
    dates: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    scored = frame.copy()
    scored["wf_prob"] = np.nan
    scored["wf_fold"] = np.nan
    for quantile in quantiles:
        scored[threshold_column(quantile)] = np.nan

    x_all = scored[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if args.model_kind == "classifier":
        y = scored[args.label_col].astype(bool).astype(int).to_numpy()
    else:
        y = pd.to_numeric(scored["net_per_share"], errors="coerce").fillna(0.0).to_numpy()
    date_values = scored["date_ord"].to_numpy(dtype=int)
    fold_rows: list[dict[str, Any]] = []
    fold_index = 0
    for test_start in range(args.warmup_sessions, len(dates), args.test_sessions):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < 1000 or int(test_mask.sum()) == 0:
            continue
        if args.model_kind == "classifier" and len(set(y[train_mask])) < 2:
            continue
        if args.model_kind == "ev_regressor" and float(np.nanstd(y[train_mask])) <= 1e-9:
            continue
        fold_index += 1
        model_kwargs = {
            "max_iter": args.max_iter,
            "learning_rate": args.learning_rate,
            "max_leaf_nodes": args.max_leaf_nodes,
            "min_samples_leaf": args.min_samples_leaf,
            "l2_regularization": args.l2,
            "random_state": 17,
        }
        if args.model_kind == "classifier":
            model = HistGradientBoostingClassifier(**model_kwargs)
        else:
            model = HistGradientBoostingRegressor(**model_kwargs)
        model.fit(x_all.loc[train_mask], y[train_mask])
        if args.model_kind == "classifier":
            train_score = model.predict_proba(x_all.loc[train_mask])[:, 1]
            test_score = model.predict_proba(x_all.loc[test_mask])[:, 1]
        else:
            train_score = model.predict(x_all.loc[train_mask])
            test_score = model.predict(x_all.loc[test_mask])
        scored.loc[test_mask, "wf_prob"] = test_score
        scored.loc[test_mask, "wf_fold"] = fold_index
        thresholds = {}
        for quantile in quantiles:
            threshold = float(np.quantile(train_score, quantile))
            thresholds[f"q{quantile:.3f}"] = threshold
            scored.loc[test_mask, threshold_column(quantile)] = threshold
        try:
            if args.model_kind == "classifier":
                auc = float(roc_auc_score(y[test_mask], test_score))
            else:
                auc = math.nan
        except ValueError:
            auc = math.nan
        train_dates = dates[train_start:test_start]
        test_dates = dates[test_start:test_end]
        combined = scored.loc[train_mask | test_mask]
        leak_check = no_leak_frame_check(combined)
        chronological = bool(max(train_dates) < min(test_dates))
        fold_rows.append(
            {
                "fold": fold_index,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "train_rows": int(train_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "train_positive_rate": float((y[train_mask] > 0).mean()),
                "test_positive_rate": float((y[test_mask] > 0).mean()),
                "model_kind": args.model_kind,
                "auc": auc,
                "chronological_train_before_test": chronological,
                "feature_max_source_index_le_decision_index": leak_check["feature_max_source_index_le_decision_index"],
                "label_start_index_gt_decision_index": leak_check["label_start_index_gt_decision_index"],
                "aux_asof_lags_nonnegative": leak_check["aux_asof_lags_nonnegative"],
                "threshold_source": f"train_{'prob' if args.model_kind == 'classifier' else 'ev'}_quantile_only",
                "thresholds": json.dumps(thresholds, sort_keys=True),
                "no_leak_pass": chronological and leak_check["overall_pass"],
            }
        )
    return scored, fold_rows


def select_scored(scored: pd.DataFrame, mode: str, quantile: float) -> pd.DataFrame:
    threshold_col = threshold_column(quantile)
    eligible = scored[scored["wf_prob"].notna()].copy()
    eligible = eligible.sort_values(["session_date", "decision_index", "wf_prob"], ascending=[True, True, False])
    if mode == "first_above_threshold":
        eligible = eligible[eligible["wf_prob"] >= eligible[threshold_col]].copy()
        return eligible.groupby("session_date", sort=False).head(1).reset_index(drop=True)
    if mode == "noquota_flat":
        eligible = eligible[eligible["wf_prob"] >= eligible[threshold_col]].copy()
        return eligible.reset_index(drop=True)
    if is_auction_mode(mode):
        auction_minute = auction_mode_minute(mode)
        rows = []
        for _, day in eligible.groupby("session_date", sort=False):
            history = day[day["order_start_minute"] <= auction_minute].copy()
            if history.empty:
                continue
            trigger = history.loc[history["wf_prob"].idxmax()]
            threshold = float(trigger[threshold_col])
            if float(trigger["wf_prob"]) < threshold:
                continue
            execution_candidates = day[day["order_start_minute"] > auction_minute].sort_values(
                ["order_start_minute", "decision_index"]
            )
            if execution_candidates.empty:
                continue
            execution_row = execution_candidates.iloc[0].copy()
            execution_row["auction_minute"] = auction_minute
            execution_row["auction_trigger_decision_index"] = int(trigger["decision_index"])
            execution_row["auction_trigger_decision_time"] = trigger["decision_time"]
            execution_row["auction_trigger_effective_time"] = trigger.get("decision_effective_time", trigger["decision_time"])
            execution_row["auction_trigger_order_start_minute"] = int(trigger["order_start_minute"])
            execution_row["auction_trigger_wf_prob"] = float(trigger["wf_prob"])
            execution_row["auction_trigger_threshold"] = threshold
            execution_row["auction_execution_order_start_minute"] = int(execution_row["order_start_minute"])
            execution_row["auction_execution_rule"] = "strictly_after_auction_minute"
            rows.append(execution_row)
        if not rows:
            return eligible.head(0).copy()
        return pd.DataFrame(rows).sort_values(["session_date", "decision_index"]).reset_index(drop=True)
    raise ValueError(f"Unknown selection mode {mode}")


def auction_mode_minute(mode: str) -> int:
    label = mode.removeprefix("auction_")
    label = label.removesuffix("_max_sofar").removesuffix("_decide_then_execute")
    if len(label) != 4 or not label.isdigit():
        raise ValueError(
            f"Invalid auction mode {mode}; expected auction_HHMM_decide_then_execute or auction_HHMM_max_sofar"
        )
    hour = int(label[:2])
    minute = int(label[2:])
    return hour * 60 + minute


def is_auction_mode(mode: str) -> bool:
    return mode.startswith("auction_") and (
        mode.endswith("_max_sofar") or mode.endswith("_decide_then_execute")
    )


def backtest_selected(
    selected: pd.DataFrame,
    args: argparse.Namespace,
    *,
    mode: str,
    quantile: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trades: list[dict[str, Any]] = []
    equity = float(args.initial_capital)
    daily_net_by_date: dict[str, float] = defaultdict(float)
    next_available_by_date: dict[str, pd.Timestamp] = {}
    overlap_skips = 0
    missed_orders = 0
    daily_loss_skips = 0
    no_share_skips = 0
    commission_per_share = 2.0 * float(args.commission_per_share_side)
    for row in selected.sort_values(["session_date", "decision_index"]).to_dict("records"):
        session_date = str(row["session_date"])
        order_start_time = pd.Timestamp(str(row.get("next_order_start_time", row["decision_time"])))
        if mode == "noquota_flat" and order_start_time <= next_available_by_date.get(session_date, pd.Timestamp.min.tz_localize("UTC")):
            overlap_skips += 1
            continue
        if daily_net_by_date[session_date] <= -float(args.daily_loss_limit):
            daily_loss_skips += 1
            continue
        if not bool(row["label_filled"]):
            missed_orders += 1
            continue
        side = str(row.get("side", args.side)).lower()
        if side not in {"long", "short"}:
            raise ValueError(f"Unsupported side {side}; expected long or short")
        entry = float(row["entry"])
        stop_distance = abs(entry - float(row["stop"]))
        remaining_daily_loss = max(0.0, float(args.daily_loss_limit) + daily_net_by_date[session_date])
        max_risk_shares = math.floor(remaining_daily_loss / max(stop_distance + commission_per_share, 1e-9))
        max_capital_shares = math.floor(equity / max(entry + float(args.commission_per_share_side), 1e-9))
        shares = max(0, min(max_risk_shares, max_capital_shares))
        if shares <= 0:
            no_share_skips += 1
            continue
        if side == "long":
            exit_price = float(row["exit"]) - float(args.exit_adverse_per_share)
            gross_per_share = exit_price - entry
        else:
            exit_price = float(row["exit"]) + float(args.exit_adverse_per_share)
            gross_per_share = entry - exit_price
        net_per_share = gross_per_share - commission_per_share
        net_pnl = net_per_share * shares
        trade = {
            "strategy_key": f"leak_safe_v2|{mode}|q={quantile:.3f}",
            "session_date": session_date,
            "side": side,
            "decision_time": row["decision_time"],
            "decision_effective_time": row.get("decision_effective_time", row["decision_time"]),
            "decision_index": int(row["decision_index"]),
            "next_order_start_time": row.get("next_order_start_time", row["decision_time"]),
            "next_order_start_index": int(row.get("next_order_start_index", int(row["decision_index"]) + 1)),
            "order_start_minute": int(row.get("order_start_minute", row["minute"])),
            "wf_fold": int(row["wf_fold"]),
            "wf_prob": float(row["wf_prob"]),
            "wf_threshold": float(row[threshold_column(quantile)]),
            "limit_price": float(row["limit_price"]),
            "fill_index": int(row["fill_index"]),
            "fill_time": row["fill_time"],
            "entry": round(entry, 6),
            "exit_index": int(row["exit_index"]),
            "exit_time": row["exit_time"],
            "exit": round(exit_price, 6),
            "original_exit": round(float(row["exit"]), 6),
            "exit_adverse_per_share": round(float(args.exit_adverse_per_share), 6),
            "stop": round(float(row["stop"]), 6),
            "target": round(float(row["target"]), 6),
            "gross_per_share": round(gross_per_share, 6),
            "commission_per_share": round(commission_per_share, 6),
            "net_per_share": round(net_per_share, 6),
            "shares": shares,
            "notional": round(entry * shares, 2),
            "equity_before": round(equity, 6),
            "equity_after": round(equity + net_pnl, 6),
            "net_pnl": round(net_pnl, 6),
            "label_outcome": row["label_outcome"],
            "hold_minutes": max(0, int(row["exit_index"]) - int(row["fill_index"])),
        }
        trades.append(trade)
        equity = float(trade["equity_after"])
        daily_net_by_date[session_date] += float(trade["net_pnl"])
        next_available_by_date[session_date] = pd.Timestamp(str(row["exit_time"]))
    audit = {
        "filled_trades": len(trades),
        "missed_orders": missed_orders,
        "overlap_skips": overlap_skips,
        "daily_loss_skips": daily_loss_skips,
        "no_share_skips": no_share_skips,
        "max_simultaneous_positions": max_open_positions(trades),
    }
    return trades, audit


def selection_no_leak_check(selected: pd.DataFrame, mode: str) -> dict[str, Any]:
    if selected.empty:
        return {
            "selection_no_leak_pass": True,
            "auction_trigger_after_execution_count": 0,
            "auction_trigger_effective_after_execution_count": 0,
            "label_start_before_order_start_count": 0,
            "filled_before_order_start_count": 0,
            "filled_before_order_start_time_count": 0,
            "auction_trigger_after_cutoff_count": 0,
            "auction_execution_not_after_cutoff_count": 0,
            "auction_trigger_effective_after_execution_time_count": 0,
            "fixed_execution_not_after_decision_count": 0,
        }
    base_ok = bool((selected["feature_max_source_index"] <= selected["decision_index"]).all())
    label_ok = bool((selected["label_start_index"] > selected["decision_index"]).all())
    order_ok = bool((selected["next_order_start_index"] == selected["decision_index"] + 1).all())
    label_order_ok = bool((selected["label_start_index"] == selected["next_order_start_index"]).all())
    label_start_before_order_count = int((selected["label_start_index"] < selected["next_order_start_index"]).sum())
    filled_before_order_count = int(
        (
            selected["label_filled"].astype(bool)
            & (pd.to_numeric(selected["fill_index"], errors="coerce") < selected["next_order_start_index"])
        ).sum()
    )
    filled_before_order_time_count = filled_before_order_start_time_count(selected)
    trigger_after_count = 0
    trigger_effective_after_count = 0
    trigger_after_cutoff_count = 0
    execution_not_after_cutoff_count = 0
    trigger_effective_after_execution_time_count = 0
    if is_auction_mode(mode):
        auction_minute = auction_mode_minute(mode)
        trigger_after_count = int((selected["auction_trigger_decision_index"] > selected["decision_index"]).sum())
        if "auction_trigger_order_start_minute" in selected.columns:
            trigger_effective_after_count = int(
                (selected["auction_trigger_order_start_minute"] > selected["order_start_minute"]).sum()
            )
            trigger_after_cutoff_count = int(
                (selected["auction_trigger_order_start_minute"] > auction_minute).sum()
            )
        execution_not_after_cutoff_count = int((selected["order_start_minute"] <= auction_minute).sum())
        if "auction_trigger_effective_time" in selected.columns and "next_order_start_time" in selected.columns:
            trigger_times = pd.to_datetime(selected["auction_trigger_effective_time"], utc=True, errors="coerce")
            execution_times = pd.to_datetime(selected["next_order_start_time"], utc=True, errors="coerce")
            trigger_effective_after_execution_time_count = int((trigger_times > execution_times).sum())
    fixed_execution_not_after_decision_count = fixed_execution_not_after_decision_count_from_regime(selected)
    return {
        "selection_no_leak_pass": (
            base_ok
            and label_ok
            and order_ok
            and label_order_ok
            and filled_before_order_count == 0
            and filled_before_order_time_count == 0
            and trigger_after_count == 0
            and trigger_effective_after_count == 0
            and trigger_after_cutoff_count == 0
            and execution_not_after_cutoff_count == 0
            and trigger_effective_after_execution_time_count == 0
            and fixed_execution_not_after_decision_count == 0
        ),
        "auction_trigger_after_execution_count": trigger_after_count,
        "auction_trigger_effective_after_execution_count": trigger_effective_after_count,
        "auction_trigger_after_cutoff_count": trigger_after_cutoff_count,
        "auction_execution_not_after_cutoff_count": execution_not_after_cutoff_count,
        "auction_trigger_effective_after_execution_time_count": trigger_effective_after_execution_time_count,
        "label_start_before_order_start_count": label_start_before_order_count,
        "filled_before_order_start_count": filled_before_order_count,
        "filled_before_order_start_time_count": filled_before_order_time_count,
        "fixed_execution_not_after_decision_count": fixed_execution_not_after_decision_count,
    }


def filled_before_order_start_time_count(frame: pd.DataFrame) -> int:
    if not {"label_filled", "fill_time", "next_order_start_time"}.issubset(frame.columns):
        return 0
    filled = frame["label_filled"].astype(bool)
    fill_times = pd.to_datetime(frame.loc[filled, "fill_time"], utc=True, errors="coerce")
    order_times = pd.to_datetime(frame.loc[filled, "next_order_start_time"], utc=True, errors="coerce")
    return int((fill_times < order_times).sum())


def fixed_execution_not_after_decision_count_from_regime(frame: pd.DataFrame) -> int:
    if "regime_mode" not in frame.columns or "order_start_minute" not in frame.columns:
        return 0
    count = 0
    for row in frame[["regime_mode", "order_start_minute"]].to_dict("records"):
        mode = str(row["regime_mode"])
        if not (mode.startswith("fixed_") and mode.endswith("_decide")):
            continue
        count += int(int(row["order_start_minute"]) <= fixed_mode_minute(mode))
    return count


def fixed_mode_minute(mode: str) -> int:
    label = mode.removeprefix("fixed_").removesuffix("_decide")
    if len(label) != 4 or not label.isdigit():
        raise ValueError(f"Invalid fixed mode: {mode}")
    return int(label[:2]) * 60 + int(label[2:])


def summarize(trades: list[dict[str, Any]], split_date: str, recent_start: date) -> dict[str, Any]:
    return {
        "all": summarize_subset(trades),
        "validation": summarize_subset([row for row in trades if str(row["session_date"]) >= split_date]),
        "recent": summarize_subset(
            [row for row in trades if date.fromisoformat(str(row["session_date"])) >= recent_start]
        ),
    }


def summarize_subset(trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "total_net_pnl": 0.0,
            "avg_net_pnl": 0.0,
            "worst_day": 0.0,
            "outcomes": {},
        }
    wins = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) > 0]
    losses = [float(row["net_pnl"]) for row in trades if float(row["net_pnl"]) <= 0]
    win_total = sum(wins)
    loss_total = -sum(losses)
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = loss_total / len(losses) if losses else 0.0
    daily: dict[str, float] = defaultdict(float)
    outcomes = Counter(str(row["label_outcome"]) for row in trades)
    for row in trades:
        daily[str(row["session_date"])] += float(row["net_pnl"])
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "payoff_ratio": avg_win / avg_loss if avg_loss else (999999.0 if wins else 0.0),
        "profit_factor": win_total / loss_total if loss_total > 0 else (999999.0 if wins else 0.0),
        "total_net_pnl": sum(float(row["net_pnl"]) for row in trades),
        "avg_net_pnl": sum(float(row["net_pnl"]) for row in trades) / len(trades),
        "worst_day": min([0.0, *daily.values()]) if daily else 0.0,
        "outcomes": dict(outcomes),
    }


def flatten_metrics(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for prefix, values in metrics.items():
        for key, value in values.items():
            if key == "outcomes":
                rows[f"{prefix}_{key}"] = json.dumps(value, sort_keys=True)
            else:
                rows[f"{prefix}_{key}"] = value
    return rows


def no_leak_frame_check(frame: pd.DataFrame) -> dict[str, Any]:
    feature_ok = bool((frame["feature_max_source_index"] <= frame["decision_index"]).all()) if len(frame) else False
    label_ok = bool((frame["label_start_index"] > frame["decision_index"]).all()) if len(frame) else False
    order_index_ok = (
        bool((frame["next_order_start_index"] == frame["decision_index"] + 1).all())
        if len(frame) and "next_order_start_index" in frame.columns
        else False
    )
    label_order_ok = (
        bool((frame["label_start_index"] == frame["next_order_start_index"]).all())
        if len(frame) and "next_order_start_index" in frame.columns
        else False
    )
    fill_order_ok = (
        bool(
            (
                (~frame["label_filled"].astype(bool))
                | (pd.to_numeric(frame["fill_index"], errors="coerce") >= frame["next_order_start_index"])
            ).all()
        )
        if len(frame) and "next_order_start_index" in frame.columns
        else False
    )
    fill_time_ok = (
        filled_before_order_start_time_count(frame) == 0
        if len(frame) and {"label_filled", "fill_time", "next_order_start_time"}.issubset(frame.columns)
        else False
    )
    effective_time_ok = True
    if len(frame) and "decision_effective_time" in frame.columns:
        effective_time_ok = bool(
            (
                pd.to_datetime(frame["decision_effective_time"], utc=True)
                > pd.to_datetime(frame["decision_time"], utc=True)
            ).all()
        )
    aux_ok = True
    for column in frame.columns:
        if column.endswith("_asof_lag_seconds"):
            values = pd.to_numeric(frame[column], errors="coerce")
            aux_ok = aux_ok and bool(((values >= 0) | values.isna()).all())
    return {
        "feature_max_source_index_le_decision_index": feature_ok,
        "label_start_index_gt_decision_index": label_ok,
        "next_order_start_index_eq_decision_index_plus_1": order_index_ok,
        "label_start_index_eq_next_order_start_index": label_order_ok,
        "filled_orders_fill_index_ge_next_order_start_index": fill_order_ok,
        "filled_orders_fill_time_ge_next_order_start_time": fill_time_ok,
        "decision_effective_time_gt_decision_time": effective_time_ok,
        "aux_asof_lags_nonnegative": aux_ok,
        "overall_pass": (
            feature_ok
            and label_ok
            and order_index_ok
            and label_order_ok
            and fill_order_ok
            and fill_time_ok
            and effective_time_ok
            and aux_ok
        ),
    }


def max_open_positions(trades: list[dict[str, Any]]) -> int:
    events_by_day: dict[str, list[tuple[pd.Timestamp, int]]] = defaultdict(list)
    for trade in trades:
        events_by_day[str(trade["session_date"])].append((pd.Timestamp(str(trade["fill_time"])), 1))
        events_by_day[str(trade["session_date"])].append((pd.Timestamp(str(trade["exit_time"])), -1))
    max_count = 0
    for events in events_by_day.values():
        open_count = 0
        for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
            open_count += delta
            max_count = max(max_count, open_count)
    return max_count


def threshold_column(quantile: float) -> str:
    return f"wf_threshold_q{quantile:.4f}"


def validation_split_date(dates: list[str]) -> str:
    validation_count = max(30, len(dates) // 3)
    validation_count = min(validation_count, max(1, len(dates) - 1))
    return dates[-validation_count]


def parse_float_csv(raw: str) -> list[float]:
    values = sorted({float(item.strip()) for item in raw.split(",") if item.strip()})
    for value in values:
        if not 0.0 < value < 1.0:
            raise ValueError(f"quantile must be between 0 and 1: {value}")
    return values


def research_pass(row: dict[str, Any]) -> bool:
    return (
        int(row["validation_trades"]) >= 50
        and float(row["validation_win_rate"]) >= 0.55
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_total_net_pnl"]) > -1000.0
    )


def hard_pass(row: dict[str, Any]) -> bool:
    return (
        int(row["validation_trades"]) >= 50
        and float(row["validation_win_rate"]) >= 0.60
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(row["all_total_net_pnl"]) > 0.0
        and float(row["all_worst_day"]) >= -490.0
    )


def summary_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row["hard_pass"]),
        bool(row["research_pass"]),
        float(row["validation_total_net_pnl"]),
        float(row["validation_win_rate"]),
        float(row["all_total_net_pnl"]),
        int(row["validation_trades"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Leak-Safe V2 Training Round 1",
        "",
        "## Conclusion",
        "",
        f"- dataset no-leak precheck: `{summary['dataset_no_leak_precheck']['overall_pass']}`",
        f"- fold no-leak all pass: `{summary['fold_no_leak_all_pass']}`",
        f"- folds: {summary['folds']}",
        f"- feature count: {summary['feature_count']}",
        "",
        "## Top Rows",
        "",
        "| mode | q | selected | trades | valid trades | valid win | valid net | all win | all net | recent win | recent net | hard | research |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in summary["top_rows"][:20]:
        lines.append(
            "| "
            f"{row['mode']} | "
            f"{float(row['quantile']):.3f} | "
            f"{int(row['selected_rows'])} | "
            f"{int(row['all_trades'])} | "
            f"{int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"{row['hard_pass']} | "
            f"{row['research_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- fold audit CSV: `{summary['fold_audit_csv']}`",
            f"- selection audit CSV: `{summary['selection_audit_csv']}`",
            f"- best trades: `{summary['best_trades']}`",
            "",
            "## No-Leak Rule",
            "",
            "Every fold trains only on earlier sessions, thresholds are train-probability quantiles, features are as-of decision time, and labels/execution start at the following bar.",
            "Auction modes are stricter: a `HHMM_decide` trigger may use rows whose order start is at or before HH:MM, but execution must start after HH:MM.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_native(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
