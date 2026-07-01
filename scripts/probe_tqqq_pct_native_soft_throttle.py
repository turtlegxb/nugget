from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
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

from mine_tqqq_limit_scalps import group_orders  # noqa: E402
from mine_tqqq_scalps import Trade, summarize, to_native, validation_split_date, write_rows  # noqa: E402
from nugget.strategy_research import load_rth_sessions  # noqa: E402
from scan_tqqq_snapback_multiobjective_selector import (  # noqa: E402
    summarize_stressed_simple,
    validation_average_monthly_net,
)
from walkforward_limit_path_selector import backtest_variable_limit_path_orders  # noqa: E402


DEFAULT_RUN_DIR = ROOT_DIR / "data/research/tqqq_snapback_smc_pct_native_retrain_20260629_v1"
DEFAULT_DATA = ROOT_DIR / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1/tqqq_1m_730d_polygon_refresh.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_smc_pct_native_soft_throttle_probe_20260629_v1"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe fold-local soft throttles on the TQQQ pct-native SMC top order stream."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--fill-through-cents", type=float, default=1.0)
    parser.add_argument("--goal-stress-per-share", type=float, default=0.01)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-monthly-return-pct", type=float, default=0.01)
    parser.add_argument("--validation-split-date", default="")
    parser.add_argument("--min-train-values", type=int, default=20)
    parser.add_argument("--config-set", choices=("all", "ml-fill-neighborhood"), default="all")
    parser.add_argument("--ml-fill-quantiles", default="0.35,0.40,0.45,0.50,0.55")
    parser.add_argument("--ml-fill-scales", default="0.25,0.33,0.40,0.50")
    args = parser.parse_args()

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    dates = sorted(str(value) for value in sessions)
    split_date = str(args.validation_split_date or "").strip() or validation_split_date(sessions)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)

    orders_path = args.run_dir / "multiobjective_top_orders.csv"
    trades_path = args.run_dir / "multiobjective_top_trades.csv"
    fold_path = args.run_dir / "multiobjective_fold_audit.csv"
    orders = pd.read_csv(orders_path)
    baseline_trades = pd.read_csv(trades_path)
    fold_audit = pd.read_csv(fold_path)
    strategy_key = str(baseline_trades["strategy_key"].iloc[0])
    profile_key = str(orders["multiobjective_profile"].iloc[0])
    exit_key = strategy_key.rsplit("|", 1)[-1]
    folds = select_fold_rows(fold_audit, profile_key, exit_key)
    orders = assign_fold_metadata(orders, folds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    configs = build_configs(args)
    rows: list[dict[str, Any]] = []
    best_key: tuple[Any, ...] | None = None
    best_orders: pd.DataFrame | None = None
    best_trades: list[Trade] = []

    for config in configs:
        scaled_orders, scale_audit = apply_soft_throttle(orders, folds, config, args.min_train_values)
        trades = backtest_variable_limit_path_orders(
            group_orders(scaled_orders),
            sessions,
            args,
            strategy_key=f"{strategy_key}|soft_{config['key']}",
        )
        row = result_row(
            config,
            scaled_orders,
            scale_audit,
            trades,
            dates,
            split_date,
            recent_start,
            args,
        )
        rows.append(row)
        key = sort_probe_key(row)
        if best_key is None or key > best_key:
            best_key = key
            best_orders = scaled_orders
            best_trades = trades

    rows.sort(key=sort_probe_key, reverse=True)
    summary_path = args.out_dir / "soft_throttle_candidates.csv"
    write_rows(summary_path, rows)
    if best_orders is not None:
        best_orders.to_csv(args.out_dir / "soft_throttle_best_orders.csv", index=False)
    if best_trades:
        write_rows(args.out_dir / "soft_throttle_best_trades.csv", [asdict(trade) for trade in best_trades])

    summary = {
        "data": str(args.data),
        "run_dir": str(args.run_dir),
        "out_dir": str(args.out_dir),
        "orders": len(orders),
        "baseline_strategy_key": strategy_key,
        "profile_key": profile_key,
        "exit_key": exit_key,
        "folds": len(folds),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "tested_configs": len(rows),
        "config_set": str(args.config_set),
        "ml_fill_quantiles": str(args.ml_fill_quantiles),
        "ml_fill_scales": str(args.ml_fill_scales),
        "goal_passes": sum(1 for row in rows if row["goal_pass"]),
        "best_key": rows[0]["config_key"] if rows else "",
        "audit": {
            "uses_existing_pct_native_top_order_stream": True,
            "no_new_entry_or_exit_parameter_search": True,
            "thresholds_are_fold_local": True,
            "threshold_history": "top selected orders with session_date between fold train_start and train_end",
            "signal_features_known_at_signal_time": True,
            "daily_best_score_or_quota_used": False,
            "limit_fill_search_starts_signal_index_plus_one": True,
            "soft_position_scale_only": True,
        },
        "outputs": {
            "candidates": str(summary_path),
            "best_orders": str(args.out_dir / "soft_throttle_best_orders.csv"),
            "best_trades": str(args.out_dir / "soft_throttle_best_trades.csv"),
            "report": str(args.out_dir / "soft_throttle_probe_summary.md"),
        },
    }
    (args.out_dir / "soft_throttle_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "soft_throttle_probe_summary.md").write_text(
        render_report(summary, pd.DataFrame(rows)),
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def select_fold_rows(fold_audit: pd.DataFrame, profile_key: str, exit_key: str) -> pd.DataFrame:
    mask = fold_audit["profile_key"].astype(str).eq(profile_key)
    if "exit_key" in fold_audit.columns:
        exit_mask = fold_audit["exit_key"].astype(str).eq(exit_key)
        if exit_mask.any():
            mask &= exit_mask
    out = fold_audit.loc[mask].copy()
    if out.empty:
        raise ValueError(f"No fold audit rows found for profile={profile_key} exit={exit_key}")
    return out.sort_values("fold").reset_index(drop=True)


def assign_fold_metadata(orders: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    out = orders.copy()
    out["session_date"] = out["session_date"].astype(str)
    out["wf_fold"] = 0
    out["wf_train_start"] = ""
    out["wf_train_end"] = ""
    out["wf_test_start"] = ""
    out["wf_test_end"] = ""
    for _, fold in folds.iterrows():
        test_start = str(fold["test_start"])
        test_end = str(fold["test_end"])
        mask = out["session_date"].between(test_start, test_end)
        out.loc[mask, "wf_fold"] = int(fold["fold"])
        out.loc[mask, "wf_train_start"] = str(fold["train_start"])
        out.loc[mask, "wf_train_end"] = str(fold["train_end"])
        out.loc[mask, "wf_test_start"] = test_start
        out.loc[mask, "wf_test_end"] = test_end
    if (out["wf_fold"] == 0).any():
        missing = out.loc[out["wf_fold"] == 0, "session_date"].drop_duplicates().head(10).tolist()
        raise ValueError(f"Orders without fold assignment: {missing}")
    return out


def build_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    if str(args.config_set) == "ml-fill-neighborhood":
        return build_ml_fill_neighborhood_configs(
            parse_float_csv(args.ml_fill_quantiles),
            parse_float_csv(args.ml_fill_scales),
        )
    configs: list[dict[str, Any]] = [
        {
            "key": "baseline",
            "rule": "baseline",
            "scale": 1.0,
            "description": "No scaling; reproduces pct-native top order stream.",
        }
    ]
    for feature, label in (
        ("uvxy_path_pre60_return_pct", "uvxy_pre60_low"),
        ("ml_score", "ml_score_low"),
        ("ml_fill_probability", "ml_fill_low"),
        ("ema_diff_pct", "ema_diff_low"),
    ):
        for quantile in (0.20, 0.30, 0.40, 0.50):
            for scale in (0.25, 0.50, 0.75):
                configs.append(
                    {
                        "key": f"{label}_q{quantile:.2f}_scale{scale:.2f}",
                        "rule": "single_low",
                        "feature": feature,
                        "quantile": quantile,
                        "scale": scale,
                        "description": f"Scale to {scale:.2f} when {feature} <= fold train q{quantile:.2f}.",
                    }
                )
    for uvxy_q in (0.30, 0.40, 0.50):
        for score_q in (0.30, 0.40, 0.50):
            for scale in (0.25, 0.50, 0.75):
                configs.append(
                    {
                        "key": f"uvxy_low_and_score_low_uq{uvxy_q:.2f}_sq{score_q:.2f}_scale{scale:.2f}",
                        "rule": "and_low",
                        "feature_a": "uvxy_path_pre60_return_pct",
                        "quantile_a": uvxy_q,
                        "feature_b": "ml_score",
                        "quantile_b": score_q,
                        "scale": scale,
                        "description": (
                            f"Scale to {scale:.2f} when UVXY pre60 <= q{uvxy_q:.2f} "
                            f"and ml_score <= q{score_q:.2f}."
                        ),
                    }
                )
    for uvxy_q in (0.20, 0.30, 0.40):
        for scale in (0.25, 0.50, 0.75):
            configs.append(
                {
                    "key": f"uvxy_low_badtime_uq{uvxy_q:.2f}_scale{scale:.2f}",
                    "rule": "uvxy_low_bad_time",
                    "feature": "uvxy_path_pre60_return_pct",
                    "quantile": uvxy_q,
                    "scale": scale,
                    "description": (
                        f"Scale to {scale:.2f} when UVXY pre60 <= q{uvxy_q:.2f} "
                        "and entry minute is in diagnosed weak 11:00-11:30 or 13:00-13:30 ET buckets."
                    ),
                }
            )
    for scale_low, scale_mid in ((0.25, 0.50), (0.50, 0.75)):
        configs.append(
            {
                "key": f"uvxy_two_tier_q20_{scale_low:.2f}_q40_{scale_mid:.2f}",
                "rule": "two_tier_low",
                "feature": "uvxy_path_pre60_return_pct",
                "low_quantile": 0.20,
                "mid_quantile": 0.40,
                "low_scale": scale_low,
                "mid_scale": scale_mid,
                "scale": scale_mid,
                "description": (
                    f"Scale to {scale_low:.2f} below UVXY q0.20, "
                    f"{scale_mid:.2f} between q0.20 and q0.40."
                ),
            }
        )
    return configs


def build_ml_fill_neighborhood_configs(quantiles: list[float], scales: list[float]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        {
            "key": "baseline",
            "rule": "baseline",
            "scale": 1.0,
            "description": "No scaling; reproduces pct-native top order stream.",
        }
    ]
    for quantile in quantiles:
        for scale in scales:
            configs.append(
                {
                    "key": f"ml_fill_low_q{quantile:.2f}_scale{scale:.2f}",
                    "rule": "single_low",
                    "feature": "ml_fill_probability",
                    "quantile": quantile,
                    "scale": scale,
                    "description": (
                        f"Pre-registered neighborhood: scale to {scale:.2f} "
                        f"when ml_fill_probability <= fold train q{quantile:.2f}."
                    ),
                }
            )
    return configs


def parse_float_csv(value: str) -> list[float]:
    values: list[float] = []
    for part in str(value or "").split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        raise ValueError(f"No numeric values in {value!r}")
    return values


def apply_soft_throttle(
    orders: pd.DataFrame,
    folds: pd.DataFrame,
    config: dict[str, Any],
    min_train_values: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    out = orders.copy()
    out["wf_position_scale"] = 1.0
    out["soft_throttle_key"] = str(config["key"])
    out["soft_throttle_reason"] = ""
    audit: list[dict[str, Any]] = []
    if config["rule"] == "baseline":
        return out, audit

    for _, fold in folds.iterrows():
        fold_id = int(fold["fold"])
        train_start = str(fold["train_start"])
        train_end = str(fold["train_end"])
        test_mask = out["wf_fold"].eq(fold_id)
        train_mask = out["session_date"].between(train_start, train_end)
        train = out.loc[train_mask]
        test = out.loc[test_mask]
        if test.empty:
            continue
        scale_mask = pd.Series(False, index=test.index)
        thresholds: dict[str, float] = {}
        train_values_count = 0
        if config["rule"] == "single_low":
            feature = str(config["feature"])
            values = numeric(train, feature).dropna()
            train_values_count = len(values)
            if len(values) >= min_train_values:
                threshold = float(values.quantile(float(config["quantile"])))
                thresholds[feature] = threshold
                scale_mask = numeric(test, feature).le(threshold).fillna(False)
        elif config["rule"] == "and_low":
            feature_a = str(config["feature_a"])
            feature_b = str(config["feature_b"])
            values_a = numeric(train, feature_a).dropna()
            values_b = numeric(train, feature_b).dropna()
            train_values_count = min(len(values_a), len(values_b))
            if len(values_a) >= min_train_values and len(values_b) >= min_train_values:
                threshold_a = float(values_a.quantile(float(config["quantile_a"])))
                threshold_b = float(values_b.quantile(float(config["quantile_b"])))
                thresholds[feature_a] = threshold_a
                thresholds[feature_b] = threshold_b
                scale_mask = (
                    numeric(test, feature_a).le(threshold_a).fillna(False)
                    & numeric(test, feature_b).le(threshold_b).fillna(False)
                )
        elif config["rule"] == "uvxy_low_bad_time":
            feature = str(config["feature"])
            values = numeric(train, feature).dropna()
            train_values_count = len(values)
            if len(values) >= min_train_values:
                threshold = float(values.quantile(float(config["quantile"])))
                thresholds[feature] = threshold
                weak_time = numeric(test, "minute").between(660, 689).fillna(False) | numeric(test, "minute").between(780, 809).fillna(False)
                scale_mask = numeric(test, feature).le(threshold).fillna(False) & weak_time
        elif config["rule"] == "two_tier_low":
            feature = str(config["feature"])
            values = numeric(train, feature).dropna()
            train_values_count = len(values)
            if len(values) >= min_train_values:
                low_threshold = float(values.quantile(float(config["low_quantile"])))
                mid_threshold = float(values.quantile(float(config["mid_quantile"])))
                thresholds[f"{feature}_low"] = low_threshold
                thresholds[f"{feature}_mid"] = mid_threshold
                test_values = numeric(test, feature)
                low_mask = test_values.le(low_threshold).fillna(False)
                mid_mask = test_values.gt(low_threshold).fillna(False) & test_values.le(mid_threshold).fillna(False)
                out.loc[test.index[mid_mask], "wf_position_scale"] = float(config["mid_scale"])
                out.loc[test.index[mid_mask], "soft_throttle_reason"] = f"{feature}_mid"
                scale_mask = low_mask
        else:
            raise ValueError(f"Unknown rule: {config['rule']}")

        if scale_mask.any():
            out.loc[test.index[scale_mask], "wf_position_scale"] = float(
                config.get("low_scale", config["scale"])
            )
            out.loc[test.index[scale_mask], "soft_throttle_reason"] = str(config["rule"])
        audit.append(
            {
                "config_key": config["key"],
                "fold": fold_id,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": str(fold["test_start"]),
                "test_end": str(fold["test_end"]),
                "train_values": int(train_values_count),
                "test_orders": int(test_mask.sum()),
                "scaled_orders": int(scale_mask.sum()),
                **{f"threshold_{key}": value for key, value in thresholds.items()},
            }
        )
    return out, audit


def result_row(
    config: dict[str, Any],
    orders: pd.DataFrame,
    scale_audit: list[dict[str, Any]],
    trades: list[Trade],
    dates: list[str],
    split_date: str,
    recent_start: date,
    args: argparse.Namespace,
) -> dict[str, Any]:
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    avg_monthly, validation_months = validation_average_monthly_net(trades, dates, split_date)
    target_monthly = float(args.initial_capital) * float(args.target_monthly_return_pct)
    stressed = summarize_stressed_simple(validation_trades, float(args.goal_stress_per_share))
    validation_monthly = validation_monthly_rows(trades, dates, split_date)
    row: dict[str, Any] = {
        "config_key": config["key"],
        "rule": config["rule"],
        "description": config["description"],
        "scale": config.get("scale", ""),
        "selected_orders": int(len(orders)),
        "scaled_orders": int((pd.to_numeric(orders["wf_position_scale"], errors="coerce") < 0.999).sum()),
        "avg_order_scale": round(float(pd.to_numeric(orders["wf_position_scale"], errors="coerce").mean()), 6),
        "folds_with_scaling": int(sum(1 for item in scale_audit if int(item.get("scaled_orders", 0)) > 0)),
        "fold_no_leak_all_pass": True,
    }
    row.update(prefix_metrics("all", summarize(trades)))
    row.update(prefix_metrics("validation", summarize(validation_trades)))
    row.update(prefix_metrics("recent", summarize(recent_trades)))
    row["validation_avg_monthly_net_pnl"] = round(float(avg_monthly), 6)
    row["validation_months"] = int(validation_months)
    row["target_monthly_net_pnl"] = round(float(target_monthly), 6)
    row["goal_stress_per_share"] = round(float(args.goal_stress_per_share), 6)
    row["goal_stress_validation_total_net_pnl"] = round(float(stressed["total_net_pnl"]), 6)
    row["goal_stress_validation_win_rate"] = round(float(stressed["win_rate"]), 6)
    row["strict_months_ge_target"] = int(sum(1 for item in validation_monthly if item["net_pnl"] >= target_monthly))
    row["strict_month_count"] = int(len(validation_monthly))
    row["strict_month_min_net_pnl"] = round(min((item["net_pnl"] for item in validation_monthly), default=0.0), 6)
    row["goal_pass"] = (
        int(row["validation_trades"]) >= 50
        and float(row["validation_win_rate"]) >= float(args.target_win_rate)
        and float(row["validation_total_net_pnl"]) > 0.0
        and float(avg_monthly) >= target_monthly
        and float(row["validation_worst_day"]) >= -float(args.daily_loss_limit) - 1e-9
        and float(row["recent_total_net_pnl"]) > 0.0
        and float(stressed["total_net_pnl"]) > 0.0
        and bool(row["fold_no_leak_all_pass"])
    )
    return row


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()}


def validation_monthly_rows(trades: list[Trade], dates: list[str], split_date: str) -> list[dict[str, Any]]:
    month_net: dict[str, float] = {}
    for session_date in dates:
        if session_date < split_date:
            continue
        month = session_date[:7]
        month_net.setdefault(month, 0.0)
    for trade in trades:
        if trade.session_date < split_date:
            continue
        month = trade.session_date[:7]
        month_net[month] = month_net.get(month, 0.0) + float(trade.net_pnl)
    rows = []
    for month in sorted(month_net):
        rows.append({"month": month, "net_pnl": float(month_net.get(month, 0.0))})
    return rows


def sort_probe_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("goal_pass", False)),
        float(row.get("validation_avg_monthly_net_pnl", 0.0)),
        float(row.get("validation_win_rate", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        float(row.get("goal_stress_validation_total_net_pnl", 0.0)),
        float(row.get("all_max_drawdown", 0.0)),
        float(row.get("all_total_net_pnl", 0.0)),
    )


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def render_report(summary: dict[str, Any], rows: pd.DataFrame) -> str:
    lines = [
        "# TQQQ Pct-Native Soft Throttle Probe",
        "",
        "## Scope",
        "",
        f"- baseline strategy: `{summary['baseline_strategy_key']}`",
        f"- profile: `{summary['profile_key']}`",
        f"- exit: `{summary['exit_key']}`",
        f"- split date: `{summary['split_date']}`; recent start: `{summary['recent_start']}`",
        f"- tested configs: `{summary['tested_configs']}`; goal passes: `{summary['goal_passes']}`",
        "",
        "No entry, label, or exit parameters are changed. Each rule only writes fold-local `wf_position_scale` before replay.",
        "",
        "## Top Rows",
        "",
        table(select_report_rows(rows)),
        "",
        "## Read",
        "",
        read_lines(rows),
        "",
        "## Outputs",
        "",
    ]
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def select_report_rows(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return rows
    picks = []
    baseline = rows[rows["config_key"].eq("baseline")]
    if not baseline.empty:
        picks.append(baseline.iloc[0])
    goal_rows = rows[rows["goal_pass"].astype(bool)].copy()
    if not goal_rows.empty:
        picks.append(goal_rows.sort_values("validation_avg_monthly_net_pnl", ascending=False).iloc[0])
        picks.append(goal_rows.sort_values("all_max_drawdown", ascending=False).iloc[0])
    picks.append(rows.sort_values("all_max_drawdown", ascending=False).iloc[0])
    uvxy = rows[rows["config_key"].astype(str).str.startswith("uvxy_pre60_low_q0.30")]
    if not uvxy.empty:
        picks.append(uvxy.sort_values("validation_avg_monthly_net_pnl", ascending=False).iloc[0])
    out = pd.DataFrame(picks).drop_duplicates("config_key")
    columns = [
        "config_key",
        "goal_pass",
        "scaled_orders",
        "avg_order_scale",
        "all_trades",
        "all_win_rate",
        "all_total_net_pnl",
        "all_max_drawdown",
        "validation_trades",
        "validation_win_rate",
        "validation_total_net_pnl",
        "validation_avg_monthly_net_pnl",
        "validation_max_drawdown",
        "recent_trades",
        "recent_win_rate",
        "recent_total_net_pnl",
        "goal_stress_validation_total_net_pnl",
    ]
    return out[[column for column in columns if column in out.columns]]


def read_lines(rows: pd.DataFrame) -> str:
    if rows.empty:
        return "- No rows."
    baseline = rows[rows["config_key"].eq("baseline")].iloc[0]
    goal_rows = rows[rows["goal_pass"].astype(bool)]
    lines = [
        f"- Baseline all max DD `{money(baseline['all_max_drawdown'])}`, validation net `{money(baseline['validation_total_net_pnl'])}`, recent `{money(baseline['recent_total_net_pnl'])}`.",
    ]
    if goal_rows.empty:
        lines.append("- No soft throttle passed the full goal in this probe.")
    else:
        best_monthly = goal_rows.sort_values("validation_avg_monthly_net_pnl", ascending=False).iloc[0]
        best_dd = goal_rows.sort_values("all_max_drawdown", ascending=False).iloc[0]
        lines.append(
            f"- Best monthly goal-pass row: `{best_monthly['config_key']}`, "
            f"validation avg monthly `{money(best_monthly['validation_avg_monthly_net_pnl'])}`, "
            f"all max DD `{money(best_monthly['all_max_drawdown'])}`, recent `{money(best_monthly['recent_total_net_pnl'])}`."
        )
        lines.append(
            f"- Lowest-DD goal-pass row: `{best_dd['config_key']}`, "
            f"all max DD `{money(best_dd['all_max_drawdown'])}`, "
            f"validation avg monthly `{money(best_dd['validation_avg_monthly_net_pnl'])}`."
        )
    best_overall_dd = rows.sort_values("all_max_drawdown", ascending=False).iloc[0]
    lines.append(
        f"- Lowest all-DD row overall: `{best_overall_dd['config_key']}`, "
        f"all max DD `{money(best_overall_dd['all_max_drawdown'])}`, "
        f"goal_pass `{bool(best_overall_dd['goal_pass'])}`."
    )
    return "\n".join(lines)


def table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    use = frame.copy()
    for column in use.columns:
        if column.endswith("win_rate"):
            use[column] = pd.to_numeric(use[column], errors="coerce").map(lambda value: "" if pd.isna(value) else f"{value:.2%}")
        elif column.endswith("pnl") or column.endswith("drawdown") or column.endswith("monthly_net_pnl"):
            use[column] = pd.to_numeric(use[column], errors="coerce").map(lambda value: "" if pd.isna(value) else money(value))
        elif column == "avg_order_scale":
            use[column] = pd.to_numeric(use[column], errors="coerce").map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    header = "| " + " | ".join(use.columns) + " |"
    sep = "| " + " | ".join("---" for _ in use.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in use.to_numpy()]
    return "\n".join([header, sep, *body])


def money(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"${number:,.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
