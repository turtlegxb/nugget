from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = ROOT_DIR / "data/research/tqqq_snapback_smc_pct_native_retrain_20260629_v1"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_snapback_smc_pct_native_drawdown_diagnosis_20260629_v1"


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose drawdown clusters for pct-native SMC snapback trades.")
    parser.add_argument("--trades", type=Path, default=DEFAULT_RUN_DIR / "multiobjective_top_trades.csv")
    parser.add_argument("--orders", type=Path, default=DEFAULT_RUN_DIR / "multiobjective_top_orders.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    trades = pd.read_csv(args.trades, parse_dates=["entry_time", "exit_time"])
    orders = pd.read_csv(args.orders)
    joined = match_trades_to_orders(trades, orders)
    joined = enrich_trades(joined, args.initial_capital)

    daily = daily_pnl(joined, args.initial_capital)
    monthly = monthly_pnl(joined)
    drawdown = drawdown_window(joined, args.initial_capital)
    dd_trades = joined.iloc[drawdown["start_trade_index"] : drawdown["end_trade_index"] + 1].copy()

    feature_contrast = build_feature_contrast(joined, dd_trades)
    bucket = build_bucket_summary(joined)

    joined_path = args.out_dir / "pctclip_top_joined_trades.csv"
    daily_path = args.out_dir / "pctclip_top_daily_pnl.csv"
    monthly_path = args.out_dir / "pctclip_top_monthly_pnl.csv"
    dd_path = args.out_dir / "pctclip_top_drawdown_window_trades.csv"
    contrast_path = args.out_dir / "pctclip_top_feature_contrast.csv"
    bucket_path = args.out_dir / "pctclip_top_bucket_summary.csv"
    report_path = args.out_dir / "pctclip_top_drawdown_diagnosis.md"

    joined.to_csv(joined_path, index=False)
    daily.to_csv(daily_path, index=False)
    monthly.to_csv(monthly_path, index=False)
    dd_trades.to_csv(dd_path, index=False)
    feature_contrast.to_csv(contrast_path, index=False)
    bucket.to_csv(bucket_path, index=False)

    summary = {
        "trades": int(len(joined)),
        "matched_trades": int(joined["matched_order"].sum()),
        "total_net_pnl": round(float(joined["net_pnl"].sum()), 6),
        "win_rate": round(float((joined["net_pnl"] > 0).mean()), 6) if len(joined) else 0.0,
        "max_drawdown": round(float(drawdown["max_drawdown"]), 6),
        "drawdown_start_date": drawdown["start_date"],
        "drawdown_end_date": drawdown["end_date"],
        "drawdown_trades": int(len(dd_trades)),
        "drawdown_net_pnl": round(float(dd_trades["net_pnl"].sum()), 6),
        "drawdown_win_rate": round(float((dd_trades["net_pnl"] > 0).mean()), 6) if len(dd_trades) else 0.0,
        "worst_month": monthly.sort_values("net_pnl").head(1).to_dict("records"),
        "worst_days": daily.sort_values("net_pnl").head(10).to_dict("records"),
        "outputs": {
            "joined_trades": str(joined_path),
            "daily_pnl": str(daily_path),
            "monthly_pnl": str(monthly_path),
            "drawdown_trades": str(dd_path),
            "feature_contrast": str(contrast_path),
            "bucket_summary": str(bucket_path),
            "report": str(report_path),
        },
    }
    report_path.write_text(render_report(summary, monthly, daily, dd_trades, feature_contrast, bucket), encoding="utf-8")
    (args.out_dir / "pctclip_top_drawdown_diagnosis_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def match_trades_to_orders(trades: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()
    orders["session_date"] = orders["session_date"].astype(str)
    orders["label_fill_index"] = pd.to_numeric(orders["label_fill_index"], errors="coerce").fillna(-1).astype(int)
    orders["label_exit_index"] = pd.to_numeric(orders["label_exit_index"], errors="coerce").fillna(-1).astype(int)
    orders["limit_price"] = pd.to_numeric(orders["limit_price"], errors="coerce").round(6)
    orders["_order_row"] = np.arange(len(orders))
    orders = orders.sort_values(["session_date", "signal_index", "limit_price", "entry_timeout_bars", "variant"]).reset_index(drop=True)

    matched_rows: list[dict[str, Any]] = []
    used_order_rows: set[int] = set()
    order_by_session = {key: frame.copy() for key, frame in orders.groupby("session_date", sort=False)}
    for _, trade in trades.sort_values(["session_date", "entry_index", "exit_index"]).iterrows():
        session_date = str(trade["session_date"])
        frame = order_by_session.get(session_date, pd.DataFrame())
        if frame.empty:
            matched_rows.append({**trade.to_dict(), "matched_order": False})
            continue
        entry = round(float(trade["entry"]), 6)
        candidates = frame[
            (frame["label_fill_index"] == int(trade["entry_index"]))
            & (frame["label_exit_index"] == int(trade["exit_index"]))
            & (frame["limit_price"].round(6) == entry)
            & (~frame["_order_row"].isin(used_order_rows))
        ].copy()
        if candidates.empty:
            candidates = frame[
                (frame["label_fill_index"] == int(trade["entry_index"]))
                & (frame["limit_price"].round(6) == entry)
                & (~frame["_order_row"].isin(used_order_rows))
            ].copy()
        if candidates.empty:
            matched_rows.append({**trade.to_dict(), "matched_order": False})
            continue
        order = candidates.iloc[0].to_dict()
        used_order_rows.add(int(order["_order_row"]))
        merged = {**{f"trade_{key}": value for key, value in trade.to_dict().items()}, **order}
        for key, value in trade.to_dict().items():
            merged[key] = value
        merged["matched_order"] = True
        matched_rows.append(merged)
    return pd.DataFrame(matched_rows)


def enrich_trades(frame: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    out = frame.copy()
    out["session_date"] = out["session_date"].astype(str)
    out["entry_time"] = pd.to_datetime(out["entry_time"], utc=True)
    out["exit_time"] = pd.to_datetime(out["exit_time"], utc=True)
    out["entry_time_et"] = out["entry_time"].dt.tz_convert("America/New_York")
    out["entry_minute"] = out["entry_time_et"].dt.hour * 60 + out["entry_time_et"].dt.minute
    out["entry_time_bucket_30m"] = out["entry_minute"].map(lambda value: bucket_label(int(value), 30))
    out["month"] = out["session_date"].str.slice(0, 7)
    out["net_pnl"] = pd.to_numeric(out["net_pnl"], errors="coerce").fillna(0.0)
    out["cum_net_pnl"] = out["net_pnl"].cumsum()
    out["equity_calc"] = float(initial_capital) + out["cum_net_pnl"]
    out["peak_equity_calc"] = out["equity_calc"].cummax().clip(lower=float(initial_capital))
    out["drawdown_calc"] = out["equity_calc"] - out["peak_equity_calc"]
    out["is_win"] = out["net_pnl"] > 0
    out["offset_cents"] = out.get("variant", pd.Series("", index=out.index)).astype(str).map(extract_offset_cents)
    out["timeout_bars"] = pd.to_numeric(out.get("entry_timeout_bars", np.nan), errors="coerce")
    return out


def drawdown_window(frame: pd.DataFrame, initial_capital: float) -> dict[str, Any]:
    if frame.empty:
        return {
            "max_drawdown": 0.0,
            "start_trade_index": 0,
            "end_trade_index": 0,
            "start_date": "",
            "end_date": "",
        }
    equity = frame["equity_calc"].to_numpy(dtype=float)
    peaks = np.maximum.accumulate(np.maximum(equity, float(initial_capital)))
    drawdowns = equity - peaks
    end = int(np.argmin(drawdowns))
    peak_value = peaks[end]
    peak_candidates = np.where(np.r_[float(initial_capital), equity[: end + 1]] >= peak_value - 1e-9)[0]
    peak_position = int(peak_candidates[0]) if len(peak_candidates) else 0
    start = max(0, peak_position)
    if start > 0:
        start -= 1
    return {
        "max_drawdown": float(drawdowns[end]),
        "start_trade_index": int(start),
        "end_trade_index": int(end),
        "start_date": str(frame.iloc[start]["session_date"]),
        "end_date": str(frame.iloc[end]["session_date"]),
    }


def daily_pnl(frame: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    daily = (
        frame.groupby("session_date", as_index=False)
        .agg(
            trade_count=("net_pnl", "size"),
            net_pnl=("net_pnl", "sum"),
            win_rate=("is_win", "mean"),
            stop_count=("outcome", lambda value: int((value == "stop").sum())),
            target_count=("outcome", lambda value: int((value == "target").sum())),
            time_count=("outcome", lambda value: int((value == "time_exit").sum())),
        )
        .sort_values("session_date")
        .reset_index(drop=True)
    )
    daily["cum_net_pnl"] = daily["net_pnl"].cumsum()
    daily["equity"] = float(initial_capital) + daily["cum_net_pnl"]
    daily["peak_equity"] = daily["equity"].cummax().clip(lower=float(initial_capital))
    daily["drawdown"] = daily["equity"] - daily["peak_equity"]
    return daily


def monthly_pnl(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    return (
        frame.groupby("month", as_index=False)
        .agg(
            trade_count=("net_pnl", "size"),
            net_pnl=("net_pnl", "sum"),
            win_rate=("is_win", "mean"),
            stop_count=("outcome", lambda value: int((value == "stop").sum())),
            target_count=("outcome", lambda value: int((value == "target").sum())),
            time_count=("outcome", lambda value: int((value == "time_exit").sum())),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )


def build_feature_contrast(frame: pd.DataFrame, dd_trades: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or dd_trades.empty:
        return pd.DataFrame()
    compare_mask = frame.index.isin(dd_trades.index)
    feature_columns = candidate_numeric_features(frame)
    rows = []
    for column in feature_columns:
        dd_values = pd.to_numeric(frame.loc[compare_mask, column], errors="coerce").dropna()
        other_values = pd.to_numeric(frame.loc[~compare_mask, column], errors="coerce").dropna()
        loss_values = pd.to_numeric(frame.loc[frame["net_pnl"] <= 0, column], errors="coerce").dropna()
        win_values = pd.to_numeric(frame.loc[frame["net_pnl"] > 0, column], errors="coerce").dropna()
        if len(dd_values) < 3 or len(other_values) < 3:
            continue
        pooled = pd.to_numeric(frame[column], errors="coerce").dropna()
        std = float(pooled.std(ddof=0)) if len(pooled) else 0.0
        median_diff = float(dd_values.median() - other_values.median())
        loss_win_diff = float(loss_values.median() - win_values.median()) if len(loss_values) and len(win_values) else 0.0
        rows.append(
            {
                "feature": column,
                "dd_median": float(dd_values.median()),
                "other_median": float(other_values.median()),
                "dd_minus_other_median": median_diff,
                "dd_minus_other_z": median_diff / std if std > 1e-12 else 0.0,
                "loss_median": float(loss_values.median()) if len(loss_values) else math.nan,
                "win_median": float(win_values.median()) if len(win_values) else math.nan,
                "loss_minus_win_median": loss_win_diff,
                "loss_minus_win_z": loss_win_diff / std if std > 1e-12 else 0.0,
                "dd_count": int(len(dd_values)),
                "other_count": int(len(other_values)),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["importance_abs"] = out["dd_minus_other_z"].abs() + 0.5 * out["loss_minus_win_z"].abs()
    return out.sort_values("importance_abs", ascending=False).reset_index(drop=True)


def candidate_numeric_features(frame: pd.DataFrame) -> list[str]:
    prefixes = (
        "ml_",
        "smc_",
        "qqq_",
        "uvxy_",
        "tqqq_",
        "x_",
        "norm_",
        "rth_",
    )
    keep = {
        "minute",
        "entry_minute",
        "entry_timeout_bars",
        "offset_cents",
        "limit_price",
        "vwap_distance_pct",
        "ema_diff_pct",
        "volume_ratio",
        "session_move_pct",
        "prev_5_move_pct",
        "wf_target_per_share",
        "wf_stop_per_share",
    }
    blocked = {
        "net_pnl",
        "equity_before",
        "equity_after",
        "equity_calc",
        "cum_net_pnl",
        "drawdown_calc",
        "peak_equity_calc",
        "label_net_per_share",
        "label_gross_per_share",
        "label_stressed_net_per_share",
    }
    columns: list[str] = []
    for column in frame.columns:
        if column in blocked:
            continue
        if column in keep or column.startswith(prefixes):
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().sum() >= 20 and values.nunique(dropna=True) > 1:
                columns.append(column)
    return columns


def build_bucket_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name in ["month", "entry_time_bucket_30m", "outcome", "timeout_bars", "offset_cents"]:
        if name in frame.columns:
            rows.extend(bucket_rows(frame, name))
    for name in [
        "ml_score",
        "ml_win_probability",
        "ml_mae",
        "ml_mfe_mae_margin",
        "x_path_pre60_risk_on_pct",
        "uvxy_path_pre60_return_pct",
        "qqq_ret_std_15",
        "uvxy_ret_std_15",
        "smc_session_close_pos",
        "smc_roll60_close_pos",
        "smc_sweep_low20_depth_by_range",
    ]:
        if name not in frame.columns:
            continue
        values = pd.to_numeric(frame[name], errors="coerce")
        if values.notna().sum() < 20 or values.nunique(dropna=True) < 4:
            continue
        try:
            bucketed = pd.qcut(values, q=4, duplicates="drop")
        except ValueError:
            continue
        temp = frame.copy()
        temp[f"{name}_quartile"] = bucketed.astype(str)
        rows.extend(bucket_rows(temp, f"{name}_quartile", source_feature=name))
    return pd.DataFrame(rows).sort_values(["net_pnl", "trade_count"], ascending=[True, False]).reset_index(drop=True)


def bucket_rows(frame: pd.DataFrame, column: str, *, source_feature: str | None = None) -> list[dict[str, Any]]:
    rows = []
    for value, group in frame.groupby(column, dropna=False):
        if len(group) == 0:
            continue
        rows.append(
            {
                "bucket_type": source_feature or column,
                "bucket": str(value),
                "trade_count": int(len(group)),
                "net_pnl": round(float(group["net_pnl"].sum()), 6),
                "win_rate": round(float((group["net_pnl"] > 0).mean()), 6),
                "avg_net_pnl": round(float(group["net_pnl"].mean()), 6),
                "stop_count": int((group["outcome"] == "stop").sum()) if "outcome" in group else 0,
                "target_count": int((group["outcome"] == "target").sum()) if "outcome" in group else 0,
                "time_count": int((group["outcome"] == "time_exit").sum()) if "outcome" in group else 0,
            }
        )
    return rows


def render_report(
    summary: dict[str, Any],
    monthly: pd.DataFrame,
    daily: pd.DataFrame,
    dd_trades: pd.DataFrame,
    feature_contrast: pd.DataFrame,
    bucket: pd.DataFrame,
) -> str:
    lines = [
        "# Pctclip Top Drawdown Diagnosis",
        "",
        "## Summary",
        "",
        f"- trades: `{summary['trades']}`; matched orders: `{summary['matched_trades']}`",
        f"- total net: `${summary['total_net_pnl']:,.2f}`; win rate: `{summary['win_rate']:.2%}`",
        f"- max drawdown: `${summary['max_drawdown']:,.2f}` from `{summary['drawdown_start_date']}` to `{summary['drawdown_end_date']}`",
        f"- drawdown-window trades: `{summary['drawdown_trades']}`; net: `${summary['drawdown_net_pnl']:,.2f}`; win: `{summary['drawdown_win_rate']:.2%}`",
        "",
        "## Worst Months",
        "",
        table(monthly.sort_values("net_pnl").head(8), ["month", "trade_count", "win_rate", "net_pnl", "stop_count", "target_count", "time_count"]),
        "",
        "## Worst Days",
        "",
        table(daily.sort_values("net_pnl").head(10), ["session_date", "trade_count", "win_rate", "net_pnl", "drawdown", "stop_count", "target_count", "time_count"]),
        "",
        "## Drawdown Window Trades",
        "",
        table(
            dd_trades[
                [
                    "session_date",
                    "entry_time_et",
                    "entry",
                    "exit",
                    "net_pnl",
                    "outcome",
                    "entry_time_bucket_30m",
                    "ml_score",
                    "ml_win_probability",
                    "ml_mae",
                    "x_path_pre60_risk_on_pct",
                    "uvxy_path_pre60_return_pct",
                ]
            ].head(40),
            [
                "session_date",
                "entry_time_et",
                "entry",
                "exit",
                "net_pnl",
                "outcome",
                "entry_time_bucket_30m",
                "ml_score",
                "ml_win_probability",
                "ml_mae",
                "x_path_pre60_risk_on_pct",
                "uvxy_path_pre60_return_pct",
            ],
        ),
        "",
        "## Feature Contrast",
        "",
        "Largest differences compare the max-drawdown window against all other trades, with loser-vs-winner shown as a secondary check.",
        "",
        table(
            feature_contrast.head(20),
            [
                "feature",
                "dd_median",
                "other_median",
                "dd_minus_other_z",
                "loss_median",
                "win_median",
                "loss_minus_win_z",
            ],
        ),
        "",
        "## Worst Buckets",
        "",
        table(bucket.head(30), ["bucket_type", "bucket", "trade_count", "win_rate", "net_pnl", "avg_net_pnl", "stop_count", "target_count", "time_count"]),
        "",
        "## Outputs",
        "",
    ]
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows._"
    use = frame[[column for column in columns if column in frame.columns]].copy()
    header = "| " + " | ".join(use.columns) + " |"
    sep = "| " + " | ".join("---" for _ in use.columns) + " |"
    rows = [header, sep]
    for _, row in use.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value).replace("|", "/"))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def bucket_label(minute: int, width: int) -> str:
    start = (minute // width) * width
    end = start + width
    return f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"


def extract_offset_cents(value: str) -> float:
    match = re.search(r"off(\d+)c", str(value))
    return float(match.group(1)) if match else math.nan


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
