from __future__ import annotations

import argparse
import json
import math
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
from scan_tqqq_current_extended_context_fast_overlay import (  # noqa: E402
    apply_scale_full_limit_low_patient_1c,
)
from scan_tqqq_current_extended_context_gates import DEFAULT_DATA, DEFAULT_ORDERS, load_orders  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import FillScenario, replay_orders  # noqa: E402


DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_hard_stress_loser_diagnostics_polygon_refresh_20260628_v1"

CAUSAL_PREFIXES = (
    "vwap_",
    "ema_",
    "volume_",
    "session_",
    "prev_",
    "qqq_",
    "spy_",
    "uvxy_",
    "x_",
    "tqqq_pre",
    "tqqq_prior",
    "qqq_path_",
    "spy_path_",
    "tqqq_path_",
    "uvxy_path_",
    "wf_",
    "signal_",
    "limit_",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose current TQQQ hard-stress losing fills by signal-time and path features."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fill-through-cents", type=float, default=3.0)
    parser.add_argument("--exit-adverse-cents", type=float, default=5.0)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--min-feature-count", type=int, default=18)
    parser.add_argument("--top-n", type=int, default=40)
    args = parser.parse_args(argv)
    args.limit_policy = "scale_full_limit_low_patient_1c"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    orders = load_orders(args.orders, sessions)
    placed = apply_scale_full_limit_low_patient_1c(orders)
    scenario = FillScenario(float(args.fill_through_cents), 100.0, 1.0, float(args.exit_adverse_cents))
    trades, fill_audit = replay_orders(placed, sessions, args, scenario)
    if not trades:
        raise RuntimeError("No trades produced for loser diagnostics")

    enriched = enrich_trades(pd.DataFrame(trades), placed, sessions)
    effects = feature_effects(enriched, split_date=split_date, min_count=int(args.min_feature_count))
    probes = threshold_probes(enriched, split_date=split_date, min_trades=12)

    trades_csv = args.out_dir / "hard_stress_loser_trade_diagnostics.csv"
    effects_csv = args.out_dir / "hard_stress_loser_feature_effects.csv"
    probes_csv = args.out_dir / "hard_stress_loser_threshold_probe.csv"
    summary_json = args.out_dir / "hard_stress_loser_diagnostics_summary.json"
    report_path = args.out_dir / "hard_stress_loser_diagnostics_report.md"
    enriched.to_csv(trades_csv, index=False)
    effects.to_csv(effects_csv, index=False)
    probes.to_csv(probes_csv, index=False)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "scenario": scenario.key,
        "fill_audit": fill_audit,
        "trade_counts": scope_counts(enriched, split_date, recent_start),
        "top_causal_effects": effects[effects["causal_for_entry"]].head(int(args.top_n)).to_dict("records"),
        "top_path_effects": effects[~effects["causal_for_entry"]].head(int(args.top_n)).to_dict("records"),
        "top_threshold_probes": probes.head(int(args.top_n)).to_dict("records"),
        "audit": {
            "selected_orders_only": True,
            "no_retraining_or_reselection": True,
            "diagnostic_only": True,
            "threshold_probes_are_in_sample_not_promotable": True,
            "path_features_after_signal_are_not_entry_causal": True,
            "fill_search_starts_signal_index_plus_one": True,
            "no_future_function_added_to_strategy": True,
        },
        "outputs": {
            "trades_csv": str(trades_csv),
            "effects_csv": str(effects_csv),
            "probes_csv": str(probes_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def enrich_trades(trades: pd.DataFrame, orders: pd.DataFrame, sessions: dict[str, Any]) -> pd.DataFrame:
    trade_frame = trades.copy()
    trade_frame["session_date"] = trade_frame["session_date"].astype(str)
    order_frame = orders.copy()
    order_frame["session_date"] = order_frame["session_date"].astype(str)
    order_frame["_join_key"] = order_frame.apply(
        lambda row: f"{row['session_date']}|{int(row['signal_index'])}|{row['side']}", axis=1
    )
    order_by_key = order_frame.drop_duplicates("_join_key").set_index("_join_key")

    rows: list[dict[str, Any]] = []
    for trade in trade_frame.to_dict("records"):
        key = f"{trade['session_date']}|{int(trade['signal_index'])}|{trade['side']}"
        order = order_by_key.loc[key].to_dict() if key in order_by_key.index else {}
        session = sessions[str(trade["session_date"])]
        signal_index = int(trade["signal_index"])
        entry_index = int(trade["entry_index"])
        row = dict(order)
        row.update({f"trade_{k}": v for k, v in trade.items()})
        row["is_win"] = float(trade["net_pnl"]) > 0.0
        row["is_loss"] = float(trade["net_pnl"]) <= 0.0
        row.update(signal_bar_features(session, signal_index))
        row.update(post_signal_path_features(session, trade, horizons=(1, 2, 3, 5)))
        row["signal_to_entry_bars"] = max(0, entry_index - signal_index)
        rows.append(row)
    return pd.DataFrame(rows)


def signal_bar_features(session: Any, index: int) -> dict[str, Any]:
    open_price = finite_float(session.open[index])
    high = finite_float(session.high[index])
    low = finite_float(session.low[index])
    close = finite_float(session.close[index])
    volume = finite_float(session.volume[index]) if session.volume is not None else math.nan
    bar_range = high - low if high is not None and low is not None else math.nan
    close_pos = (close - low) / bar_range if close is not None and low is not None and bar_range and bar_range > 0 else math.nan
    upper_wick = high - max(open_price, close) if None not in (open_price, high, close) else math.nan
    lower_wick = min(open_price, close) - low if None not in (open_price, low, close) else math.nan
    return {
        "signal_bar_range_pct": safe_div(bar_range, close),
        "signal_bar_body_pct": safe_div(abs(close - open_price), close) if None not in (open_price, close) else math.nan,
        "signal_bar_close_pos": close_pos,
        "signal_bar_upper_wick_pct": safe_div(upper_wick, close),
        "signal_bar_lower_wick_pct": safe_div(lower_wick, close),
        "signal_bar_upper_wick_to_range": safe_div(upper_wick, bar_range),
        "signal_bar_lower_wick_to_range": safe_div(lower_wick, bar_range),
        "signal_bar_volume": volume,
    }


def post_signal_path_features(session: Any, trade: dict[str, Any], horizons: tuple[int, ...]) -> dict[str, Any]:
    side = str(trade["side"])
    signal_index = int(trade["signal_index"])
    entry = float(trade["entry"])
    out: dict[str, Any] = {}
    for horizon in horizons:
        start = signal_index + 1
        end = min(len(session) - 1, signal_index + horizon)
        if start > end:
            high = low = close = math.nan
        else:
            highs = [float(session.high[idx]) for idx in range(start, end + 1)]
            lows = [float(session.low[idx]) for idx in range(start, end + 1)]
            high = max(highs)
            low = min(lows)
            close = float(session.close[end])
        if side == "short":
            adverse = high - entry
            favorable = entry - low
            close_move = entry - close
        else:
            adverse = entry - low
            favorable = high - entry
            close_move = close - entry
        out[f"post{horizon}_adverse_cents"] = round(adverse * 100.0, 6)
        out[f"post{horizon}_favorable_cents"] = round(favorable * 100.0, 6)
        out[f"post{horizon}_net_favorable_cents"] = round(close_move * 100.0, 6)
    return out


def feature_effects(frame: pd.DataFrame, *, split_date: str, min_count: int) -> pd.DataFrame:
    validation = frame[frame["session_date"].astype(str) >= split_date].copy()
    rows: list[dict[str, Any]] = []
    for column in validation.columns:
        if column in {"is_win", "is_loss"} or column.startswith("trade_"):
            continue
        values = pd.to_numeric(validation[column], errors="coerce").replace([math.inf, -math.inf], math.nan)
        if values.notna().sum() < min_count or values.nunique(dropna=True) < 4:
            continue
        wins = values[validation["is_win"].astype(bool)]
        losses = values[validation["is_loss"].astype(bool)]
        if wins.notna().sum() < 3 or losses.notna().sum() < 3:
            continue
        all_iqr = values.quantile(0.75) - values.quantile(0.25)
        median_gap = float(wins.median() - losses.median())
        effect = median_gap / all_iqr if all_iqr and math.isfinite(all_iqr) and abs(all_iqr) > 1e-12 else math.nan
        rows.append(
            {
                "feature": column,
                "causal_for_entry": is_causal_feature(column),
                "count": int(values.notna().sum()),
                "win_count": int(wins.notna().sum()),
                "loss_count": int(losses.notna().sum()),
                "win_median": float(wins.median()),
                "loss_median": float(losses.median()),
                "median_gap_win_minus_loss": median_gap,
                "iqr": float(all_iqr) if math.isfinite(all_iqr) else math.nan,
                "abs_iqr_effect": abs(effect) if math.isfinite(effect) else math.nan,
                "direction_hint": "higher_in_winners" if median_gap > 0 else "lower_in_winners",
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["causal_for_entry", "abs_iqr_effect"], ascending=[False, False]).reset_index(drop=True)


def threshold_probes(frame: pd.DataFrame, *, split_date: str, min_trades: int) -> pd.DataFrame:
    validation = frame[frame["session_date"].astype(str) >= split_date].copy()
    rows: list[dict[str, Any]] = []
    total_net = float(validation["trade_net_pnl"].sum())
    for column in validation.columns:
        if not is_causal_feature(column) or column.startswith("trade_"):
            continue
        values = pd.to_numeric(validation[column], errors="coerce").replace([math.inf, -math.inf], math.nan)
        values = values.dropna()
        if len(values) < min_trades or values.nunique() < 4:
            continue
        for quantile in (0.20, 0.35, 0.50, 0.65, 0.80):
            threshold = float(values.quantile(quantile))
            for direction in ("ge", "le"):
                if direction == "ge":
                    subset = validation[pd.to_numeric(validation[column], errors="coerce") >= threshold]
                else:
                    subset = validation[pd.to_numeric(validation[column], errors="coerce") <= threshold]
                if len(subset) < min_trades:
                    continue
                win_rate = float((subset["trade_net_pnl"] > 0.0).mean())
                net = float(subset["trade_net_pnl"].sum())
                rows.append(
                    {
                        "feature": column,
                        "direction": direction,
                        "quantile": quantile,
                        "threshold": threshold,
                        "trades": int(len(subset)),
                        "win_rate": win_rate,
                        "net_pnl": net,
                        "avg_net_pnl": float(subset["trade_net_pnl"].mean()),
                        "removed_trades": int(len(validation) - len(subset)),
                        "removed_net_pnl": total_net - net,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["sample_ok"] = out["trades"] >= 30
    out["win_minus_baseline"] = out["win_rate"] - float((validation["trade_net_pnl"] > 0.0).mean())
    return out.sort_values(["sample_ok", "win_rate", "net_pnl", "trades"], ascending=[False, False, False, False]).reset_index(
        drop=True
    )


def scope_counts(frame: pd.DataFrame, split_date: str, recent_start: date) -> dict[str, dict[str, Any]]:
    out = {}
    scopes = {
        "all": frame,
        "validation": frame[frame["session_date"].astype(str) >= split_date],
        "recent": frame[frame["session_date"].apply(lambda raw: date.fromisoformat(str(raw)) >= recent_start)],
    }
    for name, scope in scopes.items():
        out[name] = {
            "trades": int(len(scope)),
            "wins": int((scope["trade_net_pnl"] > 0.0).sum()) if len(scope) else 0,
            "win_rate": float((scope["trade_net_pnl"] > 0.0).mean()) if len(scope) else 0.0,
            "net_pnl": float(scope["trade_net_pnl"].sum()) if len(scope) else 0.0,
        }
    return out


def is_causal_feature(column: str) -> bool:
    if column.startswith("post"):
        return False
    if column.startswith("signal_to_entry"):
        return False
    return column.startswith(CAUSAL_PREFIXES)


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def safe_div(numerator: float | None, denominator: float | None) -> float:
    if numerator is None or denominator is None or not denominator:
        return math.nan
    try:
        out = float(numerator) / float(denominator)
    except Exception:
        return math.nan
    return out if math.isfinite(out) else math.nan


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Hard-Stress Loser Diagnostics",
        "",
        "## Summary",
        "",
        f"- scenario: `{summary['scenario']}`",
        f"- selected orders: `{summary['orders']}`",
        f"- no retraining or reselection: `{summary['audit']['no_retraining_or_reselection']}`",
        f"- diagnostic only: `{summary['audit']['diagnostic_only']}`",
        "",
        "## Trade Counts",
        "",
        "| scope | trades | win | net |",
        "|---|---:|---:|---:|",
    ]
    for scope, row in summary["trade_counts"].items():
        lines.append(f"| {scope} | {row['trades']} | {row['win_rate']:.1%} | ${row['net_pnl']:,.2f} |")
    lines.extend(
        [
            "",
            "## Top Causal Feature Separations",
            "",
            "| rank | feature | winner median | loser median | effect | hint |",
            "|---:|---|---:|---:|---:|---|",
        ]
    )
    for idx, row in enumerate(summary["top_causal_effects"][:20], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | {row['win_median']:.6g} | {row['loss_median']:.6g} | "
            f"{row['abs_iqr_effect']:.2f} | `{row['direction_hint']}` |"
        )
    lines.extend(
        [
            "",
            "## Top In-Sample Threshold Probes",
            "",
            "| rank | feature | rule | trades | win | net | removed net |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for idx, row in enumerate(summary["top_threshold_probes"][:20], start=1):
        lines.append(
            f"| {idx} | `{row['feature']}` | `{row['direction']} q{row['quantile']:.2f}` | "
            f"{row['trades']} | {row['win_rate']:.1%} | ${row['net_pnl']:,.2f} | "
            f"${row['removed_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Threshold probes are in-sample diagnostics only; they are not promotion candidates.",
            "- Post-signal path features are excluded from threshold probes because they are not known at order placement.",
            "- Any candidate from this report needs a separate walk-forward scan before it can affect the strategy.",
            "",
            "## Files",
            "",
            f"- trades: `{summary['outputs']['trades_csv']}`",
            f"- feature effects: `{summary['outputs']['effects_csv']}`",
            f"- threshold probes: `{summary['outputs']['probes_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
