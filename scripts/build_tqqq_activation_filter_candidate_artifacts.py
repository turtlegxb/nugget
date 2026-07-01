from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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
from scan_tqqq_extended_activation_filters import (  # noqa: E402
    BASE_CONTEXT,
    BASE_SIGNAL_NAME,
    build_fast_context_flags,
    find_signal_spec,
)
from scan_tqqq_extended_open_triggers import Candidate, precompute_signals, simulate_candidate  # noqa: E402
from stress_tqqq_limit_fill_manufacturing import flatten_metrics, summarize_scopes  # noqa: E402
from walkforward_limit_path_selector import round_cent  # noqa: E402


DEFAULT_DATA = (
    ROOT_DIR
    / "data/research/tqqq_polygon_latest_day_refresh_20260627_v1"
    / "tqqq_1m_730d_polygon_refresh.csv"
)
DEFAULT_EXTENDED_FEATURES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = (
    ROOT_DIR
    / "data/research/tqqq_extended_activation_filter_selected_candidates_polygon_refresh_20260627_v1"
)


@dataclass(frozen=True)
class SelectedActivation:
    label: str
    feature: str
    direction: str
    quantile: float

    @property
    def context_name(self) -> str:
        return f"{self.feature}_{self.direction}_pastq{self.quantile:.2f}"

    @property
    def composite_name(self) -> str:
        return f"{BASE_CONTEXT['name']}__and__{self.context_name}"

    def context_spec(self) -> dict[str, Any]:
        return {
            "name": self.context_name,
            "feature": self.feature,
            "direction": self.direction,
            "quantile": self.quantile,
        }


SELECTED = [
    SelectedActivation(
        label="priorafter_lowtime_q20",
        feature="tqqq_path_prior_after_low_time_pos",
        direction="high",
        quantile=0.20,
    ),
    SelectedActivation(
        label="uvxy_priorafter_upbar_q20",
        feature="uvxy_path_prior_after_up_bar_ratio",
        direction="high",
        quantile=0.20,
    ),
    SelectedActivation(
        label="spy_pre30_range_not_high_q80",
        feature="spy_path_pre30_range_pct",
        direction="low",
        quantile=0.80,
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Write order/trade/stability artifacts for selected TQQQ activation-filter candidates."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--extended-features", type=Path, default=DEFAULT_EXTENDED_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--entry-timeout-bars", type=int, default=3)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--context-min-history", type=int, default=120)
    parser.add_argument("--context-window", type=int, default=252)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = pd.Timestamp(max(sessions)).date() - pd.Timedelta(days=30)
    session_dates = sorted(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extended = pd.read_csv(args.extended_features).sort_values("session_date").reset_index(drop=True)
    extended["session_date"] = extended["session_date"].astype(str)
    signal_spec = find_signal_spec(BASE_SIGNAL_NAME)
    signals = precompute_signals(sessions, [signal_spec])[BASE_SIGNAL_NAME]
    context_specs = [BASE_CONTEXT, *(selected.context_spec() for selected in SELECTED)]
    flags, context_audit = build_fast_context_flags(
        extended,
        context_specs,
        session_dates,
        min_history=args.context_min_history,
        window=args.context_window,
    )

    summary_rows: list[dict[str, Any]] = []
    output_map: dict[str, dict[str, str]] = {}
    for selected in SELECTED:
        active_by_date = {
            session_date: bool(flags[BASE_CONTEXT["name"]].get(session_date, False))
            and bool(flags[selected.context_name].get(session_date, False))
            for session_date in session_dates
        }
        gated_signals = [signal for signal in signals if active_by_date.get(str(signal["session_date"]), False)]
        candidate = Candidate(
            signal_spec=signal_spec,
            context_spec={
                "name": selected.composite_name,
                "base_context": BASE_CONTEXT["name"],
                "activation_name": selected.context_name,
                "activation_feature": selected.feature,
                "activation_direction": selected.direction,
                "activation_quantile": selected.quantile,
            },
            target=0.45,
            stop=0.60,
            max_hold=20,
            patient_offset_cents=3.0,
            fill_through_cents=3.0,
            exit_adverse_cents=3.0,
        )
        trades, audit = simulate_candidate(gated_signals, sessions, candidate, args)
        trades = enrich_trades(trades)
        orders = build_orders(gated_signals, selected.composite_name)
        metrics = summarize_scopes(trades, split_date, recent_start, args.initial_capital)
        row = {
            "label": selected.label,
            "activation_feature": selected.feature,
            "activation_direction": selected.direction,
            "activation_quantile": selected.quantile,
            "context_name": selected.composite_name,
            "raw_signals": len(signals),
            "gated_signals": len(gated_signals),
            "activation_pass_sessions": sum(active_by_date.values()),
            **audit,
            **flatten_metrics(metrics),
        }
        summary_rows.append(row)

        trade_path = args.out_dir / f"{selected.label}_trades.csv"
        order_path = args.out_dir / f"{selected.label}_orders.csv"
        monthly_path = args.out_dir / f"{selected.label}_monthly_stability.csv"
        quarterly_path = args.out_dir / f"{selected.label}_quarterly_stability.csv"
        write_rows(trade_path, trades)
        write_rows(order_path, orders)
        stability_rows(trades, "month").to_csv(monthly_path, index=False)
        stability_rows(trades, "quarter").to_csv(quarterly_path, index=False)
        output_map[selected.label] = {
            "trades": str(trade_path),
            "orders": str(order_path),
            "monthly_stability": str(monthly_path),
            "quarterly_stability": str(quarterly_path),
        }

    summary_csv = args.out_dir / "selected_activation_candidate_summary.csv"
    summary_json = args.out_dir / "selected_activation_candidate_summary.json"
    context_csv = args.out_dir / "selected_activation_context_audit.csv"
    report_path = args.out_dir / "selected_activation_candidate_report.md"
    write_rows(summary_csv, summary_rows)
    write_rows(context_csv, context_audit)
    summary = {
        "data": str(args.data),
        "extended_features": str(args.extended_features),
        "out_dir": str(args.out_dir),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "base_signal": BASE_SIGNAL_NAME,
        "base_context": BASE_CONTEXT,
        "audit": {
            "activation_thresholds_use_prior_sessions_only": True,
            "orders_include_all_gated_signals_before_overlap_fill_filtering": True,
            "limit_only_entries": True,
            "no_daily_best_score_quota": True,
        },
        "rows": summary_rows,
        "outputs": {
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "context_audit_csv": str(context_csv),
            "report": str(report_path),
            "candidates": output_map,
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_orders(signals: list[dict[str, Any]], context_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for signal in signals:
        limit_price = round_cent(float(signal["signal_close"]) - 0.03)
        rows.append(
            {
                "strategy_key": context_name,
                "session_date": str(signal["session_date"]),
                "motif": str(signal["family"]),
                "side": str(signal["side"]),
                "signal_index": int(signal["signal_index"]),
                "signal_time": signal["signal_time"],
                "signal_close": round(float(signal["signal_close"]), 6),
                "limit_price": limit_price,
                "entry_timeout_bars": 3,
                "wf_target_per_share": 0.45,
                "wf_stop_per_share": 0.60,
                "wf_max_hold_minutes": 20,
                "wf_failure_exit_minutes": 0,
                "wf_failure_min_favorable": 0.0,
                "wf_lock_trigger": 0.0,
                "wf_lock_profit": 0.0,
                "wf_trail_start": 0.0,
                "wf_trail_distance": 0.0,
                "wf_position_scale": 1.0,
            }
        )
    return rows


def enrich_trades(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched = []
    for trade in trades:
        row = dict(trade)
        row["limit_price"] = row["entry"]
        row["fill_mode"] = "trade_through"
        row["ttl_bars"] = 3
        row["fill_wait_minutes"] = int(row["entry_index"]) - int(row["signal_index"])
        row["points"] = row["net_per_share"]
        enriched.append(row)
    return enriched


def stability_rows(trades: list[dict[str, Any]], period: str) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=["period", "trades", "win_rate", "net_pnl", "avg_pnl", "worst_day", "target_pct", "stop_pct"]
        )
    frame = pd.DataFrame(trades)
    dates = pd.to_datetime(frame["session_date"])
    if period == "month":
        frame["period"] = dates.dt.to_period("M").astype(str)
    elif period == "quarter":
        frame["period"] = dates.dt.to_period("Q").astype(str)
    else:
        raise ValueError(period)
    rows = []
    for key, group in frame.groupby("period", sort=True):
        daily = group.groupby("session_date")["net_pnl"].sum()
        outcomes = group["outcome"].astype(str)
        rows.append(
            {
                "period": key,
                "trades": int(len(group)),
                "win_rate": float((group["net_pnl"] > 0).mean()),
                "net_pnl": float(group["net_pnl"].sum()),
                "avg_pnl": float(group["net_pnl"].mean()),
                "worst_day": float(daily.min()) if not daily.empty else 0.0,
                "target_pct": float(outcomes.eq("target").mean()),
                "stop_pct": float(outcomes.str.contains("stop").mean()),
            }
        )
    return pd.DataFrame(rows)


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Selected Activation Candidates",
        "",
        "## Summary",
        "",
        f"- split date: `{summary['split_date']}`; recent start: `{summary['recent_start']}`",
        f"- base signal: `{summary['base_signal']}`",
        f"- base context: `{summary['base_context']['name']}`",
        "",
        "| label | feature | all trades | all win | all net | valid trades | valid win | valid net | recent net |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| `{row['label']}` | `{row['activation_feature']}` {row['activation_direction']}/{row['activation_quantile']:.2f} | "
            f"{row['all_trades']} | {row['all_win_rate']:.1%} | ${row['all_total_net_pnl']:,.2f} | "
            f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | ${row['validation_total_net_pnl']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- Activation thresholds use rolling prior-session quantiles.",
            "- Order files include all gated signals, so downstream fill stress can replay missed/overlap/liquidity effects.",
            "- Entries remain limit-only and eligible after the signal bar.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
