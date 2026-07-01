from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import validate_tqqq_online_quota1 as q1  # noqa: E402
from mine_tqqq_quota_regime_ml import score_floor_column, select_daily_quota  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows, write_trades  # noqa: E402
from optimize_tqqq_adaptive_exit import (  # noqa: E402
    VARIANTS,
    build_adaptive_events,
    compute_feature_rows as compute_adaptive_feature_rows,
    price_and_enrich as price_adaptive_events,
)
from optimize_tqqq_cutoff_exit_layer import flatten_metrics, goal_checks, simulate_raw_events, summarize  # noqa: E402
from optimize_tqqq_entry_filters import compute_feature_rows as compute_entry_feature_rows  # noqa: E402
from walkforward_tqqq_entry_filters import (  # noqa: E402
    FilterFamily,
    build_walkforward_events,
    fold_result_rows,
    price_and_enrich as price_walkforward_events,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FEATURE_CACHE = ROOT_DIR / "data/research/tqqq_aux_ml_smoke/tqqq_aux_ml_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_online_noquota_validation"
DEFAULT_REFERENCE_FINAL = (
    ROOT_DIR
    / "data/research/tqqq_entry_filter_walkforward/"
    / "touch_risk_balanced_fixed_initial_session_move_pct_ge_rolling_q05_adv0p03_trades.csv"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the current TQQQ candidate with causal online no-quota selection."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--feature-cache", type=Path, default=DEFAULT_FEATURE_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reference-final", type=Path, default=DEFAULT_REFERENCE_FINAL)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--side", default="long")
    parser.add_argument("--source-target", type=float, default=1.00)
    parser.add_argument("--source-stop", type=float, default=0.30)
    parser.add_argument("--source-hold", type=int, default=55)
    parser.add_argument("--score-floor", type=float, default=0.55)
    parser.add_argument("--exec-target", type=float, default=1.00)
    parser.add_argument("--exec-stop", type=float, default=0.30)
    parser.add_argument("--exec-hold", type=int, default=70)
    parser.add_argument("--profit-age", type=int, default=40)
    parser.add_argument("--profit-min-gross", type=float, default=0.20)
    parser.add_argument("--limit-anchor", default="close")
    parser.add_argument("--fill-mode", default="touch")
    parser.add_argument("--ttl-bars", type=int, default=3)
    parser.add_argument("--cutoff-et", default="15:15")
    parser.add_argument("--adverse-per-share", type=float, default=0.03)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--max-iter", type=int, default=160)
    parser.add_argument("--max-leaf-nodes", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2", type=float, default=0.08)
    parser.add_argument("--entry-filter-train-sessions", type=int, default=120)
    parser.add_argument("--entry-filter-test-sessions", type=int, default=20)
    parser.add_argument("--entry-filter-min-train-events", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = q1.load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    session_dates = sorted(sessions)
    date_ord = {session_date: index for index, session_date in enumerate(session_dates)}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scored = q1.build_scored_frame(args, sessions, date_ord, session_dates)
    selected = select_online_noquota(scored, args.score_floor)
    oracle_top1 = select_daily_quota(scored, quota=1, score_floor=args.score_floor)
    oracle_top1["motif"] = "fast_resolution_hindsight_top1"
    oracle_top1["variant"] = "hgb_target_top_per_day"

    write_rows(args.out_dir / "online_noquota_selected_signals.csv", selected.to_dict("records"))
    write_rows(args.out_dir / "hindsight_top1_reference_signals.csv", oracle_top1.to_dict("records"))

    signals = q1.build_execution_signals(selected, sessions)
    oracle_signals = q1.build_execution_signals(oracle_top1, sessions)
    exec_args = q1.build_exec_namespace(args)
    session_regimes = q1.build_session_regimes(sessions)
    cutoff_minutes = q1.parse_et_minutes(args.cutoff_et)
    cutoff_signals = [
        signal for signal in signals if q1.et_minutes(str(signal["signal_time"])) <= cutoff_minutes
    ]

    market_trades = q1.backtest_market_entries(signals, sessions, exec_args, "online_noquota_market")
    oracle_market_trades = q1.backtest_market_entries(
        oracle_signals,
        sessions,
        exec_args,
        "hindsight_top1_market_reference",
    )
    touch_trades, touch_rows, touch_details = q1.backtest_limit_enriched(
        signals,
        sessions,
        exec_args,
        strategy_key="online_noquota_limit_touch_ttl3",
        anchor=args.limit_anchor,
        fill_mode=args.fill_mode,
        ttl_bars=args.ttl_bars,
    )
    cutoff_trades, cutoff_rows, cutoff_details = q1.backtest_limit_enriched(
        cutoff_signals,
        sessions,
        exec_args,
        strategy_key="online_noquota_limit_touch_ttl3_cutoff1515",
        anchor=args.limit_anchor,
        fill_mode=args.fill_mode,
        ttl_bars=args.ttl_bars,
    )

    write_trades(args.out_dir / "online_noquota_market_trades.csv", market_trades)
    write_trades(args.out_dir / "hindsight_top1_market_reference_trades.csv", oracle_market_trades)
    write_rows(args.out_dir / "online_noquota_touch_ttl3_trades.csv", touch_rows)
    write_rows(args.out_dir / "online_noquota_touch_ttl3_fill_details.csv", touch_details)
    write_rows(args.out_dir / "online_noquota_touch_ttl3_cutoff1515_trades.csv", cutoff_rows)
    write_rows(args.out_dir / "online_noquota_touch_ttl3_cutoff1515_fill_details.csv", cutoff_details)

    raw_by_variant = {
        name: simulate_raw_events(cutoff_rows, sessions, spec) for name, spec in VARIANTS.items()
    }
    adaptive_feature_rows = compute_adaptive_feature_rows(cutoff_rows, sessions)
    adaptive_rule = q1.fixed_family_adaptive_rule(adaptive_feature_rows, split_date)
    adaptive_events, adaptive_switch_count = build_adaptive_events(
        raw_by_variant,
        adaptive_feature_rows,
        adaptive_rule,
        split_date,
    )
    adaptive_trades = price_adaptive_events(
        adaptive_events,
        exec_args,
        strategy_key=(
            "online_noquota_touch_ttl3_cutoff1515|risk_balanced_adaptive|"
            f"{adaptive_rule.name}|adv={args.adverse_per_share:.2f}"
        ),
        adverse_per_share=args.adverse_per_share,
        session_regimes=session_regimes,
    )
    write_rows(args.out_dir / "online_noquota_touch_adaptive_risk_adv0p03_trades.csv", adaptive_trades)

    entry_family = FilterFamily("touch_risk_balanced", "session_move_pct", ">=", 0.05)
    entry_feature_rows = compute_entry_feature_rows(adaptive_events, sessions, split_date)
    base_events, rolling_events, fixed_events, folds = build_walkforward_events(
        adaptive_events,
        entry_feature_rows,
        session_dates,
        entry_family,
        train_sessions=args.entry_filter_train_sessions,
        test_sessions=args.entry_filter_test_sessions,
        min_train_events=args.entry_filter_min_train_events,
    )
    fixed_trades = price_walkforward_events(
        fixed_events,
        exec_args,
        strategy_key=(
            "online_noquota_touch_ttl3_cutoff1515|risk_balanced_adaptive|"
            f"{adaptive_rule.name}|fixed_initial_{entry_family.label}|"
            f"adv={args.adverse_per_share:.2f}"
        ),
        adverse_per_share=args.adverse_per_share,
        session_regimes=session_regimes,
    )
    final_path = args.out_dir / "online_noquota_final_fixed_filter_adv0p03_trades.csv"
    write_rows(final_path, fixed_trades)
    write_rows(args.out_dir / "online_noquota_entry_filter_folds.csv", fold_result_rows(folds, "touch_risk_balanced", entry_family))

    rows = build_summary_rows(
        split_date,
        recent_start,
        market_trades=[q1.asdict(trade) for trade in market_trades],
        oracle_market_trades=[q1.asdict(trade) for trade in oracle_market_trades],
        touch_rows=touch_rows,
        cutoff_rows=cutoff_rows,
        adaptive_trades=adaptive_trades,
        fixed_trades=fixed_trades,
    )
    if args.reference_final.exists():
        reference_trades = pd.read_csv(args.reference_final).to_dict("records")
        rows.append(
            layer_result_row(
                "previous_hindsight_reference_final",
                reference_trades,
                split_date,
                recent_start,
                notes="Prior final file; kept only as comparison, not a causal result.",
            )
        )
    write_rows(args.out_dir / "online_noquota_validation_summary.csv", rows)

    review_path = args.out_dir / "online_noquota_final_recent_30d_trade_review.html"
    daily_svg_path = args.out_dir / "online_noquota_final_recent_30d_daily_pnl.svg"
    artifact_summary = generate_review_artifacts(final_path, args.data, review_path, daily_svg_path)

    signal_count_by_day = Counter(str(row.session_date) for row in selected.itertuples())
    selection_stats = {
        "mode": "online no quota",
        "rule": "all intraday candidates whose walk-forward probability is above the train-derived score floor",
        "score_floor": args.score_floor,
        "source_bracket": f"t{args.source_target:.2f}_s{args.source_stop:.2f}_h{args.source_hold}",
        "signals": len(selected),
        "days_with_signals": len(signal_count_by_day),
        "avg_signals_per_signal_day": (
            len(selected) / len(signal_count_by_day) if signal_count_by_day else 0.0
        ),
        "max_signals_per_day": max(signal_count_by_day.values()) if signal_count_by_day else 0,
        "hindsight_top1_reference_signals": len(oracle_top1),
        **signal_overlap(selected, oracle_top1),
    }
    concurrency = {
        "market": max_open_positions([q1.asdict(trade) for trade in market_trades]),
        "touch_ttl3": max_open_positions(touch_rows),
        "touch_ttl3_cutoff1515": max_open_positions(cutoff_rows),
        "adaptive": max_open_positions(adaptive_trades),
        "final": max_open_positions(fixed_trades),
    }
    summary = {
        "data": str(args.data),
        "feature_cache": str(args.feature_cache),
        "out_dir": str(args.out_dir),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "selection": selection_stats,
        "execution": {
            "limit_anchor": args.limit_anchor,
            "fill_mode": args.fill_mode,
            "ttl_bars": args.ttl_bars,
            "cutoff_et": args.cutoff_et,
            "adverse_per_share": args.adverse_per_share,
            "commission_per_share_side": args.commission_per_share_side,
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "capital_overlap_note": (
                "Trades are replayed sequentially with full-notional sizing; overlapping capital usage "
                "is measured but not constrained in this validation."
            ),
        },
        "adaptive_rule": {
            "feature": adaptive_rule.feature,
            "direction": adaptive_rule.direction,
            "quantile": adaptive_rule.quantile,
            "threshold": adaptive_rule.threshold,
            "switch_variant": adaptive_rule.switch_variant,
            "switch_count": adaptive_switch_count,
            "switch_pct": adaptive_switch_count / len(adaptive_events) if adaptive_events else 0.0,
        },
        "entry_filter": {
            "family": entry_family.label,
            "fixed_events": len(fixed_events),
            "base_events_after_warmup": len(base_events),
            "folds": len(folds),
            "first_fixed_threshold": folds[0]["fixed_initial_threshold"] if folds else None,
        },
        "concurrency": concurrency,
        "summary_csv": str(args.out_dir / "online_noquota_validation_summary.csv"),
        "report": str(args.out_dir / "online_noquota_validation_report.md"),
        "final_trades": str(final_path),
        "review": artifact_summary,
        "rows": rows,
    }
    (args.out_dir / "online_noquota_validation_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "online_noquota_validation_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def select_online_noquota(scored: pd.DataFrame, score_floor: float) -> pd.DataFrame:
    floor_col = score_floor_column(score_floor)
    eligible = scored[scored["wf_prob"].notna()].copy()
    eligible = eligible[eligible["wf_prob"] >= eligible[floor_col]].copy()
    selected = eligible.sort_values(
        ["session_date", "entry_index", "wf_prob"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
    selected["motif"] = "fast_resolution_online_noquota"
    selected["variant"] = "hgb_target_all_floor_hits"
    selected["selection"] = f"online_all_floor{score_floor:.2f}"
    return selected


def build_summary_rows(
    split_date: str,
    recent_start: date,
    *,
    market_trades: list[dict[str, Any]],
    oracle_market_trades: list[dict[str, Any]],
    touch_rows: list[dict[str, Any]],
    cutoff_rows: list[dict[str, Any]],
    adaptive_trades: list[dict[str, Any]],
    fixed_trades: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        layer_result_row("hindsight_top1_market_reference", oracle_market_trades, split_date, recent_start),
        layer_result_row("online_noquota_market_overlay", market_trades, split_date, recent_start),
        layer_result_row("online_noquota_touch_ttl3", touch_rows, split_date, recent_start),
        layer_result_row("online_noquota_touch_ttl3_cutoff1515", cutoff_rows, split_date, recent_start),
        layer_result_row("online_noquota_touch_adaptive_risk_adv0.03", adaptive_trades, split_date, recent_start),
        layer_result_row("online_noquota_final_fixed_filter_adv0.03", fixed_trades, split_date, recent_start),
    ]


def layer_result_row(
    layer: str,
    trades: list[dict[str, Any]],
    split_date: str,
    recent_start: date,
    *,
    notes: str = "",
) -> dict[str, Any]:
    metrics = summarize(trades, split_date, recent_start)
    row: dict[str, Any] = {
        "layer": layer,
        "notes": notes,
        "entry_opportunities": len(trades),
        **flatten_metrics(metrics),
    }
    row.update(goal_checks(row))
    return row


def signal_overlap(online: pd.DataFrame, oracle: pd.DataFrame) -> dict[str, Any]:
    online_keys = {(str(row.session_date), int(row.signal_index)) for row in online.itertuples()}
    oracle_keys = {(str(row.session_date), int(row.signal_index)) for row in oracle.itertuples()}
    common = online_keys & oracle_keys
    same_day = {key[0] for key in online_keys} & {key[0] for key in oracle_keys}
    return {
        "same_signal_count": len(common),
        "same_signal_pct_of_online": len(common) / len(online_keys) if online_keys else 0.0,
        "same_signal_pct_of_hindsight": len(common) / len(oracle_keys) if oracle_keys else 0.0,
        "same_day_count": len(same_day),
    }


def max_open_positions(trades: list[dict[str, Any]]) -> dict[str, Any]:
    events_by_day: dict[str, list[tuple[pd.Timestamp, int]]] = {}
    for trade in trades:
        try:
            session_date = str(trade["session_date"])
            entry = pd.Timestamp(str(trade["entry_time"]))
            exit_ = pd.Timestamp(str(trade["exit_time"]))
        except Exception:
            continue
        if pd.isna(entry) or pd.isna(exit_):
            continue
        events_by_day.setdefault(session_date, []).append((entry, 1))
        events_by_day.setdefault(session_date, []).append((exit_, -1))
    max_count = 0
    max_day = ""
    for session_date, events in events_by_day.items():
        open_count = 0
        for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
            open_count += delta
            if open_count > max_count:
                max_count = open_count
                max_day = session_date
    return {"max_open": max_count, "max_open_session_date": max_day}


def generate_review_artifacts(
    final_trades: Path,
    candles: Path,
    review_path: Path,
    daily_svg_path: Path,
) -> dict[str, Any]:
    review_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "generate_recent_trade_review.py"),
        str(final_trades),
        str(candles),
        str(review_path),
        "--title",
        "TQQQ Online No-Quota Final Recent 30d Trade Review",
        "--case-prefix",
        "tqqq_online_noquota",
        "--description",
        "TQQQ online no-quota all eligible signals, close touch TTL3 limit, 15:15 ET cutoff, risk-balanced adaptive exit, fixed-initial entry filter, $0.03/share exit adverse stress.",
    ]
    daily_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "generate_recent_daily_pnl_chart.py"),
        str(final_trades),
        str(candles),
        str(daily_svg_path),
        "--title",
        "TQQQ Online No-Quota Final Recent 30d Daily Net PnL",
    ]
    review = subprocess.run(review_cmd, check=True, capture_output=True, text=True)
    daily = subprocess.run(daily_cmd, check=True, capture_output=True, text=True)
    return {
        "review_html": str(review_path),
        "review_csv": str(review_path.with_suffix(".csv")),
        "daily_pnl_svg": str(daily_svg_path),
        "daily_pnl_csv": str(daily_svg_path.with_suffix(".csv")),
        "review_stdout": json.loads(review.stdout),
        "daily_stdout": json.loads(daily.stdout),
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    selection = summary["selection"]
    lines = [
        "# TQQQ Online No-Quota Validation",
        "",
        "## Conclusion",
        "",
        "- Selection was changed from causal first eligible signal per day to all causal eligible intraday signals.",
        "- This validation measures signal frequency and overlap risk, but does not constrain simultaneous capital usage.",
        "- The hindsight top1 row is shown only as a comparison.",
        "",
        "## Selection",
        "",
        f"- online no-quota signals: {selection['signals']}",
        f"- days with signals: {selection['days_with_signals']}",
        f"- average signals per signal day: {selection['avg_signals_per_signal_day']:.2f}",
        f"- max signals per day: {selection['max_signals_per_day']}",
        f"- same exact signal as hindsight top1: {selection['same_signal_count']} ({selection['same_signal_pct_of_online']:.1%} of no-quota signals)",
        "",
        "## Concurrency",
        "",
        f"- final max simultaneously open trades: {summary['concurrency']['final']['max_open']} on {summary['concurrency']['final']['max_open_session_date']}",
        "",
        "## Metrics",
        "",
        "| layer | trades | win | payoff | all net | valid trades | valid win | valid net | recent trades | recent win | recent net | worst day | pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['layer']} | "
            f"{int(row['all_trades'])} | "
            f"{float(row['all_win_rate']):.1%} | "
            f"{float(row['all_payoff_ratio']):.2f} | "
            f"${float(row['all_total_net_pnl']):,.2f} | "
            f"{int(row['validation_trades'])} | "
            f"{float(row['validation_win_rate']):.1%} | "
            f"${float(row['validation_total_net_pnl']):,.2f} | "
            f"{int(row['recent_trades'])} | "
            f"{float(row['recent_win_rate']):.1%} | "
            f"${float(row['recent_total_net_pnl']):,.2f} | "
            f"${float(row['all_worst_day']):,.2f} | "
            f"{'pass' if row.get('goal_shape_pass') else 'fail'} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- final trades: `{summary['final_trades']}`",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- recent K-line review: `{summary['review']['review_html']}`",
            f"- recent daily PnL: `{summary['review']['daily_pnl_svg']}`",
            "",
            "## Risk Notes",
            "",
            "- Removing quota creates path-dependent capital overlap. The mark is not the account-level truth until overlapping notional is explicitly constrained.",
            "- If this variant looks good, the next validation must enforce capital reservation before accepting the result.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
