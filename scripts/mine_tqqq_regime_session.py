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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_scalps import (  # noqa: E402
    candidate_row,
    candidate_sort_key,
    group_signals,
    to_native,
    validation_split_date,
    write_rows,
    write_trades,
)
from mine_tqqq_tree_scalps import (  # noqa: E402
    apply_rule,
    backtest_tree_candidate,
    build_condition_cache,
    label_probe_frame,
    mine_rules,
    rule_name,
    tqqq_tree_strategy_key,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FEATURES = ROOT_DIR / "data/research/tqqq_aux_ml_smoke/tqqq_aux_ml_features.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_regime_session_goal"

REGIME_FEATURES = (
    "minute",
    "close_pos",
    "volume_ratio",
    "vwap_distance_pct",
    "ema_diff_pct",
    "session_move_pct",
    "prev_5_move_pct",
    "prev_10_move_pct",
    "prev_30_move_pct",
    "range_pos_30",
    "day_range_to_signal_pct",
    "distance_from_day_high_pct",
    "distance_from_day_low_pct",
    "opening_range_15_pct",
    "opening_range_30_pct",
    "opening_move_15_pct",
    "opening_move_30_pct",
    "prior_range_pct",
    "gap_pct",
    "qqq_session_move_pct",
    "qqq_prev_5_move_pct",
    "qqq_prev_10_move_pct",
    "qqq_ret_std_15",
    "spy_session_move_pct",
    "spy_prev_5_move_pct",
    "uvxy_session_move_pct",
    "uvxy_prev_5_move_pct",
    "x_qqq_minus_spy_session",
    "x_qqq_minus_spy_prev_5",
    "x_tqqq_minus_3qqq_session",
    "x_tqqq_minus_3qqq_prev_5",
    "x_risk_on_session",
    "x_risk_on_prev_5",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine one-trade-per-day TQQQ regime/session candidates.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--max-trades-per-day", type=int, default=1)
    parser.add_argument("--entry-minutes", default="585,600,615,630,660,690,720,780,840,900")
    parser.add_argument("--include-sides", default="long,short")
    parser.add_argument("--min-signals", type=int, default=200)
    parser.add_argument("--min-train-signals", type=int, default=100)
    parser.add_argument("--min-all-trades", type=int, default=200)
    parser.add_argument("--min-validation-trades", type=int, default=60)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-payoff-ratio", type=float, default=1.0)
    parser.add_argument("--min-train-win-rate", type=float, default=0.54)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--beam-width", type=int, default=40)
    parser.add_argument("--rules-per-bracket", type=int, default=12)
    parser.add_argument("--limit-brackets", type=int, default=0)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(args.features)
    feature_columns = [column for column in REGIME_FEATURES if column in features.columns]
    if not feature_columns:
        raise RuntimeError("No regime feature columns found.")
    minutes = parse_int_csv(args.entry_minutes)
    sides = sorted(parse_csv_arg(args.include_sides))
    features = features[features["minute"].isin(minutes) & features["side"].isin(sides)].copy()
    features = features.sort_values(["minute", "side", "session_date"]).reset_index(drop=True)

    brackets = build_regime_brackets(args.commission_per_share_side)
    if args.limit_brackets > 0:
        brackets = brackets[: args.limit_brackets]

    rows: list[dict[str, Any]] = []
    best_trades = []
    best_key: tuple[Any, ...] | None = None
    progress = 0
    total = max(1, len(minutes) * len(sides) * len(brackets))
    for minute in minutes:
        for side in sides:
            frame = features[(features["minute"] == minute) & (features["side"] == side)].reset_index(drop=True)
            if len(frame) < args.min_signals:
                continue
            train_mask = (frame["session_date"].astype(str) < split_date).to_numpy()
            condition_cache = build_condition_cache_for(frame, train_mask, feature_columns)
            for bracket in brackets:
                progress += 1
                labeled = label_probe_frame(
                    frame,
                    sessions,
                    target_per_share=float(bracket["target_per_share"]),
                    stop_per_share=float(bracket["stop_per_share"]),
                    max_hold_minutes=int(bracket["max_hold_minutes"]),
                    commission_per_share_side=args.commission_per_share_side,
                )
                rules = mine_rules(labeled, train_mask, condition_cache, args)
                if progress == 1 or progress % 100 == 0:
                    print(
                        f"TQQQ regime {progress}/{total} minute={minute} side={side} "
                        f"t={bracket['target_per_share']:.2f} s={bracket['stop_per_share']:.2f} "
                        f"h={bracket['max_hold_minutes']} rules={len(rules)} rows={len(rows)}",
                        flush=True,
                    )
                for rule in rules[: args.rules_per_bracket]:
                    mask = apply_rule(labeled, rule["conditions"])
                    if int(mask.sum()) < args.min_signals:
                        continue
                    selected = labeled.loc[mask].copy()
                    selected["motif"] = "regime_session"
                    selected["variant"] = f"minute_{minute}"
                    candidate = {
                        "motif": "regime_session",
                        "side": side,
                        "variant": f"minute_{minute}",
                        "filter_spec": rule_name(rule["conditions"]),
                        "signal_count": int(mask.sum()),
                        "target_per_share": float(bracket["target_per_share"]),
                        "stop_per_share": float(bracket["stop_per_share"]),
                        "max_hold_minutes": int(bracket["max_hold_minutes"]),
                        "initial_capital": args.initial_capital,
                        "commission_per_share_side": args.commission_per_share_side,
                        "round_trip_commission_per_share": 2 * args.commission_per_share_side,
                        "daily_loss_limit": args.daily_loss_limit,
                        "max_trades_per_day": args.max_trades_per_day,
                    }
                    strategy_key = tqqq_tree_strategy_key(candidate)
                    trades = backtest_tree_candidate(group_signals(selected), sessions, candidate, strategy_key=strategy_key)
                    row = candidate_row(candidate, trades, split_date, recent_start, args)
                    row["strategy_key"] = strategy_key
                    row["rule_json"] = json.dumps(rule["conditions"], separators=(",", ":"))
                    row["train_rule_signals"] = rule["train_signals"]
                    row["train_rule_win_rate"] = round(rule["train_win_rate"], 6)
                    row["train_rule_avg_net_per_share"] = round(rule["train_avg_net_per_share"], 6)
                    row["train_rule_payoff_ratio_per_share"] = round(rule["train_payoff_ratio_per_share"], 6)
                    rows.append(row)
                    key = candidate_sort_key(row)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_trades = trades

    rows.sort(key=candidate_sort_key, reverse=True)
    candidates_path = args.out_dir / "tqqq_regime_session_candidates.csv"
    top_trades_path = args.out_dir / "tqqq_regime_session_top_trades.csv"
    summary_path = args.out_dir / "tqqq_regime_session_summary.json"
    report_path = args.out_dir / "tqqq_regime_session_report.md"
    write_rows(candidates_path, rows)
    if best_trades:
        write_trades(top_trades_path, best_trades)
    summary = {
        "data": str(args.data),
        "features": str(args.features),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "feature_columns": feature_columns,
        "entry_minutes": minutes,
        "brackets": len(brackets),
        "tested_candidates": len(rows),
        "formal_passes": sum(1 for row in rows if row["formal_pass"]),
        "goal_shape_passes": sum(
            1
            for row in rows
            if row["all_trades"] > args.min_all_trades
            and row["all_win_rate"] > args.target_win_rate
            and row["all_payoff_ratio"] > args.target_payoff_ratio
            and row["all_worst_day"] >= -args.daily_loss_limit - 1e-6
        ),
        "target": {
            "initial_capital": args.initial_capital,
            "daily_loss_limit": args.daily_loss_limit,
            "commission_per_share_side": args.commission_per_share_side,
            "max_trades_per_day": args.max_trades_per_day,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_payoff_ratio": args.target_payoff_ratio,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(top_trades_path),
            "summary": str(summary_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_condition_cache_for(frame: pd.DataFrame, train_mask: Any, feature_columns: list[str]) -> list[dict[str, Any]]:
    import mine_tqqq_tree_scalps as tree

    previous = tree.FEATURE_COLUMNS
    tree.FEATURE_COLUMNS = tuple(feature_columns)
    try:
        return build_condition_cache(frame, train_mask)
    finally:
        tree.FEATURE_COLUMNS = previous


def build_regime_brackets(commission_side: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    targets = (0.25, 0.32, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50)
    stops = (0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
    holds = (8, 13, 21, 34, 55, 89, 180, 300)
    for target in targets:
        for stop in stops:
            static_payoff = (target - 2 * commission_side) / max(stop + 2 * commission_side, 1e-9)
            if static_payoff <= 1.0:
                continue
            for hold in holds:
                rows.append(
                    {
                        "target_per_share": target,
                        "stop_per_share": stop,
                        "max_hold_minutes": hold,
                        "static_net_payoff_ratio": static_payoff,
                    }
                )
    return rows


def write_report(path: Path, summary: dict[str, Any]) -> None:
    top = summary["top_candidates"][:12]
    lines = [
        "# TQQQ Regime Session Research",
        "",
        "## Summary",
        "",
        f"- source: `{summary['data']}`",
        f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
        f"- split date: {summary['split_date']}",
        f"- entry minutes: {', '.join(str(item) for item in summary['entry_minutes'])}",
        f"- tested candidates: {summary['tested_candidates']}",
        f"- formal passes: {summary['formal_passes']}; goal shape passes: {summary['goal_shape_passes']}",
        "",
        "## Top Candidates",
        "",
    ]
    if top:
        lines.append("| rank | pass | strategy | trades | win | payoff | net | worst day | valid trades | valid win | valid payoff | valid net |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(top, start=1):
            lines.append(
                f"| {index} | {row['formal_pass']} | `{row['strategy_key']}` | {row['all_trades']} | "
                f"{row['all_win_rate']:.1%} | {row['all_payoff_ratio']:.2f} | "
                f"${row['all_total_net_pnl']:,.2f} | ${row['all_worst_day']:,.2f} | "
                f"{row['validation_trades']} | {row['validation_win_rate']:.1%} | "
                f"{row['validation_payoff_ratio']:.2f} | ${row['validation_total_net_pnl']:,.2f} |"
            )
    else:
        lines.append("No candidates were evaluated.")
    lines.extend(
        [
            "",
            "## Risk Note",
            "",
            "This miner trades fixed intraday timestamps under daily regime rules. It reduces signal overlap, but the payoff is still barrier-like and can be regime-fragile.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_arg(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def parse_int_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
