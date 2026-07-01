from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESEARCH_DIR = ROOT_DIR / "data/research"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_frontier"
POINT_VALUE = 2.0
TICK_POINTS = 0.25
ONE_TICK_PER_SIDE_COST = TICK_POINTS * POINT_VALUE * 2
TWO_TICKS_PER_SIDE_COST = ONE_TICK_PER_SIDE_COST * 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize MNQ scalp research frontier.")
    parser.add_argument("--research-dir", type=Path, default=DEFAULT_RESEARCH_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    rows = load_strategy_rows(args.research_dir)
    rows.extend(load_feature_miner_rows(args.research_dir))
    rows.extend(load_motif_miner_rows(args.research_dir))
    rows.extend(load_vwap_bracket_rows(args.research_dir))
    rows.extend(load_strict_bracket_rows(args.research_dir))
    rows.extend(load_idea_lab_rows(args.research_dir))
    stress_rows = load_execution_stress_rows(args.research_dir)
    robust_summary = load_execution_robust_summary(args.research_dir)
    idea_execution_stress = load_idea_execution_stress_summary(args.research_dir)
    idea_robustness = load_idea_robustness_summary(args.research_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_path = args.out_dir / "mnq_scalp_frontier_all_rows.csv"
    write_rows(all_path, rows)

    frontier_rows = build_frontier(rows)
    frontier_path = args.out_dir / "mnq_scalp_frontier_by_trade_count.csv"
    write_rows(frontier_path, frontier_rows)

    report_path = args.out_dir / "mnq_scalp_frontier_report.md"
    write_report(
        report_path,
        rows,
        frontier_rows,
        stress_rows,
        robust_summary,
        idea_execution_stress,
        idea_robustness,
        all_path,
        frontier_path,
    )

    summary = {
        "input_rows": len(rows),
        "ordinary_strategy_rows": sum(1 for row in rows if row["source_kind"] == "strategy_grid"),
        "feature_miner_rows": sum(1 for row in rows if row["source_kind"] == "feature_miner"),
        "motif_miner_rows": sum(1 for row in rows if row["source_kind"] == "motif_miner"),
        "vwap_bracket_rows": sum(1 for row in rows if row["source_kind"] == "vwap_bracket"),
        "strict_bracket_rows": sum(1 for row in rows if row["source_kind"] == "strict_bracket"),
        "idea_lab_stress_rows": sum(1 for row in rows if row["source_kind"] == "idea_lab_stress"),
        "execution_stress_rows": len(stress_rows),
        "frontier_rows": len(frontier_rows),
        "output_files": {
            "all_rows": str(all_path),
            "frontier": str(frontier_path),
            "report": str(report_path),
        },
        "best_300_win_rate": best_row(rows, min_trades=300, key="all_win_rate"),
        "best_300_net_positive_win_rate": best_row(
            [row for row in rows if row["all_avg_net_pnl"] > 0],
            min_trades=300,
            key="all_win_rate",
        ),
        "best_300_validated_net_positive_win_rate": best_row(
            [
                row
                for row in rows
                if row["all_avg_net_pnl"] > 0
                and row["validation_trades"] >= 80
                and row["validation_avg_net_pnl"] > 0
            ],
            min_trades=300,
            key="all_win_rate",
        ),
        "best_300_avg_net": best_row(rows, min_trades=300, key="all_avg_net_pnl"),
        "best_60pct_trade_count": best_row(
            [row for row in rows if row["all_win_rate"] >= 0.60 and row["all_avg_net_pnl"] > 0],
            min_trades=0,
            key="all_trades",
        ),
        "best_validated_60pct_trade_count": best_row(
            [
                row
                for row in rows
                if row["all_win_rate"] >= 0.60
                and row["all_avg_net_pnl"] > 0
                and row["validation_trades"] >= 80
                and row["validation_win_rate"] >= 0.60
                and row["validation_avg_net_pnl"] > 0
            ],
            min_trades=0,
            key="all_trades",
        ),
        "best_strict_1tick_pass": best_row(
            strict_1tick_pass_rows(rows),
            min_trades=300,
            key="avg_net_after_1tick_per_side",
        ),
        "best_idea_lab_stress_pass": best_row(
            idea_lab_stress_pass_rows(rows),
            min_trades=300,
            key="recent_total_net_pnl",
        ),
        "strict_execution_baseline": stress_row(stress_rows, "baseline"),
        "strict_execution_1tick": stress_row(stress_rows, "1tick_per_side"),
        "strict_execution_full_conservative": stress_row(stress_rows, "full_conservative"),
        "execution_robust": robust_summary,
        "idea_execution_stress": idea_execution_stress,
        "idea_robustness": idea_robustness,
    }
    summary_path = args.out_dir / "mnq_scalp_frontier_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def load_strategy_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(research_dir.glob("scalp*/mnq_strategy_all_results.csv")):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            rows.append(
                normalize_row(
                    source_kind="strategy_grid",
                    source_name=source_name,
                    source_file=path,
                    family=str(item.get("family", "")),
                    side_mode=str(item.get("side_mode", "")),
                    all_trades=int(item.get("all_trades", 0)),
                    all_win_rate=float(item.get("all_win_rate", 0.0)),
                    all_avg_net_pnl=float(item.get("all_avg_net_pnl", 0.0)),
                    validation_trades=int(item.get("validation_trades", 0)),
                    validation_win_rate=float(item.get("validation_win_rate", 0.0)),
                    validation_avg_net_pnl=float(item.get("validation_avg_net_pnl", 0.0)),
                    all_profit_factor=float(item.get("all_profit_factor", 0.0)),
                    strategy_key=str(item.get("strategy_key", "")),
                )
            )
    return rows


def load_feature_miner_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(research_dir.glob("scalp_feature_miner*/mnq_scalp_feature_path_candidates.csv")):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            rows.append(
                normalize_row(
                    source_kind="feature_miner",
                    source_name=source_name,
                    source_file=path,
                    family="feature_mined_reversal",
                    side_mode="long",
                    all_trades=int(item.get("path_all_trades", 0)),
                    all_win_rate=float(item.get("path_all_win_rate", 0.0)),
                    all_avg_net_pnl=float(item.get("path_all_avg_net_pnl", 0.0)),
                    validation_trades=int(item.get("path_validation_trades", 0)),
                    validation_win_rate=float(item.get("path_validation_win_rate", 0.0)),
                    validation_avg_net_pnl=float(item.get("path_validation_avg_net_pnl", 0.0)),
                    all_profit_factor=float(item.get("path_all_profit_factor", 0.0)),
                    strategy_key=str(item.get("filter_key", "")),
                    recent_trades=int(item.get("path_recent_trades", 0)),
                    recent_total_net_pnl=float(item.get("path_recent_total_net_pnl", 0.0)),
                    max_day_contribution=float(item.get("max_day_contribution", 1.0)),
                )
            )
    return rows


def load_motif_miner_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(research_dir.glob("scalp_motif_miner*/mnq_scalp_motif_path_candidates.csv")):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            motif = str(item.get("motif", ""))
            rows.append(
                normalize_row(
                    source_kind="motif_miner",
                    source_name=source_name,
                    source_file=path,
                    family=f"scalp_motif_{motif}",
                    side_mode=str(item.get("side", "")),
                    all_trades=int(item.get("path_all_trades", 0)),
                    all_win_rate=float(item.get("path_all_win_rate", 0.0)),
                    all_avg_net_pnl=float(item.get("path_all_avg_net_pnl", 0.0)),
                    validation_trades=int(item.get("path_validation_trades", 0)),
                    validation_win_rate=float(item.get("path_validation_win_rate", 0.0)),
                    validation_avg_net_pnl=float(item.get("path_validation_avg_net_pnl", 0.0)),
                    all_profit_factor=float(item.get("path_all_profit_factor", 0.0)),
                    strategy_key=str(item.get("filter_key", "")),
                    recent_trades=int(item.get("path_recent_trades", 0)),
                    recent_total_net_pnl=float(item.get("path_recent_total_net_pnl", 0.0)),
                    max_day_contribution=float(item.get("max_day_contribution", 1.0)),
                )
            )
    return rows


def load_vwap_bracket_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(research_dir.glob("scalp_vwap_bracket*/mnq_vwap_bounce_bracket_candidates.csv")):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            rows.append(
                normalize_row(
                    source_kind="vwap_bracket",
                    source_name=source_name,
                    source_file=path,
                    family="vwap_bounce_bracket",
                    side_mode=str(item.get("side", "")),
                    all_trades=int(item.get("path_all_trades", 0)),
                    all_win_rate=float(item.get("path_all_win_rate", 0.0)),
                    all_avg_net_pnl=float(item.get("path_all_avg_net_pnl", 0.0)),
                    validation_trades=int(item.get("path_validation_trades", 0)),
                    validation_win_rate=float(item.get("path_validation_win_rate", 0.0)),
                    validation_avg_net_pnl=float(item.get("path_validation_avg_net_pnl", 0.0)),
                    all_profit_factor=float(item.get("path_all_profit_factor", 0.0)),
                    strategy_key=str(item.get("filter_key", "")),
                    recent_trades=int(item.get("path_recent_trades", 0)),
                    recent_total_net_pnl=float(item.get("path_recent_total_net_pnl", 0.0)),
                    max_day_contribution=float(item.get("max_day_contribution", 1.0)),
                )
            )
    return rows


def load_strict_bracket_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(research_dir.glob("scalp_strict_bracket*/mnq_strict_scalp_bracket_candidates.csv")):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            motif = str(item.get("motif", ""))
            rows.append(
                normalize_row(
                    source_kind="strict_bracket",
                    source_name=source_name,
                    source_file=path,
                    family=f"strict_scalp_bracket_{motif}",
                    side_mode=str(item.get("side", "")),
                    all_trades=int(item.get("path_all_trades", 0)),
                    all_win_rate=float(item.get("path_all_win_rate", 0.0)),
                    all_avg_net_pnl=float(item.get("path_all_avg_net_pnl", 0.0)),
                    validation_trades=int(item.get("path_validation_trades", 0)),
                    validation_win_rate=float(item.get("path_validation_win_rate", 0.0)),
                    validation_avg_net_pnl=float(item.get("path_validation_avg_net_pnl", 0.0)),
                    all_profit_factor=float(item.get("path_all_profit_factor", 0.0)),
                    strategy_key=str(item.get("filter_key", "")),
                    recent_trades=int(item.get("path_recent_trades", 0)),
                    recent_total_net_pnl=float(item.get("path_recent_total_net_pnl", 0.0)),
                    max_day_contribution=float(item.get("max_day_contribution", 1.0)),
                )
            )
    return rows


def load_idea_lab_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = sorted(research_dir.glob("scalp_idea_lab*/mnq_scalp_idea_candidates.csv"))
    causal_paths = [path for path in paths if "causal" in path.parent.name]
    if causal_paths:
        paths = causal_paths
    for path in paths:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            motif = str(item.get("motif", ""))
            row = normalize_row(
                source_kind="idea_lab_stress",
                source_name=source_name,
                source_file=path,
                family=f"idea_lab_{motif}",
                side_mode=str(item.get("side", "")),
                all_trades=int(item.get("stress_all_trades", 0)),
                all_win_rate=float(item.get("stress_all_win_rate", 0.0)),
                all_avg_net_pnl=float(item.get("stress_all_avg_net_pnl", 0.0)),
                validation_trades=int(item.get("stress_validation_trades", 0)),
                validation_win_rate=float(item.get("stress_validation_win_rate", 0.0)),
                validation_avg_net_pnl=float(item.get("stress_validation_avg_net_pnl", 0.0)),
                all_profit_factor=float(item.get("stress_all_profit_factor", 0.0)),
                strategy_key=str(item.get("filter_key", "")),
                recent_trades=int(item.get("stress_recent_trades", 0)),
                recent_total_net_pnl=float(item.get("stress_recent_total_net_pnl", 0.0)),
                max_day_contribution=float(item.get("stress_max_day_contribution", 1.0)),
            )
            # These rows are already replayed with repriced one-tick/side execution stress.
            row["avg_net_after_1tick_per_side"] = row["all_avg_net_pnl"]
            row["avg_net_after_2ticks_per_side"] = round(
                row["all_avg_net_pnl"] - ONE_TICK_PER_SIDE_COST,
                4,
            )
            rows.append(row)
    return rows


def load_execution_stress_rows(research_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(research_dir.glob("scalp_execution_stress*/mnq_scalp_execution_stress.csv")):
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        source_name = path.parent.name
        for _, item in frame.iterrows():
            rows.append(
                {
                    "source_name": source_name,
                    "source_file": str(path),
                    "scenario": str(item.get("scenario", "")),
                    "all_trades": int(item.get("all_trades", 0)),
                    "all_win_rate": round(float(item.get("all_win_rate", 0.0)), 6),
                    "all_avg_net_pnl": round(float(item.get("all_avg_net_pnl", 0.0)), 4),
                    "all_total_net_pnl": round(float(item.get("all_total_net_pnl", 0.0)), 4),
                    "all_max_drawdown": round(float(item.get("all_max_drawdown", 0.0)), 4),
                    "validation_trades": int(item.get("validation_trades", 0)),
                    "validation_win_rate": round(float(item.get("validation_win_rate", 0.0)), 6),
                    "validation_avg_net_pnl": round(float(item.get("validation_avg_net_pnl", 0.0)), 4),
                    "recent_trades": int(item.get("recent_trades", 0)),
                    "recent_total_net_pnl": round(float(item.get("recent_total_net_pnl", 0.0)), 4),
                    "passes_formal_60": parse_bool_value(item.get("passes_formal_60", False)),
                    "slippage_ticks_per_side": int(item.get("slippage_ticks_per_side", 0)),
                    "entry_delay_bars": int(item.get("entry_delay_bars", 0)),
                    "no_same_bar_exit": parse_bool_value(item.get("no_same_bar_exit", False)),
                    "stop_gap_to_open": parse_bool_value(item.get("stop_gap_to_open", False)),
                }
            )
    return rows


def load_execution_robust_summary(research_dir: Path) -> dict[str, Any] | None:
    paths = sorted(research_dir.glob("scalp_execution_robust*/mnq_execution_robust_scalp_summary.json"))
    if not paths:
        return None
    return load_latest_json(paths)


def load_idea_execution_stress_summary(research_dir: Path) -> dict[str, Any] | None:
    paths = sorted(research_dir.glob("scalp_idea_execution_stress*/mnq_scalp_idea_execution_stress_summary.json"))
    causal_paths = [path for path in paths if "causal" in path.parent.name]
    if not causal_paths:
        return None
    paths = causal_paths
    if not paths:
        return None
    return load_latest_json(paths)


def load_idea_robustness_summary(research_dir: Path) -> dict[str, Any] | None:
    paths = sorted(research_dir.glob("scalp_idea_robustness*/mnq_scalp_idea_robustness_summary.json"))
    causal_paths = [path for path in paths if "causal" in path.parent.name]
    if causal_paths:
        paths = causal_paths
    if not paths:
        return None
    return load_latest_json(paths)


def load_latest_json(paths: list[Path]) -> dict[str, Any]:
    latest = max(paths, key=lambda path: (path.stat().st_mtime, path.name))
    return json.loads(latest.read_text(encoding="utf-8"))


def normalize_row(
    *,
    source_kind: str,
    source_name: str,
    source_file: Path,
    family: str,
    side_mode: str,
    all_trades: int,
    all_win_rate: float,
    all_avg_net_pnl: float,
    validation_trades: int,
    validation_win_rate: float,
    validation_avg_net_pnl: float,
    all_profit_factor: float,
    strategy_key: str,
    recent_trades: int | None = None,
    recent_total_net_pnl: float | None = None,
    max_day_contribution: float | None = None,
) -> dict[str, Any]:
    return {
        "source_kind": source_kind,
        "source_name": source_name,
        "source_file": str(source_file),
        "family": family,
        "side_mode": side_mode,
        "all_trades": all_trades,
        "all_win_rate": round(all_win_rate, 6),
        "all_avg_net_pnl": round(all_avg_net_pnl, 4),
        "validation_trades": validation_trades,
        "validation_win_rate": round(validation_win_rate, 6),
        "validation_avg_net_pnl": round(validation_avg_net_pnl, 4),
        "all_profit_factor": round(all_profit_factor, 6),
        "avg_net_after_1tick_per_side": round(all_avg_net_pnl - ONE_TICK_PER_SIDE_COST, 4),
        "avg_net_after_2ticks_per_side": round(all_avg_net_pnl - TWO_TICKS_PER_SIDE_COST, 4),
        "recent_trades": recent_trades if recent_trades is not None else "",
        "recent_total_net_pnl": round(recent_total_net_pnl, 4) if recent_total_net_pnl is not None else "",
        "max_day_contribution": round(max_day_contribution, 6) if max_day_contribution is not None else "",
        "strategy_key": strategy_key,
    }


def build_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frontier = []
    for threshold in (20, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000):
        eligible = [row for row in rows if row["all_trades"] >= threshold]
        if not eligible:
            continue
        frontier.append(
            {
                "min_trades": threshold,
                "eligible_rows": len(eligible),
                "best_win_rate": pick_summary(eligible, key="all_win_rate"),
                "best_net_positive_win_rate": pick_summary(
                    [row for row in eligible if row["all_avg_net_pnl"] > 0],
                    key="all_win_rate",
                ),
                "best_validated_net_positive_win_rate": pick_summary(
                    [
                        row
                        for row in eligible
                        if row["all_avg_net_pnl"] > 0
                        and row["validation_trades"] >= 80
                        and row["validation_avg_net_pnl"] > 0
                    ],
                    key="all_win_rate",
                ),
                "best_avg_net": pick_summary(eligible, key="all_avg_net_pnl"),
                "best_validation_win_rate": pick_summary(eligible, key="validation_win_rate"),
                "best_validation_avg_net": pick_summary(eligible, key="validation_avg_net_pnl"),
            }
        )
    return frontier


def pick_summary(rows: list[dict[str, Any]], *, key: str) -> str:
    row = best_row(rows, min_trades=0, key=key)
    if not row:
        return ""
    return (
        f"{row[key]} | trades={row['all_trades']} | avg={row['all_avg_net_pnl']} | "
        f"valid={row['validation_trades']}/{row['validation_win_rate']}/{row['validation_avg_net_pnl']} | "
        f"{row['source_name']} | {row['family']}"
    )


def best_row(rows: list[dict[str, Any]], *, min_trades: int, key: str) -> dict[str, Any] | None:
    eligible = [row for row in rows if row["all_trades"] >= min_trades]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row.get(key, 0),
            row["all_avg_net_pnl"],
            row["validation_win_rate"],
            row["validation_avg_net_pnl"],
            row["all_trades"],
        ),
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    path: Path,
    rows: list[dict[str, Any]],
    frontier_rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
    robust_summary: dict[str, Any] | None,
    idea_execution_stress: dict[str, Any] | None,
    idea_robustness: dict[str, Any] | None,
    all_path: Path,
    frontier_path: Path,
) -> None:
    best_300_win = best_row(rows, min_trades=300, key="all_win_rate")
    best_300_positive_win = best_row(
        [row for row in rows if row["all_avg_net_pnl"] > 0],
        min_trades=300,
        key="all_win_rate",
    )
    best_300_validated_positive_win = best_row(
        [
            row
            for row in rows
            if row["all_avg_net_pnl"] > 0
            and row["validation_trades"] >= 80
            and row["validation_avg_net_pnl"] > 0
        ],
        min_trades=300,
        key="all_win_rate",
    )
    best_300_avg = best_row(rows, min_trades=300, key="all_avg_net_pnl")
    best_60_trade = best_row(
        [row for row in rows if row["all_win_rate"] >= 0.60 and row["all_avg_net_pnl"] > 0],
        min_trades=0,
        key="all_trades",
    )
    best_validated_60_trade = best_row(
        [
            row
            for row in rows
            if row["all_win_rate"] >= 0.60
            and row["all_avg_net_pnl"] > 0
            and row["validation_trades"] >= 80
            and row["validation_win_rate"] >= 0.60
            and row["validation_avg_net_pnl"] > 0
        ],
        min_trades=0,
        key="all_trades",
    )
    best_strict_1tick_pass = best_row(
        strict_1tick_pass_rows(rows),
        min_trades=300,
        key="avg_net_after_1tick_per_side",
    )
    best_idea_lab_stress_pass = best_row(
        idea_lab_stress_pass_rows(rows),
        min_trades=300,
        key="recent_total_net_pnl",
    )
    strict_baseline = stress_row(stress_rows, "baseline")
    strict_1tick = stress_row(stress_rows, "1tick_per_side")
    strict_full_conservative = stress_row(stress_rows, "full_conservative")
    if idea_robustness and idea_robustness.get("formal_robust_passes", 0) > 0:
        conclusion = (
            "A failed-micro-breakout scalp cluster now survives the formal robust execution gate, "
            "but recent conservative-fill behavior is still the binding risk."
        )
        frontier_note = format_idea_robustness_frontier_note(idea_robustness)
    elif idea_robustness and best_idea_lab_stress_pass:
        top = (idea_robustness.get("top_candidates") or [{}])[0]
        conclusion = (
            "The broader causal scalp search produced one-tick candidates, but no current "
            "idea-lab scalp survives robust execution."
        )
        frontier_note = (
            f"{len(idea_lab_stress_pass_rows(rows))} causal idea-lab rows pass the one-tick "
            "formal gates, but the robustness rerank found "
            f"{idea_robustness.get('formal_robust_passes', 0)} formal robust passes, "
            f"{idea_robustness.get('review_robust_passes', 0)} review robust passes at "
            f"{idea_robustness.get('target', {}).get('review_min_win_rate', 0.0):.0%}+, and "
            f"{idea_robustness.get('delay_resilient_passes', 0)} delay-resilient passes. "
            f"The top one-tick row is `{top.get('filter_key', best_idea_lab_stress_pass['strategy_key'])}`: "
            f"one_tick={format_robust_candidate_scenario(top, 'one_tick')}; "
            f"two_tick={format_robust_candidate_scenario(top, 'two_tick')}; "
            f"delay_1bar_1tick={format_robust_candidate_scenario(top, 'delay_1bar_1tick')}; "
            f"full_conservative={format_robust_candidate_scenario(top, 'full_conservative')}. "
            "Treat the one-tick rows as diagnostic patterns, not deployable scalps."
        )
    elif best_idea_lab_stress_pass:
        idea_pass_count = len(idea_lab_stress_pass_rows(rows))
        idea_recent_count = len(
            [row for row in idea_lab_stress_pass_rows(rows) if numeric_value(row["recent_total_net_pnl"]) > 0]
        )
        if idea_execution_stress:
            conclusion = (
                "The wider scalp idea lab produced one-tick formal passes, but the top "
                "recent-positive candidate is not deployable under harsher execution tests."
            )
        else:
            conclusion = (
                "The wider scalp idea lab found candidates that pass the formal 60% gates under "
                "repriced one-tick execution stress."
            )
        frontier_note = (
            f"{idea_pass_count} expanded idea-lab rows pass the stressed formal gates, and "
            f"{idea_recent_count} also have positive recent 30d PnL. The best recent-positive "
            f"row is {best_idea_lab_stress_pass['family']} {best_idea_lab_stress_pass['side_mode']}: "
            f"{best_idea_lab_stress_pass['all_trades']} trades, "
            f"{best_idea_lab_stress_pass['all_win_rate']:.2%} win rate, "
            f"`${best_idea_lab_stress_pass['all_avg_net_pnl']:.2f}` stressed average net/trade, "
            f"recent `${numeric_value(best_idea_lab_stress_pass['recent_total_net_pnl']):.2f}`. "
            "This does not make it deployable; it promotes the setup to execution-quality and visual review."
        )
        if idea_execution_stress:
            one_tick = idea_execution_stress.get("one_tick") or {}
            two_tick = idea_execution_stress.get("two_tick") or {}
            no_same_bar = idea_execution_stress.get("no_same_bar") or {}
            delay = idea_execution_stress.get("delay_1bar_1tick") or {}
            full = idea_execution_stress.get("full_conservative") or {}
            frontier_note += (
                " Follow-up execution stress is the limiting evidence: "
                f"one tick passes at {format_rate_value(one_tick.get('all_win_rate'))} win and "
                f"{format_money_value(one_tick.get('all_avg_net_pnl'))} average, but two ticks fails at "
                f"{format_rate_value(two_tick.get('all_win_rate'))} and "
                f"{format_money_value(two_tick.get('all_avg_net_pnl'))}, "
                f"no-same-bar fails at {format_rate_value(no_same_bar.get('all_win_rate'))} and "
                f"{format_money_value(no_same_bar.get('all_avg_net_pnl'))}, "
                f"one-bar delay plus one tick fails at {format_rate_value(delay.get('all_win_rate'))} and "
                f"{format_money_value(delay.get('all_avg_net_pnl'))}, and full conservative fails at "
                f"{format_rate_value(full.get('all_win_rate'))} and "
                f"{format_money_value(full.get('all_avg_net_pnl'))}."
            )
    elif best_validated_60_trade:
        if robust_summary and robust_summary.get("formal_passes", 0) == 0:
            conclusion = (
                "Formal 60%+ scalp candidates exist before execution stress, but none of the "
                "56,000 strict bounded-stop candidates survive repriced one-tick execution."
            )
            frontier_note = (
                "The VWAP-bounce motif is still the strongest research lead, yet the edge is smaller "
                "than ordinary execution error. Among 300+ stressed rows, some keep high win rate and "
                "some keep positive average PnL, but no row keeps both."
            )
        elif strict_1tick and not strict_1tick["passes_formal_60"]:
            conclusion = (
                "Formal 60%+ scalp candidates exist, but the strict bounded-stop candidate fails "
                "repriced execution stress. One tick per side is enough to break the formal pass."
            )
            frontier_note = (
                "The strict branch is more scalp-like than the earlier 64-point-stop branch, but the "
                "edge is smaller than ordinary execution error. Treat the VWAP-bounce motif as a "
                "research lead, not as a deployable system."
            )
        elif best_strict_1tick_pass:
            conclusion = (
                "Formal 60%+ scalp candidates now exist in both wide bracket and strict bounded-stop "
                "branches. The strict branch has a 300+ trade row that survives the fixed one-tick "
                "cost proxy, but only with a very thin average edge."
            )
            frontier_note = (
                "The bounded-stop result is more scalp-like than the earlier 64-point-stop branch, "
                "yet its one-tick cost-proxy expectancy is close to zero. Treat it as an execution "
                "research candidate until repriced stress is inspected."
            )
        else:
            conclusion = (
                "A VWAP-bounce bracket branch now contains formal 60%+ candidates with 300+ trades, "
                "positive full-sample expectancy, 80+ validation trades, 60%+ validation win rate, "
                "and positive validation expectancy."
            )
            frontier_note = (
                "The new bracket rows pass the requested statistical gates, but many manufacture hit rate "
                "with small targets and much larger stops. Treat them as review candidates until path, "
                "fill quality, and tail-loss behavior are inspected."
            )
    else:
        conclusion = (
            "No current scalp research row satisfies the requested combination of 60%+ win rate, "
            "300+ trades, and positive net expectancy after commission."
        )
        frontier_note = (
            "The frontier is stable across hand-written grids, feature mining, and motif mining: "
            "rows with enough frequency top out around 57%-58% win rate, while 60%+ rows become "
            "sparse event trades."
        )
    lines = [
        "# MNQ Scalp Frontier Report",
        "",
        "## Conclusion",
        "",
        conclusion,
        "",
        frontier_note,
        "",
        "## Key Rows",
        "",
        format_named_row("Best 300+ trade win rate", best_300_win),
        format_named_row("Best 300+ trade net-positive win rate", best_300_positive_win),
        format_named_row(
            "Best 300+ trade validated net-positive win rate",
            best_300_validated_positive_win,
        ),
        format_named_row("Best 300+ trade average net", best_300_avg),
        format_named_row("Most trades among 60%+ net-positive rows", best_60_trade),
        format_named_row(
            "Most trades among validated 60%+ net-positive rows",
            best_validated_60_trade,
        ),
        format_named_row(
            "Best strict bounded-stop 60%+ row after fixed one tick/side cost proxy",
            best_strict_1tick_pass,
        ),
        format_named_row(
            "Best expanded idea-lab stressed formal row by recent PnL",
            best_idea_lab_stress_pass,
        ),
        "",
        "## Execution Stress On Strict Candidate",
        "",
        format_stress_row("Baseline", strict_baseline),
        format_stress_row("Repriced one tick/side", strict_1tick),
        format_stress_row("Full conservative", strict_full_conservative),
        "",
        "## Execution Stress On Idea-Lab Candidate",
        "",
        format_idea_execution_stress_summary(idea_execution_stress),
        "",
        "## Robustness Rerank Of Idea-Lab Candidates",
        "",
        format_idea_robustness_summary(idea_robustness),
        "",
        "## Full Strict Candidate Rerank",
        "",
        format_robust_summary(robust_summary),
        "",
        "## Slippage Stress",
        "",
        f"One tick per side costs `${ONE_TICK_PER_SIDE_COST:.2f}` per round trip on MNQ.",
        f"Two ticks per side costs `${TWO_TICKS_PER_SIDE_COST:.2f}` per round trip on MNQ.",
        "A fixed cost proxy is useful for sorting, but repriced execution is stricter because it moves the fill price and recomputes the bracket path. The strict bounded-stop branch is cleaner than the 64-point-stop branch, but its repriced one-tick scenario fails the formal gates.",
        "",
        "## Frontier By Trade Count",
        "",
    ]
    for row in frontier_rows:
        lines.extend(
            [
                f"### Minimum {row['min_trades']} Trades",
                "",
                f"- Eligible rows: {row['eligible_rows']}",
                f"- Best win rate: {row['best_win_rate']}",
                f"- Best net-positive win rate: {row['best_net_positive_win_rate']}",
                f"- Best validated net-positive win rate: {row['best_validated_net_positive_win_rate']}",
                f"- Best average net: {row['best_avg_net']}",
                f"- Best validation win rate: {row['best_validation_win_rate']}",
                f"- Best validation average net: {row['best_validation_avg_net']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. The available 1-minute OHLCV data can describe broad reversal behavior, but it cannot prove queue position, spread capture, adverse selection, or intra-bar liquidation path.",
            "",
            "The practical implication is to promote the bracket candidates only to visual and execution-quality review, not directly to live trading. The next useful fork is testing fill assumptions, same-bar ambiguity, tick-level replay, and whether the bounded-stop or exhaustion-snapback rows can keep any edge after realistic bid/ask execution.",
            "",
            "## Artifacts",
            "",
            f"- All rows: `{all_path}`",
            f"- Frontier rows: `{frontier_path}`",
            "- Causal idea-lab report: `data/research/scalp_idea_lab_causal/mnq_scalp_idea_lab_report.md`",
            "- Causal idea-lab robustness rerank: `data/research/scalp_idea_robustness_causal/mnq_scalp_idea_robustness_report.md`",
            "- Broad causal idea-lab report: `data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_lab_report.md`",
            "- Broad causal idea-lab robustness rerank: `data/research/scalp_idea_robustness_broad_causal/mnq_scalp_idea_robustness_report.md`",
            "- Broad causal research note: `data/research/scalp_broad_causal_research_note.md`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def strict_1tick_pass_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["source_kind"] == "strict_bracket"
        and row["all_trades"] >= 300
        and row["all_win_rate"] >= 0.60
        and row["all_avg_net_pnl"] > 0
        and row["validation_trades"] >= 80
        and row["validation_win_rate"] >= 0.60
        and row["validation_avg_net_pnl"] > 0
        and row["avg_net_after_1tick_per_side"] > 0
    ]


def idea_lab_stress_pass_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["source_kind"] == "idea_lab_stress"
        and row["all_trades"] >= 300
        and row["all_win_rate"] >= 0.60
        and row["all_avg_net_pnl"] > 0
        and row["validation_trades"] >= 80
        and row["validation_win_rate"] >= 0.60
        and row["validation_avg_net_pnl"] > 0
    ]


def stress_row(rows: list[dict[str, Any]], scenario: str) -> dict[str, Any] | None:
    for row in rows:
        if row["scenario"] == scenario:
            return row
    return None


def parse_bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def numeric_value(value: Any) -> float:
    if value == "":
        return 0.0
    return float(value)


def format_rate_value(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    return f"{float(value):.2%}"


def format_money_value(value: Any) -> str:
    if value is None or value == "":
        return "`$n/a`"
    return f"`${float(value):.2f}`"


def format_named_row(label: str, row: dict[str, Any] | None) -> str:
    if row is None:
        return f"- {label}: none"
    return (
        f"- {label}: trades={row['all_trades']}, win_rate={row['all_win_rate']}, "
        f"avg_net=${row['all_avg_net_pnl']}, validation={row['validation_trades']}/"
        f"{row['validation_win_rate']}/${row['validation_avg_net_pnl']}, "
        f"after_1tick_side=${row['avg_net_after_1tick_per_side']}, "
        f"source={row['source_name']}, family={row['family']}"
    )


def format_stress_row(label: str, row: dict[str, Any] | None) -> str:
    if row is None:
        return f"- {label}: none"
    formal = "pass" if row["passes_formal_60"] else "fail"
    return (
        f"- {label}: {formal}, trades={row['all_trades']}, "
        f"win_rate={row['all_win_rate']}, avg_net=${row['all_avg_net_pnl']}, "
        f"validation={row['validation_trades']}/{row['validation_win_rate']}/"
        f"${row['validation_avg_net_pnl']}, recent={row['recent_trades']}/"
        f"${row['recent_total_net_pnl']}, dd=${row['all_max_drawdown']}"
    )


def format_idea_execution_stress_summary(summary: dict[str, Any] | None) -> str:
    if not summary:
        return "- Not run"
    scenario_keys = [
        ("Baseline", "baseline"),
        ("No same-bar exit", "no_same_bar"),
        ("Repriced one tick/side", "one_tick"),
        ("Repriced two ticks/side", "two_tick"),
        ("One-bar delay plus one tick/side", "delay_1bar_1tick"),
        ("Full conservative", "full_conservative"),
    ]
    lines = []
    filter_key = summary.get("filter_key")
    if filter_key:
        lines.append(f"- Candidate: `{filter_key}`")
    for label, key in scenario_keys:
        row = summary.get(key) or {}
        if not row:
            lines.append(f"- {label}: none")
            continue
        formal = "pass" if row.get("passes_formal_60") else "fail"
        lines.append(
            f"- {label}: {formal}, trades={row.get('all_trades', 'n/a')}, "
            f"win_rate={row.get('all_win_rate', 'n/a')}, "
            f"avg_net=${row.get('all_avg_net_pnl', 'n/a')}, "
            f"validation={row.get('validation_trades', 'n/a')}/"
            f"{row.get('validation_win_rate', 'n/a')}/"
            f"${row.get('validation_avg_net_pnl', 'n/a')}, "
            f"recent={row.get('recent_trades', 'n/a')}/"
            f"${row.get('recent_total_net_pnl', 'n/a')}, "
            f"dd=${row.get('all_max_drawdown', 'n/a')}"
        )
    return "\n".join(lines)


def format_idea_robustness_frontier_note(summary: dict[str, Any]) -> str:
    recent = best_recent_core_from_robustness(summary)
    top = (summary.get("top_candidates") or [{}])[0]
    parts = [
        f"The robustness rerank evaluated {summary.get('evaluated_candidates', 0)} selected idea-lab rows. "
        f"{summary.get('formal_robust_passes', 0)} rows pass one-tick, no-same-bar, and two-tick formal gates; "
        f"{format_count_verb(summary.get('formal_robust_core_recent_positive', 0), 'keeps', 'keep')} "
        "positive recent PnL in those three core scenarios."
    ]
    if recent:
        parts.append(
            "The best recent-core-positive row is "
            f"`{recent.get('filter_key', '')}`: one tick "
            f"{int(recent.get('one_tick_all_trades', 0))} trades, "
            f"{float(recent.get('one_tick_all_win_rate', 0.0)):.2%} win, "
            f"`${float(recent.get('one_tick_all_avg_net_pnl', 0.0)):.2f}` avg; "
            f"two ticks {float(recent.get('two_tick_all_win_rate', 0.0)):.2%} win and "
            f"`${float(recent.get('two_tick_all_avg_net_pnl', 0.0)):.2f}` avg; "
            f"full conservative {float(recent.get('full_conservative_all_win_rate', 0.0)):.2%} win and "
            f"`${float(recent.get('full_conservative_all_avg_net_pnl', 0.0)):.2f}` avg. "
            f"Recent full-conservative PnL is `${float(recent.get('full_conservative_recent_total_net_pnl', 0.0)):.2f}`, "
            "so it remains a review candidate rather than a deployable strategy."
        )
    elif top:
        parts.append(
            f"The top full-sample row is `{top.get('filter_key', '')}`, but it does not keep positive recent core PnL."
        )
    return " ".join(parts)


def format_idea_robustness_summary(summary: dict[str, Any] | None) -> str:
    if not summary:
        return "- Not run"
    recent = best_recent_core_from_robustness(summary)
    positive_core = best_positive_core_from_robustness(summary)
    top = (summary.get("top_candidates") or [{}])[0]
    lines = [
        f"- Selection mode: {summary.get('selection_mode', 'unknown')}",
        f"- Evaluated candidates: {summary.get('evaluated_candidates', 0)}",
        f"- Formal robust passes: {summary.get('formal_robust_passes', 0)}",
        f"- Review robust passes ({summary.get('target', {}).get('review_min_win_rate', 0.0):.0%}+ core win): {summary.get('review_robust_passes', 0)}",
        f"- Delay-resilient formal passes: {summary.get('delay_resilient_passes', 0)}",
        f"- Formal robust + recent core positive: {summary.get('formal_robust_core_recent_positive', 0)}",
        f"- Review robust + recent core positive: {summary.get('review_robust_core_recent_positive', 0)}",
    ]
    if top:
        lines.append(f"- Top full-sample row: `{top.get('filter_key', '')}`")
        lines.append(
            f"  one_tick={format_robust_candidate_scenario(top, 'one_tick')}; "
            f"two_tick={format_robust_candidate_scenario(top, 'two_tick')}; "
            f"full_conservative={format_robust_candidate_scenario(top, 'full_conservative')}; "
            f"core_recent_positive={top.get('core_recent_positive')}"
        )
    if recent:
        lines.append(f"- Best recent-core-positive row: `{recent.get('filter_key', '')}`")
        lines.append(
            f"  one_tick={format_robust_candidate_scenario(recent, 'one_tick')}; "
            f"no_same_bar={format_robust_candidate_scenario(recent, 'no_same_bar')}; "
            f"two_tick={format_robust_candidate_scenario(recent, 'two_tick')}; "
            f"delay_1bar_1tick={format_robust_candidate_scenario(recent, 'delay_1bar_1tick')}; "
            f"full_conservative={format_robust_candidate_scenario(recent, 'full_conservative')}"
        )
    if positive_core and positive_core.get("filter_key") != (recent or {}).get("filter_key"):
        lines.append(f"- Best lower-win positive-core row: `{positive_core.get('filter_key', '')}`")
        lines.append(
            f"  min_core_avg=${float(positive_core.get('min_core_avg_net_pnl', 0.0)):.2f}, "
            f"min_core_valid_avg=${float(positive_core.get('min_core_validation_avg_net_pnl', 0.0)):.2f}; "
            f"one_tick={format_robust_candidate_scenario(positive_core, 'one_tick')}; "
            f"no_same_bar={format_robust_candidate_scenario(positive_core, 'no_same_bar')}; "
            f"two_tick={format_robust_candidate_scenario(positive_core, 'two_tick')}; "
            f"delay_1bar_1tick={format_robust_candidate_scenario(positive_core, 'delay_1bar_1tick')}; "
            f"full_conservative={format_robust_candidate_scenario(positive_core, 'full_conservative')}"
        )
    return "\n".join(lines)


def best_recent_core_from_robustness(summary: dict[str, Any]) -> dict[str, Any] | None:
    rows = [
        row
        for row in summary.get("top_candidates", [])
        if row.get("core_recent_positive") and (row.get("formal_robust_pass") or row.get("review_robust_pass"))
    ]
    if not rows:
        return None
    return max(
        rows,
        key=lambda row: (
            row.get("formal_robust_pass", False),
            row.get("review_robust_pass", False),
            row.get("full_conservative_formal_pass", False),
            float(row.get("min_core_avg_net_pnl", -999999.0)),
            float(row.get("min_core_recent_total_net_pnl", -999999.0)),
        ),
    )


def best_positive_core_from_robustness(summary: dict[str, Any]) -> dict[str, Any] | None:
    rows = [
        row
        for row in summary.get("top_candidates", [])
        if row.get("core_recent_positive")
        and float(row.get("min_core_avg_net_pnl", -999999.0)) > 0
        and float(row.get("min_core_validation_avg_net_pnl", -999999.0)) > 0
    ]
    if not rows:
        return None
    return max(
        rows,
        key=lambda row: (
            float(row.get("min_core_avg_net_pnl", -999999.0)),
            float(row.get("min_core_validation_avg_net_pnl", -999999.0)),
            float(row.get("min_core_recent_total_net_pnl", -999999.0)),
        ),
    )


def format_robust_candidate_scenario(row: dict[str, Any], prefix: str) -> str:
    return (
        f"{int(row.get(f'{prefix}_all_trades', 0))}/"
        f"{float(row.get(f'{prefix}_all_win_rate', 0.0)):.2%}/"
        f"${float(row.get(f'{prefix}_all_avg_net_pnl', 0.0)):.2f}, "
        f"recent=${float(row.get(f'{prefix}_recent_total_net_pnl', 0.0)):.2f}"
    )


def format_count_verb(count: Any, singular: str, plural: str) -> str:
    value = int(count or 0)
    verb = singular if value == 1 else plural
    return f"{value} of them also {verb}"


def format_robust_summary(summary: dict[str, Any] | None) -> str:
    if not summary:
        return "- Not run"
    best_win = summary.get("best_300_win_rate") or {}
    best_avg = summary.get("best_300_avg_net") or {}
    return (
        f"- Tested candidates: {summary.get('tested_candidates', 0)}; "
        f"formal passes: {summary.get('formal_passes', 0)}; "
        f"300+ rows: {summary.get('rows_300_plus', 0)}; "
        f"300+ rows with 60%+ stressed win rate: {summary.get('win60_300_plus_rows', 0)}; "
        f"300+ rows with positive stressed average: {summary.get('positive_300_plus_rows', 0)}; "
        f"300+ rows with both 60%+ win and positive average: "
        f"{summary.get('win60_positive_300_plus_rows', 0)}.\n"
        f"- Best 300+ stressed win-rate row: {best_win.get('stress_trades', 'n/a')} trades, "
        f"win={best_win.get('stress_win_rate', 'n/a')}, avg=${best_win.get('stress_all_avg_net_pnl', 'n/a')}, "
        f"validation={best_win.get('stress_validation_trades', 'n/a')}/"
        f"{best_win.get('stress_validation_win_rate', 'n/a')}/"
        f"${best_win.get('stress_validation_avg_net_pnl', 'n/a')}.\n"
        f"- Best 300+ stressed average row: {best_avg.get('stress_trades', 'n/a')} trades, "
        f"win={best_avg.get('stress_win_rate', 'n/a')}, avg=${best_avg.get('stress_all_avg_net_pnl', 'n/a')}, "
        f"validation={best_avg.get('stress_validation_trades', 'n/a')}/"
        f"{best_avg.get('stress_validation_win_rate', 'n/a')}/"
        f"${best_avg.get('stress_validation_avg_net_pnl', 'n/a')}."
    )


if __name__ == "__main__":
    raise SystemExit(main())
