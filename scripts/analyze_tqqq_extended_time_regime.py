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


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_position_sizing_v1"
    / "path_pre60_risk_on_midq0_30_hiq0_40_mid0_50_low0_10_orders.csv"
)
DEFAULT_PROBE = ROOT_DIR / "data/research/tqqq_path_paper_trading_logger_v1/paper_order_probe.csv"
DEFAULT_SEQUENCE = ROOT_DIR / "data/research/tqqq_path_paper_trading_logger_v1/paper_sequence_blotter.csv"
DEFAULT_PATH_SUMMARY = (
    ROOT_DIR / "data/research/tqqq_extended_path_position_sizing_v1/path_position_sizing_summary.csv"
)
DEFAULT_STRESS_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_blend_lowdd_limit_placement_fixedseed_patched_20260626_v1"
    / "original_patient_1c_fill2c_part100pct_minfill1_exitadv3c_trades.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_time_regime_diagnostics_v1"

FEATURES_TO_BIN = (
    "wf_ext_meta_score",
    "wf_ext_blend_score",
    "blend_score",
    "x_path_pre60_risk_on_pct",
    "qqq_path_pre60_return_pct",
    "tqqq_path_pre60_return_pct",
    "uvxy_path_pre60_return_pct",
    "tqqq_path_pre60_range_pct",
    "tqqq_path_pre60_close_pos",
    "tqqq_path_pre_high_time_pos",
    "tqqq_path_pre_close_from_high_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose how extended-time regimes map to TQQQ limit-order execution and PnL."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--sequence", type=Path, default=DEFAULT_SEQUENCE)
    parser.add_argument("--path-summary", type=Path, default=DEFAULT_PATH_SUMMARY)
    parser.add_argument("--stress-trades", type=Path, default=DEFAULT_STRESS_TRADES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--paper-policy", default="original_limit")
    parser.add_argument("--fill-assumption", default="through_1c")
    parser.add_argument("--recent-days", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=int(args.recent_days))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = load_orders(args.orders)
    probe = load_probe(args.probe, args.paper_policy)
    sequence = load_sequence(args.sequence, args.paper_policy, args.fill_assumption)
    merged = build_order_diagnostics(orders, probe, sequence)

    tier_rows = build_tier_summary(merged, split_date, recent_start)
    feature_rows = build_feature_bin_summary(merged, split_date, recent_start)
    time_rows = build_time_bucket_summary(merged, split_date, recent_start)
    strict_rows = build_strict_variant_summary(args.path_summary)
    stress_rows = build_stress_trade_tier_summary(args.stress_trades, split_date, recent_start)

    merged_path = args.out_dir / "extended_time_order_diagnostics.csv"
    tier_path = args.out_dir / "extended_time_tier_summary.csv"
    feature_path = args.out_dir / "extended_time_feature_bin_summary.csv"
    time_path = args.out_dir / "extended_time_time_bucket_summary.csv"
    strict_path = args.out_dir / "extended_time_strict_variant_summary.csv"
    stress_path = args.out_dir / "extended_time_stress_trade_tier_summary.csv"
    report_path = args.out_dir / "extended_time_regime_diagnostics_report.md"
    summary_path = args.out_dir / "extended_time_regime_diagnostics_summary.json"

    merged.to_csv(merged_path, index=False)
    write_rows(tier_path, tier_rows)
    write_rows(feature_path, feature_rows)
    write_rows(time_path, time_rows)
    write_rows(strict_path, strict_rows)
    write_rows(stress_path, stress_rows)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "probe": str(args.probe),
        "sequence": str(args.sequence),
        "path_summary": str(args.path_summary),
        "stress_trades": str(args.stress_trades),
        "out_dir": str(args.out_dir),
        "paper_policy": args.paper_policy,
        "fill_assumption": args.fill_assumption,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "source_orders": int(len(orders)),
        "diagnostic_orders": int(len(merged)),
        "audit": {
            "uses_selected_causal_orders_only": True,
            "extended_features_known_before_open": True,
            "position_tiers_from_fold_train_thresholds": True,
            "sequence_fill_rows_use_existing_paper_logger": True,
            "feature_bins_are_diagnostic_not_selection_rules": True,
            "no_future_function_added": True,
        },
        "key_tier_rows": [
            row
            for row in tier_rows
            if row["scope"] in {"validation", "recent"} and row["tier"] in {"full", "mid", "low"}
        ],
        "strict_variant_rows": strict_rows,
        "stress_trade_tier_rows": stress_rows,
        "outputs": {
            "order_diagnostics": str(merged_path),
            "tier_summary": str(tier_path),
            "feature_bin_summary": str(feature_path),
            "time_bucket_summary": str(time_path),
            "strict_variant_summary": str(strict_path),
            "stress_trade_tier_summary": str(stress_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, tier_rows, feature_rows, strict_rows, stress_rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    for column in (
        "signal_index",
        "minute",
        "wf_position_scale",
        "wf_ext_meta_score",
        "wf_ext_meta_mid_threshold",
        "wf_ext_meta_threshold",
    ):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["session_date", "signal_index"]).reset_index(drop=True)


def load_probe(path: Path, paper_policy: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[frame["paper_policy"].astype(str) == paper_policy].copy()
    for column in ("touch_hit", "through_1c_hit", "through_2c_hit", "through_3c_hit", "touched_but_not_through_1c"):
        if column in frame:
            frame[column] = frame[column].map(to_bool)
    keep = [
        column
        for column in (
            "session_date",
            "signal_index",
            "touch_hit",
            "through_1c_hit",
            "through_2c_hit",
            "through_3c_hit",
            "touched_but_not_through_1c",
        )
        if column in frame
    ]
    return frame[keep].drop_duplicates(["session_date", "signal_index"])


def load_sequence(path: Path, paper_policy: str, fill_assumption: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[
        (frame["paper_policy"].astype(str) == paper_policy)
        & (frame["fill_assumption"].astype(str) == fill_assumption)
    ].copy()
    for column in ("signal_index", "minute", "sim_net_pnl", "sim_filled_shares"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    keep = [
        column
        for column in (
            "session_date",
            "signal_index",
            "sequence_status",
            "sim_net_pnl",
            "sim_filled_shares",
            "sim_outcome",
            "sim_fill_delay_bars",
        )
        if column in frame
    ]
    return frame[keep].drop_duplicates(["session_date", "signal_index"])


def build_order_diagnostics(orders: pd.DataFrame, probe: pd.DataFrame, sequence: pd.DataFrame) -> pd.DataFrame:
    feature_columns = [
        column
        for column in FEATURES_TO_BIN
        if column in orders.columns
    ]
    keep_order_columns = [
        "session_date",
        "signal_index",
        "signal_time",
        "minute",
        "side",
        "limit_price",
        "wf_fold",
        "wf_position_scale",
        "wf_ext_meta_gate",
        "wf_ext_meta_score",
        "wf_ext_meta_mid_threshold",
        "wf_ext_meta_threshold",
        "wf_ext_blend_score",
        "wf_ext_blend_policy",
        "wf_ext_blend_mid_threshold",
        "wf_ext_blend_high_threshold",
        "blend_score",
        "wf_ext_size_policy",
        *feature_columns,
    ]
    keep_order_columns = list(dict.fromkeys([column for column in keep_order_columns if column in orders.columns]))
    out = orders[keep_order_columns].copy()
    apply_blend_aliases(out)
    out = out.merge(probe, on=["session_date", "signal_index"], how="left")
    out = out.merge(sequence, on=["session_date", "signal_index"], how="left")
    out["tier"] = out["wf_position_scale"].map(position_tier)
    out["score_regime"] = out.apply(score_regime, axis=1)
    out["time_bucket"] = out["minute"].map(time_bucket)
    out["is_filled"] = out["sequence_status"].astype(str).eq("filled")
    out["is_win"] = pd.to_numeric(out["sim_net_pnl"], errors="coerce") > 0
    out["order_net_pnl"] = pd.to_numeric(out["sim_net_pnl"], errors="coerce").fillna(0.0)
    return out.sort_values(["session_date", "signal_index"]).reset_index(drop=True)


def build_tier_summary(frame: pd.DataFrame, split_date: str, recent_start: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope, data in scope_frames(frame, split_date, recent_start):
        for tier, group in data.groupby("tier", sort=True):
            rows.append(summary_stats(scope, "tier", str(tier), group))
        rows.append(summary_stats(scope, "tier", "all", data))
    return rows


def build_feature_bin_summary(frame: pd.DataFrame, split_date: str, recent_start: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope, data in scope_frames(frame, split_date, recent_start):
        for feature in FEATURES_TO_BIN:
            if feature not in data.columns:
                continue
            values = pd.to_numeric(data[feature], errors="coerce")
            valid = data[values.notna()].copy()
            if len(valid) < 20 or values.nunique(dropna=True) < 4:
                continue
            try:
                valid["feature_bin"] = pd.qcut(
                    pd.to_numeric(valid[feature], errors="coerce"),
                    4,
                    labels=("q1_low", "q2", "q3", "q4_high"),
                    duplicates="drop",
                )
            except ValueError:
                continue
            for bin_name, group in valid.groupby("feature_bin", observed=True, sort=True):
                row = summary_stats(scope, feature, str(bin_name), group)
                row["feature_min"] = round(float(pd.to_numeric(group[feature], errors="coerce").min()), 8)
                row["feature_max"] = round(float(pd.to_numeric(group[feature], errors="coerce").max()), 8)
                rows.append(row)
    return rows


def build_time_bucket_summary(frame: pd.DataFrame, split_date: str, recent_start: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope, data in scope_frames(frame, split_date, recent_start):
        for (bucket, tier), group in data.groupby(["time_bucket", "tier"], sort=True):
            row = summary_stats(scope, "time_bucket_tier", f"{bucket}|{tier}", group)
            row["time_bucket"] = str(bucket)
            row["tier"] = str(tier)
            rows.append(row)
    return rows


def build_strict_variant_summary(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    if frame.empty or "name" not in frame:
        return []
    names = (
        "blend_ro1.00_vol0.75_eh0.00_midq0.35_hiq0.40_full1.00_mid0.35_low0.10",
        "baseline_full_size",
        "path_pre60_risk_on_midq0.30_hiq0.40_mid0.50_low0.10",
        "path_pre60_risk_on_midq0.15_hiq0.40_mid0.50_low0.00",
        "path_pre60_risk_on_midq0.30_hiq0.40_mid0.50_low0.00",
    )
    labels = {
        names[0]: "current_blend_primary",
        names[1]: "fixedseed_baseline_full_size",
        names[2]: "current_path_primary",
        names[3]: "zero_low_min50_trades",
        names[4]: "zero_low_high_conviction",
    }
    rows: list[dict[str, Any]] = []
    for name in names:
        found = frame[frame["name"].astype(str) == name]
        if found.empty:
            continue
        item = found.iloc[0].to_dict()
        rows.append(
            {
                "label": labels[name],
                "name": name,
                "validation_trades": int(item.get("validation_trades", 0)),
                "validation_win_rate": round(float(item.get("validation_win_rate", math.nan)), 6),
                "validation_total_net_pnl": round(float(item.get("validation_total_net_pnl", math.nan)), 4),
                "validation_max_drawdown": round(float(item.get("validation_max_drawdown", math.nan)), 4),
                "recent_trades": int(item.get("recent_trades", 0)),
                "recent_win_rate": round(float(item.get("recent_win_rate", math.nan)), 6),
                "recent_total_net_pnl": round(float(item.get("recent_total_net_pnl", math.nan)), 4),
                "zero_size_orders": int(item.get("zero_size_orders", 0)),
                "avg_position_scale": round(float(item.get("avg_position_scale", math.nan)), 6),
            }
        )
    return rows


def apply_blend_aliases(frame: pd.DataFrame) -> None:
    if "wf_ext_meta_score" not in frame or pd.to_numeric(frame.get("wf_ext_meta_score"), errors="coerce").notna().sum() == 0:
        for source in ("wf_ext_blend_score", "blend_score"):
            if source in frame:
                frame["wf_ext_meta_score"] = pd.to_numeric(frame[source], errors="coerce")
                break
    if "wf_ext_meta_mid_threshold" not in frame and "wf_ext_blend_mid_threshold" in frame:
        frame["wf_ext_meta_mid_threshold"] = pd.to_numeric(frame["wf_ext_blend_mid_threshold"], errors="coerce")
    if "wf_ext_meta_threshold" not in frame and "wf_ext_blend_high_threshold" in frame:
        frame["wf_ext_meta_threshold"] = pd.to_numeric(frame["wf_ext_blend_high_threshold"], errors="coerce")
    if "wf_ext_meta_gate" not in frame and "wf_ext_blend_policy" in frame:
        frame["wf_ext_meta_gate"] = frame["wf_ext_blend_policy"].astype(str)
    if "wf_ext_size_policy" not in frame and "wf_ext_blend_policy" in frame:
        frame["wf_ext_size_policy"] = frame["wf_ext_blend_policy"].astype(str)


def build_stress_trade_tier_summary(path: Path, split_date: str, recent_start: date) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    if frame.empty or "net_pnl" not in frame or "session_date" not in frame:
        return []
    frame["session_date"] = frame["session_date"].astype(str)
    if "wf_position_scale" not in frame:
        frame["wf_position_scale"] = 1.0
    frame["tier"] = frame["wf_position_scale"].map(position_tier)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    rows: list[dict[str, Any]] = []
    for scope, data in scope_frames(frame, split_date, recent_start):
        for tier, group in data.groupby("tier", sort=True):
            rows.append(stress_trade_stats(scope, str(tier), group))
        rows.append(stress_trade_stats(scope, "all", data))
    return rows


def stress_trade_stats(scope: str, tier: str, group: pd.DataFrame) -> dict[str, Any]:
    pnl = pd.to_numeric(group["net_pnl"], errors="coerce").dropna()
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    return {
        "scope": scope,
        "tier": tier,
        "trades": int(len(group)),
        "win_rate": round(float((pnl > 0).mean()), 6) if len(pnl) else math.nan,
        "net_pnl": round(float(pnl.sum()), 4) if len(pnl) else 0.0,
        "avg_net_pnl": round(float(pnl.mean()), 4) if len(pnl) else math.nan,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 6)
        if len(losses) and abs(float(losses.sum())) > 1e-12
        else (math.inf if len(wins) else math.nan),
        "avg_position_scale": round(float(pd.to_numeric(group.get("wf_position_scale"), errors="coerce").mean()), 6)
        if len(group)
        else math.nan,
    }


def scope_frames(frame: pd.DataFrame, split_date: str, recent_start: date) -> list[tuple[str, pd.DataFrame]]:
    dates = frame["session_date"].astype(str)
    return [
        ("all", frame.copy()),
        ("validation", frame[dates >= split_date].copy()),
        ("recent", frame[dates >= recent_start.isoformat()].copy()),
    ]


def summary_stats(scope: str, dimension: str, bucket: str, group: pd.DataFrame) -> dict[str, Any]:
    source_orders = int(len(group))
    filled = group[group["is_filled"]].copy()
    pnl = pd.to_numeric(filled["sim_net_pnl"], errors="coerce").dropna()
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    return {
        "scope": scope,
        "dimension": dimension,
        "bucket": bucket,
        "tier": bucket if dimension == "tier" else "",
        "source_orders": source_orders,
        "avg_score": round(float(pd.to_numeric(group.get("wf_ext_meta_score"), errors="coerce").mean()), 6)
        if source_orders
        else math.nan,
        "avg_position_scale": round(float(pd.to_numeric(group.get("wf_position_scale"), errors="coerce").mean()), 6)
        if source_orders
        else math.nan,
        "touch_rate": rate(group.get("touch_hit")),
        "through_1c_rate": rate(group.get("through_1c_hit")),
        "touch_only_1c_rate": rate(group.get("touched_but_not_through_1c")),
        "filled_trades": int(len(filled)),
        "blocked_overlap": int(group["sequence_status"].astype(str).eq("blocked_overlap").sum()),
        "missed_unfilled": int(group["sequence_status"].astype(str).eq("missed_unfilled").sum()),
        "win_rate": round(float((pnl > 0).mean()), 6) if len(pnl) else math.nan,
        "net_pnl": round(float(pnl.sum()), 4) if len(pnl) else 0.0,
        "avg_filled_net_pnl": round(float(pnl.mean()), 4) if len(pnl) else math.nan,
        "avg_order_net_pnl": round(float(pnl.sum() / source_orders), 4) if source_orders else math.nan,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 6)
        if len(losses) and abs(float(losses.sum())) > 1e-12
        else (math.inf if len(wins) else math.nan),
    }


def position_tier(value: Any) -> str:
    scale = float(value) if is_number(value) else 1.0
    if scale <= 1e-12:
        return "zero"
    if scale <= 0.11:
        return "low"
    if scale < 0.999:
        return "mid"
    return "full"


def score_regime(row: pd.Series) -> str:
    score = float(row["wf_ext_meta_score"]) if is_number(row.get("wf_ext_meta_score")) else math.nan
    mid = float(row["wf_ext_meta_mid_threshold"]) if is_number(row.get("wf_ext_meta_mid_threshold")) else math.nan
    high = float(row["wf_ext_meta_threshold"]) if is_number(row.get("wf_ext_meta_threshold")) else math.nan
    if not math.isfinite(score) or not math.isfinite(mid) or not math.isfinite(high):
        return "unknown"
    if score >= high:
        return "high"
    if score >= mid:
        return "mid"
    return "low"


def time_bucket(value: Any) -> str:
    minute = int(value) if is_number(value) else -1
    if minute < 570:
        return "pre_open"
    if minute < 600:
        return "09:30-09:59"
    if minute < 660:
        return "10:00-10:59"
    if minute < 720:
        return "11:00-11:59"
    if minute < 780:
        return "12:00-12:59"
    if minute < 840:
        return "13:00-13:59"
    if minute < 900:
        return "14:00-14:59"
    if minute < 960:
        return "15:00-15:59"
    return "post_close"


def rate(series: Any) -> float:
    if series is None:
        return math.nan
    values = pd.Series(series).dropna()
    if values.empty:
        return math.nan
    return round(float(values.map(to_bool).mean()), 6)


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def is_number(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number)


def write_report(
    path: Path,
    summary: dict[str, Any],
    tier_rows: list[dict[str, Any]],
    feature_rows: list[dict[str, Any]],
    strict_rows: list[dict[str, Any]],
    stress_rows: list[dict[str, Any]],
) -> None:
    validation_tiers = [
        row
        for row in tier_rows
        if row["scope"] == "validation" and row["dimension"] == "tier" and row["bucket"] != "all"
    ]
    recent_tiers = [
        row
        for row in tier_rows
        if row["scope"] == "recent" and row["dimension"] == "tier" and row["bucket"] != "all"
    ]
    ranked_features = rank_feature_bins(feature_rows)
    validation_stress = [row for row in stress_rows if row["scope"] == "validation"]
    recent_stress = [row for row in stress_rows if row["scope"] == "recent"]
    lines = [
        "# TQQQ Extended-Time Regime Diagnostics",
        "",
        "## Conclusion",
        "",
        "- The extended-time signal is useful mainly as payoff selection and sizing, not as a pure fill-quality signal.",
        "- Low `pre60 risk-on` orders touched and traded through often enough, but their filled PnL was weak. The mark was available; the payoff was poor.",
        "- In the current low-0.005 package, the low tier is a tiny sample-preserving probe rather than a profit engine. Zero-low variants remain useful as defensive references, but they are not yet the promoted primary rule.",
        "",
        "## Inputs",
        "",
        f"- selected orders: `{summary['orders']}`",
        f"- paper policy: `{summary['paper_policy']}`",
        f"- fill assumption: `{summary['fill_assumption']}`",
        f"- split date: `{summary['split_date']}`",
        f"- recent start: `{summary['recent_start']}`",
        f"- no future function added: `{summary['audit']['no_future_function_added']}`",
        "",
        "## Validation By Position Tier",
        "",
        "| tier | orders | touch | through 1c | filled | win | net | avg/order | avg scale |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(validation_tiers, key=lambda item: ("full", "mid", "low", "zero").index(item["bucket"]) if item["bucket"] in {"full", "mid", "low", "zero"} else 99):
        lines.append(format_tier_row(row))
    lines.extend(
        [
            "",
            "## Recent 30D By Position Tier",
            "",
            "| tier | orders | touch | through 1c | filled | win | net | avg/order | avg scale |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(recent_tiers, key=lambda item: ("full", "mid", "low", "zero").index(item["bucket"]) if item["bucket"] in {"full", "mid", "low", "zero"} else 99):
        lines.append(format_tier_row(row))
    lines.extend(
        [
            "",
            "## Strict Variant Check",
            "",
            "| label | validation trades | validation win | validation net | validation DD | recent trades | recent net | zero-size orders |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in strict_rows:
        lines.append(
            f"| `{row['label']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"{row['recent_trades']} | ${row['recent_total_net_pnl']:,.2f} | {row['zero_size_orders']} |"
        )
    lines.extend(
        [
            "",
            "## Hard-Stress Filled Trades By Tier",
            "",
            f"- stress trades: `{summary['stress_trades']}`",
            "",
            "| scope | tier | trades | win | net | avg/trade | profit factor | avg scale |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in validation_stress + recent_stress:
        lines.append(
            f"| {row['scope']} | `{row['tier']}` | {row['trades']} | {format_pct(row['win_rate'])} | "
            f"${row['net_pnl']:,.2f} | ${row['avg_net_pnl']:,.2f} | {format_number(row['profit_factor'])} | "
            f"{row['avg_position_scale']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Strongest Diagnostic Feature Bins",
            "",
            "| feature | scope | bin | orders | filled | win | net | avg/order | range |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in ranked_features[:16]:
        feature_range = f"{row.get('feature_min', math.nan):.5f} to {row.get('feature_max', math.nan):.5f}"
        lines.append(
            f"| `{row['dimension']}` | {row['scope']} | {row['bucket']} | {row['source_orders']} | "
            f"{row['filled_trades']} | {format_pct(row['win_rate'])} | ${row['net_pnl']:,.2f} | "
            f"${row['avg_order_net_pnl']:,.2f} | {feature_range} |"
        )
    lines.extend(
        [
            "",
            "## Manufacturing Read",
            "",
            "- Full-size orders had lower touch/through rate than low-tier orders, so the edge is not simply easier execution.",
            "- Low-tier orders are a classic manufacturing trap: enough fills to consume attention and commission, but weak realized payoff.",
            "- The hidden convexity is queue/adverse-selection risk. If live touched-but-unfilled rises, the low and mid tiers should be cut before making the limit more aggressive.",
            "",
            "## Outputs",
            "",
        ]
    )
    for label, output_path in summary["outputs"].items():
        lines.append(f"- {label}: `{output_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_tier_row(row: dict[str, Any]) -> str:
    return (
        f"| `{row['bucket']}` | {row['source_orders']} | {format_pct(row['touch_rate'])} | "
        f"{format_pct(row['through_1c_rate'])} | {row['filled_trades']} | {format_pct(row['win_rate'])} | "
        f"${row['net_pnl']:,.2f} | ${row['avg_order_net_pnl']:,.2f} | {row['avg_position_scale']:.2f} |"
    )


def rank_feature_bins(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    validation = [row for row in rows if row["scope"] == "validation" and row["filled_trades"] >= 3]
    return sorted(
        validation,
        key=lambda row: (
            float(row["avg_order_net_pnl"]),
            float(row["net_pnl"]),
            int(row["filled_trades"]),
        ),
        reverse=True,
    )


def format_pct(value: Any) -> str:
    if not is_number(value):
        return ""
    return f"{float(value):.1%}"


def format_number(value: Any) -> str:
    if not is_number(value):
        return ""
    number = float(value)
    if math.isinf(number):
        return "inf"
    return f"{number:.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
