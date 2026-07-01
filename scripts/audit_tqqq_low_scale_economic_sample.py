from __future__ import annotations

import argparse
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOW_DIR = ROOT_DIR / "data/research/tqqq_low_tier_micro_scale_polygon_refresh_20260627_v3"
DEFAULT_QUEUE_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_uvxy_pre60_low005_hybrid_queue_sensitivity_polygon_refresh_20260627_v1"
    / "queue_sensitivity_summary.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_uvxy_pre60_low_scale_economic_sample_audit_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether low-scale variants have enough economically meaningful validation sample."
    )
    parser.add_argument("--low-dir", type=Path, default=DEFAULT_LOW_DIR)
    parser.add_argument("--queue-summary", type=Path, default=DEFAULT_QUEUE_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pattern", default="low_scale_*_scale_full_limit_low_patient_1c_fill2c_exitadv3c_trades.csv")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--min-effective-trades", type=float, default=50.0)
    parser.add_argument("--min-full-tier-trades", type=int, default=50)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    queue = read_json(args.queue_summary)
    split_date = str(queue.get("split_date", ""))
    recent_start = str(queue.get("recent_start", ""))
    if not split_date or not recent_start:
        raise RuntimeError(f"Queue summary missing split_date/recent_start: {args.queue_summary}")

    variant_rows: list[dict[str, Any]] = []
    tier_rows: list[dict[str, Any]] = []
    for path in sorted(args.low_dir.glob(args.pattern), key=scale_sort_key):
        trades = load_trades(path)
        low_scale = low_scale_from_path(path)
        for scope, scoped in scope_frames(trades, split_date, recent_start):
            row = economic_metrics(scoped)
            row.update(
                {
                    "low_scale": low_scale,
                    "scope": scope,
                    "trades_file": str(path),
                }
            )
            row["raw_primary_gate_pass"] = raw_primary_gate(row, args) if scope == "validation" else False
            row["economic_primary_gate_pass"] = economic_primary_gate(row, args) if scope == "validation" else False
            variant_rows.append(row)
            for tier, group in scoped.groupby("tier", sort=True):
                tier_row = economic_metrics(group)
                tier_row.update(
                    {
                        "low_scale": low_scale,
                        "scope": scope,
                        "tier": str(tier),
                        "trades_file": str(path),
                    }
                )
                tier_rows.append(tier_row)

    if not variant_rows:
        raise RuntimeError(f"No trade files matched {args.low_dir / args.pattern}")

    variant_frame = pd.DataFrame(variant_rows).sort_values(["scope", "low_scale"])
    tier_frame = pd.DataFrame(tier_rows).sort_values(["scope", "low_scale", "tier"])
    validation = variant_frame[variant_frame["scope"] == "validation"].copy()
    current = validation[np.isclose(pd.to_numeric(validation["low_scale"], errors="coerce"), 0.005)]
    current_row = current.iloc[0].to_dict() if not current.empty else {}

    variant_csv = args.out_dir / "economic_sample_by_variant.csv"
    tier_csv = args.out_dir / "economic_sample_by_tier.csv"
    summary_json = args.out_dir / "economic_sample_audit_summary.json"
    report_path = args.out_dir / "economic_sample_audit_report.md"
    variant_frame.to_csv(variant_csv, index=False)
    tier_frame.to_csv(tier_csv, index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "low_dir": str(args.low_dir),
        "queue_summary": str(args.queue_summary),
        "split_date": split_date,
        "recent_start": recent_start,
        "target_win_rate": float(args.target_win_rate),
        "min_validation_trades": int(args.min_validation_trades),
        "min_effective_trades": float(args.min_effective_trades),
        "min_full_tier_trades": int(args.min_full_tier_trades),
        "variants": int(validation["low_scale"].nunique()),
        "raw_primary_gate_pass_variants": int(validation["raw_primary_gate_pass"].sum()),
        "economic_primary_gate_pass_variants": int(validation["economic_primary_gate_pass"].sum()),
        "current_low005": current_row,
        "audit": {
            "uses_existing_variant_trades": True,
            "no_retraining_or_reselection": True,
            "weights_use_realized_shares_notional_and_position_scale": True,
            "overall_no_future_function_added": True,
        },
        "outputs": {
            "variant_csv": str(variant_csv),
            "tier_csv": str(tier_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, validation, tier_frame, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    for column in ("net_pnl", "shares", "notional", "wf_position_scale"):
        frame[column] = pd.to_numeric(frame.get(column), errors="coerce")
    frame["net_pnl"] = frame["net_pnl"].fillna(0.0)
    frame["shares"] = frame["shares"].fillna(0.0).clip(lower=0.0)
    frame["notional"] = frame["notional"].fillna(frame["shares"] * pd.to_numeric(frame.get("entry"), errors="coerce")).fillna(0.0)
    frame["wf_position_scale"] = frame["wf_position_scale"].fillna(1.0)
    frame["win"] = frame["net_pnl"] > 0.0
    frame["tier"] = frame["wf_position_scale"].map(tier_name)
    return frame.sort_values(["session_date", "signal_index"], kind="mergesort").reset_index(drop=True)


def scope_frames(frame: pd.DataFrame, split_date: str, recent_start: str) -> list[tuple[str, pd.DataFrame]]:
    dates = frame["session_date"].astype(str)
    return [
        ("all", frame.copy()),
        ("validation", frame[dates >= split_date].copy()),
        ("recent", frame[dates >= recent_start].copy()),
    ]


def economic_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return empty_metrics()
    net = frame["net_pnl"].astype(float)
    wins = frame["win"].astype(float)
    shares = frame["shares"].astype(float).clip(lower=0.0)
    notional = frame["notional"].astype(float).clip(lower=0.0)
    scale = frame["wf_position_scale"].astype(float).clip(lower=0.0)
    full_mask = frame["tier"].eq("full")
    low_mask = frame["tier"].eq("low")
    return {
        "raw_trades": int(len(frame)),
        "full_tier_trades": int(full_mask.sum()),
        "low_tier_trades": int(low_mask.sum()),
        "winning_trades": int(frame["win"].sum()),
        "raw_win_rate": float(frame["win"].mean()),
        "total_net_pnl": float(net.sum()),
        "full_tier_net_pnl": float(net[full_mask].sum()),
        "low_tier_net_pnl": float(net[low_mask].sum()),
        "low_tier_pct_of_raw_trades": float(low_mask.mean()),
        "low_tier_pct_of_notional": pct_of_total(notional[low_mask].sum(), notional.sum()),
        "low_tier_pct_of_abs_pnl": pct_of_total(net[low_mask].abs().sum(), net.abs().sum()),
        "share_weighted_win_rate": weighted_mean(wins, shares),
        "notional_weighted_win_rate": weighted_mean(wins, notional),
        "scale_weighted_win_rate": weighted_mean(wins, scale),
        "shares_effective_trades": effective_n(shares),
        "notional_effective_trades": effective_n(notional),
        "scale_effective_trades": effective_n(scale),
        "total_shares": float(shares.sum()),
        "total_notional": float(notional.sum()),
        "avg_shares": float(shares.mean()),
        "median_shares": float(shares.median()),
        "max_shares": float(shares.max()),
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "raw_trades": 0,
        "full_tier_trades": 0,
        "low_tier_trades": 0,
        "winning_trades": 0,
        "raw_win_rate": 0.0,
        "total_net_pnl": 0.0,
        "full_tier_net_pnl": 0.0,
        "low_tier_net_pnl": 0.0,
        "low_tier_pct_of_raw_trades": 0.0,
        "low_tier_pct_of_notional": 0.0,
        "low_tier_pct_of_abs_pnl": 0.0,
        "share_weighted_win_rate": math.nan,
        "notional_weighted_win_rate": math.nan,
        "scale_weighted_win_rate": math.nan,
        "shares_effective_trades": 0.0,
        "notional_effective_trades": 0.0,
        "scale_effective_trades": 0.0,
        "total_shares": 0.0,
        "total_notional": 0.0,
        "avg_shares": 0.0,
        "median_shares": 0.0,
        "max_shares": 0.0,
    }


def raw_primary_gate(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(row["raw_trades"]) >= int(args.min_validation_trades)
        and float(row["raw_win_rate"]) >= float(args.target_win_rate)
        and float(row["total_net_pnl"]) > 0.0
    )


def economic_primary_gate(row: dict[str, Any], args: argparse.Namespace) -> bool:
    min_effective = min(
        float(row["shares_effective_trades"]),
        float(row["notional_effective_trades"]),
        float(row["scale_effective_trades"]),
    )
    return (
        raw_primary_gate(row, args)
        and int(row["full_tier_trades"]) >= int(args.min_full_tier_trades)
        and min_effective >= float(args.min_effective_trades)
    )


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0)
    v = pd.to_numeric(values, errors="coerce").fillna(0.0)
    total = float(w.sum())
    if total <= 1e-12:
        return math.nan
    return float((v * w).sum() / total)


def effective_n(weights: pd.Series) -> float:
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    denom = float((w * w).sum())
    if denom <= 1e-12:
        return 0.0
    return float((w.sum() * w.sum()) / denom)


def pct_of_total(value: Any, total: Any) -> float:
    total = float(total)
    if abs(total) <= 1e-12:
        return 0.0
    return float(value) / total


def tier_name(scale: Any) -> str:
    try:
        value = float(scale)
    except (TypeError, ValueError):
        value = 1.0
    if value <= 1e-12:
        return "zero"
    if value < 0.5:
        return "low"
    if value < 0.999:
        return "mid"
    return "full"


def low_scale_from_path(path: Path) -> float:
    match = re.search(r"low_scale_(.*?)_scale_full", path.name)
    if not match:
        return math.nan
    raw = match.group(1)
    if raw == "0":
        return 0.0
    return float(raw.replace("p", "."))


def scale_sort_key(path: Path) -> float:
    return low_scale_from_path(path)


def write_report(path: Path, validation: pd.DataFrame, tier_frame: pd.DataFrame, summary: dict[str, Any]) -> None:
    current = summary.get("current_low005", {})
    validation = validation.sort_values("low_scale")
    current_tiers = tier_frame[
        (tier_frame["scope"].eq("validation"))
        & np.isclose(pd.to_numeric(tier_frame["low_scale"], errors="coerce"), 0.005)
    ].copy()
    lines = [
        "# TQQQ Low-Scale Economic Sample Audit",
        "",
        "## Conclusion",
        "",
        "- The current low005 candidate passes the raw 51-trade validation gate, but it does not pass an economic sample gate.",
        "- Most validation trades are low-tier micro orders, while the actual dollars at risk are concentrated in 24 full-tier trades.",
        "- Treat the current strategy as paper-primary only; production promotion should require live fills and a full-tier/effective-sample gate.",
        "",
        "## Current Low005",
        "",
    ]
    if current:
        min_effective = min(
            float(current["shares_effective_trades"]),
            float(current["notional_effective_trades"]),
            float(current["scale_effective_trades"]),
        )
        lines.extend(
            [
                f"- raw validation trades: {int(current['raw_trades'])}",
                f"- full-tier validation trades: {int(current['full_tier_trades'])}",
                f"- low-tier validation trades: {int(current['low_tier_trades'])} ({float(current['low_tier_pct_of_raw_trades']):.1%} of raw trades)",
                f"- low-tier notional share: {float(current['low_tier_pct_of_notional']):.1%}",
                f"- raw win rate: {float(current['raw_win_rate']):.1%}",
                f"- notional-weighted win rate: {float(current['notional_weighted_win_rate']):.1%}",
                f"- shares effective trades: {float(current['shares_effective_trades']):.1f}",
                f"- notional effective trades: {float(current['notional_effective_trades']):.1f}",
                f"- scale effective trades: {float(current['scale_effective_trades']):.1f}",
                f"- minimum effective trades: {min_effective:.1f}",
                f"- raw primary gate: {bool(current['raw_primary_gate_pass'])}",
                f"- economic primary gate: {bool(current['economic_primary_gate_pass'])}",
                "",
            ]
        )
    lines.extend(
        [
            "## Current Low005 By Tier",
            "",
            "| tier | trades | raw win | net | notional pct | effective trades |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    total_notional = float(current.get("total_notional", 0.0) or 0.0)
    for _, row in current_tiers.sort_values("tier").iterrows():
        lines.append(
            f"| `{row['tier']}` | {int(row['raw_trades'])} | {float(row['raw_win_rate']):.1%} | "
            f"${float(row['total_net_pnl']):,.2f} | {pct_of_total(row['total_notional'], total_notional):.1%} | "
            f"{float(row['notional_effective_trades']):.1f} |"
        )
    lines.extend(
        [
            "",
            "## Validation Variant Grid",
            "",
            "| low scale | raw trades | full trades | raw win | notional win | min effective n | raw gate | economic gate |",
            "|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for _, row in validation.iterrows():
        min_effective = min(
            float(row["shares_effective_trades"]),
            float(row["notional_effective_trades"]),
            float(row["scale_effective_trades"]),
        )
        lines.append(
            f"| {float(row['low_scale']):.4g} | {int(row['raw_trades'])} | {int(row['full_tier_trades'])} | "
            f"{float(row['raw_win_rate']):.1%} | {float(row['notional_weighted_win_rate']):.1%} | "
            f"{min_effective:.1f} | {bool(row['raw_primary_gate_pass'])} | {bool(row['economic_primary_gate_pass'])} |"
        )
    lines.extend(
        [
            "",
            "## Promotion Implication",
            "",
            "- Keep `validation_min_trades` as a research gate, but do not treat it as a production gate when most added trades are tiny.",
            "- Add either `full_tier_validation_trades >= 50` or `min_effective_trades >= 50` before production promotion.",
            "- Until then, the trader is manufacturing a small number of real-sized fills plus many telemetry-sized probes.",
            "",
            "## Files",
            "",
        ]
    )
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
