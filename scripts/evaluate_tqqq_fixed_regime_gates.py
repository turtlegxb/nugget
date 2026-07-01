from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_scalps import write_rows  # noqa: E402
from train_tqqq_leak_safe_v2 import (  # noqa: E402
    backtest_selected,
    flatten_metrics,
    hard_pass,
    no_leak_frame_check,
    research_pass,
    selection_no_leak_check,
    summarize,
    summarize_subset,
    summary_sort_key,
    threshold_column,
    validation_split_date,
)


DEFAULT_DATASET = ROOT_DIR / "data/research/sqqq_leak_safe_v3_barclose_t025_s035_h30/tqqq_leak_safe_dataset_v2.csv"
DEFAULT_MANIFEST = ROOT_DIR / "data/research/sqqq_leak_safe_v3_barclose_t025_s035_h30/feature_manifest_v2.csv"
DEFAULT_AUDIT = ROOT_DIR / "data/research/sqqq_leak_safe_v3_barclose_t025_s035_h30/leak_audit_v2.json"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/sqqq_leak_safe_v3_fixed_regime_round1"
DEFAULT_SPECS = (
    "all:all:0.50:first_gate_per_day;"
    "all:all:0.50:fixed_1030_decide;"
    "all:all:0.50:fixed_1130_decide;"
    "gap_pct:<=:0.30:first_gate_per_day;"
    "gap_pct:<=:0.40:first_gate_per_day;"
    "opening_range_30_pct:<=:0.40:first_gate_per_day;"
    "session_move_pct:<=:0.20:first_gate_per_day;"
    "range_pos_30:<=:0.40:fixed_1030_decide;"
    "opening_range_30_pct:>=:0.70:fixed_1030_decide;"
    "vwap_distance_pct:>=:0.60:fixed_1130_decide;"
    "vwap_distance_pct:<=:0.40:fixed_1130_decide;"
    "uvxy_session_move_pct:>=:0.70:fixed_1130_decide;"
    "uvxy_session_move_pct:<=:0.30:fixed_1130_decide;"
    "x_risk_on_session:<=:0.30:fixed_1130_decide;"
    "x_risk_on_session:<=:0.40:fixed_1130_decide;"
    "x_tqqq_minus_3qqq_session:<=:0.20:first_gate_per_day"
)


@dataclass(frozen=True)
class FixedGateSpec:
    feature: str
    op: str
    quantile: float
    mode: str

    @property
    def key(self) -> str:
        if self.op == "all":
            gate = "all"
        else:
            direction = "le" if self.op == "<=" else "ge"
            gate = f"{self.feature}_{direction}_q{self.quantile:.2f}"
        return f"{gate}|{self.mode}"


@dataclass(frozen=True)
class ResolvedGate:
    spec: FixedGateSpec
    threshold: float


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate predeclared causal walk-forward regime gates without fold-level rule selection."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--side", default="long")
    parser.add_argument("--specs", default=DEFAULT_SPECS)
    parser.add_argument("--train-sessions", type=int, default=120)
    parser.add_argument("--test-sessions", type=int, default=20)
    parser.add_argument("--warmup-sessions", type=int, default=120)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--exit-adverse-per-share", type=float, default=0.03)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.dataset)
    frame = frame[frame["side"].astype(str).eq(args.side)].copy().reset_index(drop=True)
    if frame.empty:
        raise RuntimeError(f"No rows for side={args.side}")
    manifest = pd.read_csv(args.manifest)
    manifest_features = {str(row.feature) for row in manifest.itertuples(index=False) if bool(row.model_use)}
    specs = parse_specs(args.specs, frame.columns, manifest_features)
    if not specs:
        raise RuntimeError("No usable fixed gate specs found")

    dates = sorted(str(value) for value in frame["session_date"].unique())
    date_ord = {session_date: index for index, session_date in enumerate(dates)}
    frame["date_ord"] = frame["session_date"].map(date_ord).astype(int)
    split_date = validation_split_date(dates)
    recent_start = date.fromisoformat(max(dates)) - timedelta(days=30)

    dataset_audit = json.loads(args.dataset_audit.read_text(encoding="utf-8")) if args.dataset_audit.exists() else {}
    leak_precheck = no_leak_frame_check(frame)
    if not leak_precheck["overall_pass"]:
        raise RuntimeError(f"Dataset no-leak precheck failed: {leak_precheck}")
    if not bool(dataset_audit.get("no_leak_checks", {}).get("overall_pass", False)):
        raise RuntimeError(f"Dataset audit did not pass: {args.dataset_audit}")

    summary_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    selected_paths: dict[str, str] = {}
    trades_paths: dict[str, str] = {}
    for spec in specs:
        selected, fold_rows = walk_forward_fixed_gate(frame, spec, dates, args)
        all_fold_rows.extend(fold_rows)
        safe_key = safe_name(spec.key)
        selected_path = args.out_dir / f"selected_{safe_key}.csv"
        trades_path = args.out_dir / f"trades_{safe_key}.csv"
        selected.to_csv(selected_path, index=False)
        selected_paths[spec.key] = str(selected_path)
        trades, execution_audit = backtest_selected(selected, args, mode="fixed_regime", quantile=spec.quantile)
        write_rows(trades_path, trades)
        trades_paths[spec.key] = str(trades_path)
        selection_no_leak = selection_no_leak_check(selected, "fixed_regime")
        row = {
            "strategy_key": spec.key,
            "feature": spec.feature,
            "op": spec.op,
            "quantile": spec.quantile,
            "mode": spec.mode,
            "selected_rows": len(selected),
            "selected_days": int(selected["session_date"].nunique()) if len(selected) else 0,
            "folds": len(fold_rows),
            "fold_no_leak_all_pass": all(bool(row["no_leak_pass"]) for row in fold_rows),
            **selection_no_leak,
            **execution_audit,
            **flatten_metrics(summarize(trades, split_date, recent_start)),
            "selected_csv": str(selected_path),
            "trades_csv": str(trades_path),
        }
        row["research_pass"] = research_pass(row)
        row["hard_pass"] = hard_pass(row)
        summary_rows.append(row)

    summary_rows.sort(key=summary_sort_key, reverse=True)
    write_rows(args.out_dir / "fixed_regime_summary.csv", summary_rows)
    write_rows(args.out_dir / "fixed_regime_fold_audit.csv", all_fold_rows)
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
        "specs": [spec.key for spec in specs],
        "dataset_no_leak_precheck": leak_precheck,
        "dataset_audit_overall_pass": True,
        "fold_no_leak_all_pass": all(bool(row["no_leak_pass"]) for row in all_fold_rows),
        "summary_csv": str(args.out_dir / "fixed_regime_summary.csv"),
        "fold_audit_csv": str(args.out_dir / "fixed_regime_fold_audit.csv"),
        "report": str(args.out_dir / "fixed_regime_report.md"),
        "top_rows": summary_rows[:20],
        "selected_paths": selected_paths,
        "trades_paths": trades_paths,
    }
    (args.out_dir / "fixed_regime_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "fixed_regime_report.md", summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_specs(raw: str, columns: pd.Index, manifest_features: set[str]) -> list[FixedGateSpec]:
    specs: list[FixedGateSpec] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [part.strip() for part in item.split(":")]
        if len(parts) != 4:
            raise ValueError(f"Invalid spec {item!r}; expected feature:op:quantile:mode")
        feature, op, quantile_raw, mode = parts
        if op not in {"<=", ">=", "all"}:
            raise ValueError(f"Invalid op in spec {item!r}")
        quantile = float(quantile_raw)
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"Invalid quantile in spec {item!r}")
        if op == "all":
            feature = "all"
        elif feature not in columns or feature not in manifest_features:
            continue
        if mode != "first_gate_per_day" and not (mode.startswith("fixed_") and mode.endswith("_decide")):
            raise ValueError(f"Invalid mode in spec {item!r}")
        specs.append(FixedGateSpec(feature=feature, op=op, quantile=quantile, mode=mode))
    return specs


def walk_forward_fixed_gate(
    frame: pd.DataFrame,
    spec: FixedGateSpec,
    dates: list[str],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    date_values = frame["date_ord"].to_numpy(dtype=int)
    selected_rows: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    fold_index = 0
    for test_start in range(args.warmup_sessions, len(dates), args.test_sessions):
        train_start = max(0, test_start - args.train_sessions)
        test_end = min(len(dates), test_start + args.test_sessions)
        train_mask = (date_values >= train_start) & (date_values < test_start)
        test_mask = (date_values >= test_start) & (date_values < test_end)
        if int(train_mask.sum()) < 1000 or int(test_mask.sum()) == 0:
            continue
        fold_index += 1
        train = frame.loc[train_mask].copy()
        test = frame.loc[test_mask].copy()
        train_dates = dates[train_start:test_start]
        test_dates = dates[test_start:test_end]
        gate = resolve_gate(train, spec)
        train_selected = prepare_selected(select_for_gate(train, gate), fold_index, gate)
        test_selected = prepare_selected(select_for_gate(test, gate), fold_index, gate)
        if len(test_selected):
            selected_rows.append(test_selected)
        train_trades, train_execution_audit = backtest_selected(train_selected, args, mode="fixed_regime", quantile=spec.quantile)
        train_metrics = summarize_subset(train_trades)
        chronological = bool(max(train_dates) < min(test_dates))
        leak_check = no_leak_frame_check(pd.concat([train, test], ignore_index=True))
        fold_rows.append(
            {
                "strategy_key": spec.key,
                "fold": fold_index,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "train_rows": len(train),
                "test_rows": len(test),
                "feature": spec.feature,
                "op": spec.op,
                "quantile": spec.quantile,
                "threshold": gate.threshold,
                "mode": spec.mode,
                "threshold_source": "train_feature_quantile_only",
                "train_selected_rows": len(train_selected),
                "test_selected_rows": len(test_selected),
                "test_selected_days": int(test_selected["session_date"].nunique()) if len(test_selected) else 0,
                **train_execution_audit,
                **prefix_metrics("train", train_metrics),
                "chronological_train_before_test": chronological,
                **leak_check,
                "no_leak_pass": chronological and leak_check["overall_pass"],
            }
        )
    if selected_rows:
        selected = pd.concat(selected_rows, ignore_index=True)
        return selected.sort_values(["session_date", "decision_index"]).reset_index(drop=True), fold_rows
    return frame.head(0).copy(), fold_rows


def resolve_gate(train: pd.DataFrame, spec: FixedGateSpec) -> ResolvedGate:
    if spec.op == "all":
        return ResolvedGate(spec=spec, threshold=math.nan)
    values = pd.to_numeric(train[spec.feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return ResolvedGate(spec=spec, threshold=math.nan)
    return ResolvedGate(spec=spec, threshold=float(values.quantile(spec.quantile)))


def select_for_gate(frame: pd.DataFrame, gate: ResolvedGate) -> pd.DataFrame:
    spec = gate.spec
    if spec.mode.startswith("fixed_") and spec.mode.endswith("_decide"):
        minute = fixed_mode_minute(spec.mode)
        base = frame[frame["order_start_minute"] > minute].sort_values(
            ["session_date", "order_start_minute", "decision_index"]
        )
        base = base.groupby("session_date", sort=False).head(1).reset_index(drop=True)
        return apply_gate(base, gate)
    gated = apply_gate(frame, gate).sort_values(["session_date", "decision_index"])
    if spec.mode == "first_gate_per_day":
        return gated.groupby("session_date", sort=False).head(1).reset_index(drop=True)
    raise ValueError(f"Unknown fixed gate mode: {spec.mode}")


def apply_gate(frame: pd.DataFrame, gate: ResolvedGate) -> pd.DataFrame:
    spec = gate.spec
    if spec.op == "all":
        return frame.copy()
    if math.isnan(gate.threshold):
        return frame.head(0).copy()
    values = pd.to_numeric(frame[spec.feature], errors="coerce")
    if spec.op == "<=":
        return frame[values <= gate.threshold].copy()
    if spec.op == ">=":
        return frame[values >= gate.threshold].copy()
    raise ValueError(f"Unknown op: {spec.op}")


def prepare_selected(frame: pd.DataFrame, fold_index: int, gate: ResolvedGate) -> pd.DataFrame:
    selected = frame.copy()
    selected["wf_fold"] = fold_index
    selected["wf_prob"] = 1.0
    selected[threshold_column(gate.spec.quantile)] = 0.0
    selected["regime_gate"] = gate.spec.key
    selected["regime_feature"] = gate.spec.feature
    selected["regime_op"] = gate.spec.op
    selected["regime_threshold"] = gate.threshold
    selected["regime_threshold_quantile"] = gate.spec.quantile
    selected["regime_mode"] = gate.spec.mode
    return selected


def fixed_mode_minute(mode: str) -> int:
    label = mode.removeprefix("fixed_").removesuffix("_decide")
    if len(label) != 4 or not label.isdigit():
        raise ValueError(f"Invalid fixed mode: {mode}")
    return int(label[:2]) * 60 + int(label[2:])


def prefix_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in metrics.items():
        if key == "outcomes":
            out[f"{prefix}_{key}"] = json.dumps(value, sort_keys=True)
        else:
            out[f"{prefix}_{key}"] = value
    return out


def safe_name(value: str) -> str:
    safe = []
    for char in value:
        safe.append(char if char.isalnum() else "_")
    return "".join(safe).strip("_")


def write_report(path: Path, summary: dict[str, Any]) -> None:
    top_rows = summary["top_rows"][:10]
    lines = [
        "# Fixed Leak-Safe Regime Gate Round",
        "",
        "## Conclusion",
        "",
        f"- dataset no-leak precheck: `{summary['dataset_no_leak_precheck']['overall_pass']}`",
        f"- fold no-leak all pass: `{summary['fold_no_leak_all_pass']}`",
        f"- evaluated specs: {len(summary['specs'])}",
        "",
        "## Top Rows",
        "",
        "| strategy | validation trades | validation win | validation net | all net | hard pass |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in top_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["strategy_key"]),
                    str(int(row["validation_trades"])),
                    f"{float(row['validation_win_rate']):.1%}",
                    f"${float(row['validation_total_net_pnl']):,.2f}",
                    f"${float(row['all_total_net_pnl']):,.2f}",
                    f"`{row['hard_pass']}`",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## No-Leak Rule",
            "",
            "Each spec is declared before evaluation. Per fold, the threshold is computed from the train feature quantile only, then applied unchanged to later test rows.",
            "",
            "## Files",
            "",
            f"- summary CSV: `{summary['summary_csv']}`",
            f"- fold audit CSV: `{summary['fold_audit_csv']}`",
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
