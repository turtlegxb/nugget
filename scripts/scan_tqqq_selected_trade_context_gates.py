from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_action_policy_q045_extended_context_inputs_20260628_v1"
    / "q045_top_orders_with_extended_context.csv"
)
DEFAULT_HISTORY = (
    ROOT_DIR
    / "data/research/tqqq_extended_path_features_polygon_refresh_20260627_v1"
    / "extended_path_features.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_selected_trade_context_gate_scan_v1"
DEFAULT_TRADE_FILES = [
    (
        "fill3c_exitadv3c",
        ROOT_DIR
        / "data/research/tqqq_fast_resolution_action_policy_fine_t065_s025_h45_q045_fill_stress_refresh_20260628_v1"
        / "fill3c_part100pct_minfill1_exitadv3c_trades.csv",
    ),
    (
        "fill3c_exitadv5c",
        ROOT_DIR
        / "data/research/tqqq_fast_resolution_action_policy_fine_t065_s025_h45_q045_fill_stress_refresh_20260628_v1"
        / "fill3c_part100pct_minfill1_exitadv5c_trades.csv",
    ),
    (
        "fill5c_exitadv3c",
        ROOT_DIR
        / "data/research/tqqq_fast_resolution_action_policy_fine_t065_s025_h45_q045_fill_stress_refresh_20260628_v1"
        / "fill5c_part100pct_minfill1_exitadv3c_trades.csv",
    ),
    (
        "fill5c_exitadv5c",
        ROOT_DIR
        / "data/research/tqqq_fast_resolution_action_policy_fine_t065_s025_h45_q045_fill_stress_refresh_20260628_v1"
        / "fill5c_part100pct_minfill1_exitadv5c_trades.csv",
    ),
]
DEFAULT_FEATURES = (
    "qqq_path_pre60_realized_vol",
    "tqqq_path_pre60_realized_vol",
    "qqq_path_pre60_range_pct",
    "tqqq_path_pre60_range_pct",
    "qqq_path_pre60_close_pos",
    "tqqq_path_pre60_close_pos",
    "qqq_path_prior_after_max_runup_pct",
    "tqqq_path_prior_after_max_runup_pct",
    "qqq_path_prior_after_max_drawdown_pct",
    "tqqq_path_prior_after_max_drawdown_pct",
    "x_path_pre60_risk_on_pct",
    "x_path_tqqq_pre60_beta_residual_pct",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fast causal context-gate scan for already-selected one-order-per-session TQQQ trade files. "
            "This is valid for q0.45-style selected orders where dropping/scaling a session cannot unblock "
            "another selected order in the same session."
        )
    )
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--history-features", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--trade-file", action="append", default=None, help="label:/path/to/trades.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    parser.add_argument("--quantiles", default="0.20,0.35,0.50,0.65,0.80")
    parser.add_argument("--directions", default="high,low")
    parser.add_argument("--fail-actions", default="drop,scale_0p25,scale_0p5")
    parser.add_argument("--validation-start", default="2025-10-27")
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--min-train-feature-sessions", type=int, default=80)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--max-results", type=int, default=200)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    orders = load_orders(args.orders)
    history = load_history(args.history_features)
    features = available_features(parse_str_csv(args.features), orders, history)
    trade_files = parse_trade_files(args.trade_file)
    trades_by_label = {label: load_trades(path) for label, path in trade_files}
    all_trade_dates = [str(row) for trades in trades_by_label.values() for row in trades["session_date"].tolist()]
    recent_start = (date.fromisoformat(max(all_trade_dates)) - timedelta(days=int(args.recent_days))).isoformat()

    audit = {
        "orders": str(args.orders),
        "history_features": str(args.history_features),
        "one_order_per_session": int(orders.groupby("session_date").size().max()) == 1,
        "thresholds_from_wf_train_window_only": True,
        "chronological_train_before_session_all_pass": bool(
            (orders["wf_train_end"].astype(str) < orders["session_date"].astype(str)).all()
        ),
        "drop_or_scale_only_no_entry_reselection": True,
    }
    if not audit["one_order_per_session"]:
        raise RuntimeError("This fast scanner requires at most one selected order per session.")

    gate_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    thresholds_cache: dict[tuple[str, str, str, float], float | None] = {}
    quantiles = parse_float_csv(args.quantiles)
    directions = parse_str_csv(args.directions)
    fail_actions = parse_str_csv(args.fail_actions)

    baselines = {}
    for label, trades in trades_by_label.items():
        base = scenario_row(
            gate_name="baseline",
            feature="none",
            direction="all",
            quantile=math.nan,
            fail_action="none",
            scenario_label=label,
            source_orders=len(orders),
            pass_orders=len(orders),
            fail_orders=0,
            trades=trades,
            validation_start=args.validation_start,
            recent_start=recent_start,
            args=args,
        )
        baseline_rows.append(base)
        baselines[label] = base

    for feature in features:
        for direction in directions:
            if direction not in {"high", "low"}:
                raise ValueError(f"Unsupported direction: {direction}")
            for quantile in quantiles:
                gated_orders = apply_gate(
                    orders,
                    history,
                    feature,
                    direction,
                    quantile,
                    int(args.min_train_feature_sessions),
                    thresholds_cache,
                )
                pass_by_session = dict(zip(gated_orders["session_date"], gated_orders["gate_pass"], strict=True))
                pass_orders = int(gated_orders["gate_pass"].sum())
                fail_orders = int(len(gated_orders) - pass_orders)
                gate_name = f"{feature}|{direction}|q{quantile:.2f}"
                for fail_action in fail_actions:
                    for scenario_label, trades in trades_by_label.items():
                        adjusted = adjust_trades(trades, pass_by_session, fail_action)
                        row = scenario_row(
                            gate_name=gate_name,
                            feature=feature,
                            direction=direction,
                            quantile=quantile,
                            fail_action=fail_action,
                            scenario_label=scenario_label,
                            source_orders=len(orders),
                            pass_orders=pass_orders,
                            fail_orders=fail_orders,
                            trades=adjusted,
                            validation_start=args.validation_start,
                            recent_start=recent_start,
                            args=args,
                        )
                        base = baselines[scenario_label]
                        row["delta_validation_trades"] = int(row["validation_trades"]) - int(base["validation_trades"])
                        row["delta_validation_win_rate"] = round(
                            float(row["validation_win_rate"]) - float(base["validation_win_rate"]), 6
                        )
                        row["delta_validation_total_net_pnl"] = round(
                            float(row["validation_total_net_pnl"]) - float(base["validation_total_net_pnl"]), 6
                        )
                        row["delta_recent_total_net_pnl"] = round(
                            float(row["recent_total_net_pnl"]) - float(base["recent_total_net_pnl"]), 6
                        )
                        row["promotable_scenario"] = bool(
                            row["manufacturing_pass"] and float(row["delta_validation_total_net_pnl"]) >= 0.0
                        )
                        gate_rows.append(row)

    gate_rows.sort(key=scenario_sort_key, reverse=True)
    gate_summary = summarize_gates(gate_rows)
    gate_summary.sort(key=gate_sort_key, reverse=True)

    scenario_csv = args.out_dir / "selected_trade_context_gate_scenarios.csv"
    gate_csv = args.out_dir / "selected_trade_context_gate_summary.csv"
    baseline_csv = args.out_dir / "selected_trade_context_gate_baselines.csv"
    report_path = args.out_dir / "selected_trade_context_gate_report.md"
    summary_json = args.out_dir / "selected_trade_context_gate_summary.json"
    pd.DataFrame(gate_rows).to_csv(scenario_csv, index=False)
    pd.DataFrame(gate_summary).to_csv(gate_csv, index=False)
    pd.DataFrame(baseline_rows).to_csv(baseline_csv, index=False)

    summary = {
        "out_dir": str(args.out_dir),
        "features": features,
        "trade_files": [{"label": label, "path": str(path)} for label, path in trade_files],
        "validation_start": args.validation_start,
        "recent_start": recent_start,
        "rows": len(gate_rows),
        "audit": audit,
        "baselines": baseline_rows,
        "top_scenarios": gate_rows[: int(args.max_results)],
        "top_gates": gate_summary[: int(args.max_results)],
        "outputs": {
            "scenario_csv": str(scenario_csv),
            "gate_summary_csv": str(gate_csv),
            "baseline_csv": str(baseline_csv),
            "report": str(report_path),
            "summary_json": str(summary_json),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_orders(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    required = {"wf_train_start", "wf_train_end", "session_date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"Orders missing required columns: {missing}")
    return frame.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def load_history(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    return frame.sort_values("session_date").reset_index(drop=True)


def load_trades(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["session_date"] = frame["session_date"].astype(str)
    frame["net_pnl"] = pd.to_numeric(frame["net_pnl"], errors="coerce").fillna(0.0)
    frame["net_per_share"] = pd.to_numeric(frame["net_per_share"], errors="coerce").fillna(0.0)
    return frame.sort_values(["session_date", "entry_index", "exit_index"]).reset_index(drop=True)


def parse_trade_files(values: list[str] | None) -> list[tuple[str, Path]]:
    if not values:
        return DEFAULT_TRADE_FILES
    out = []
    for value in values:
        if ":" not in value:
            raise ValueError("--trade-file must be label:/path/to/trades.csv")
        label, raw_path = value.split(":", 1)
        out.append((label.strip(), Path(raw_path)))
    return out


def available_features(candidates: list[str], orders: pd.DataFrame, history: pd.DataFrame) -> list[str]:
    out = []
    for feature in candidates:
        if feature in orders.columns and feature in history.columns:
            values = pd.to_numeric(history[feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
            if values.notna().sum() >= 80 and values.nunique(dropna=True) >= 5:
                out.append(feature)
    if not out:
        raise RuntimeError("No requested features are available in both orders and history.")
    return out


def apply_gate(
    orders: pd.DataFrame,
    history: pd.DataFrame,
    feature: str,
    direction: str,
    quantile: float,
    min_train_sessions: int,
    cache: dict[tuple[str, str, str, float], float | None],
) -> pd.DataFrame:
    out = orders[["session_date", "wf_train_start", "wf_train_end", feature]].copy()
    passes = []
    thresholds = []
    for row in out.to_dict("records"):
        threshold = threshold_for_window(
            history,
            feature,
            str(row["wf_train_start"]),
            str(row["wf_train_end"]),
            quantile,
            min_train_sessions,
            cache,
        )
        value = finite_float(row.get(feature))
        if threshold is None:
            passed = True
        elif value is None:
            passed = False
        elif direction == "high":
            passed = value >= threshold
        else:
            passed = value <= threshold
        passes.append(bool(passed))
        thresholds.append(math.nan if threshold is None else threshold)
    out["gate_pass"] = passes
    out["gate_threshold"] = thresholds
    return out


def threshold_for_window(
    history: pd.DataFrame,
    feature: str,
    train_start: str,
    train_end: str,
    quantile: float,
    min_train_sessions: int,
    cache: dict[tuple[str, str, str, float], float | None],
) -> float | None:
    key = (feature, train_start, train_end, quantile)
    if key in cache:
        return cache[key]
    mask = history["session_date"].between(train_start, train_end)
    values = pd.to_numeric(history.loc[mask, feature], errors="coerce").replace([math.inf, -math.inf], math.nan)
    values = values.dropna()
    if len(values) < min_train_sessions:
        cache[key] = None
    else:
        cache[key] = float(values.quantile(quantile))
    return cache[key]


def adjust_trades(trades: pd.DataFrame, pass_by_session: dict[str, bool], fail_action: str) -> pd.DataFrame:
    out = trades.copy()
    gate_pass = out["session_date"].map(pass_by_session).fillna(False).astype(bool)
    out["gate_pass"] = gate_pass
    out["gate_fail"] = ~gate_pass
    if fail_action == "drop":
        out = out.loc[gate_pass].copy()
        out["adjusted_net_pnl"] = out["net_pnl"]
        return out.reset_index(drop=True)
    if fail_action.startswith("scale_"):
        scale = float(fail_action.removeprefix("scale_").replace("p", "."))
        out["adjusted_net_pnl"] = out["net_pnl"]
        out.loc[~gate_pass, "adjusted_net_pnl"] = out.loc[~gate_pass, "net_pnl"] * scale
        return out.reset_index(drop=True)
    raise ValueError(f"Unsupported fail action: {fail_action}")


def scenario_row(
    *,
    gate_name: str,
    feature: str,
    direction: str,
    quantile: float,
    fail_action: str,
    scenario_label: str,
    source_orders: int,
    pass_orders: int,
    fail_orders: int,
    trades: pd.DataFrame,
    validation_start: str,
    recent_start: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    row = {
        "gate_name": gate_name,
        "feature": feature,
        "direction": direction,
        "quantile": quantile,
        "fail_action": fail_action,
        "scenario_label": scenario_label,
        "source_orders": source_orders,
        "pass_orders": pass_orders,
        "fail_orders": fail_orders,
        **prefix_metrics("", metrics(trades, args.initial_capital)),
        **prefix_metrics("validation", metrics(trades[trades["session_date"] >= validation_start], args.initial_capital)),
        **prefix_metrics("recent", metrics(trades[trades["session_date"] >= recent_start], args.initial_capital)),
    }
    row.update(pass_flags(row, args))
    return row


def metrics(frame: pd.DataFrame, initial_capital: float) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "max_drawdown": 0.0,
            "worst_day": 0.0,
            "profit_factor": 0.0,
        }
    pnl = pd.to_numeric(frame.get("adjusted_net_pnl", frame["net_pnl"]), errors="coerce").fillna(0.0)
    wins = pnl[pnl > 0.0]
    losses = pnl[pnl <= 0.0]
    equity = float(initial_capital)
    peak = equity
    max_dd = 0.0
    for value in pnl.tolist():
        equity += float(value)
        peak = max(peak, equity)
        max_dd = min(max_dd, equity - peak)
    daily = pnl.groupby(frame["session_date"]).sum()
    gross_profit = float(wins.sum())
    gross_loss = -float(losses.sum())
    return {
        "trades": int(len(frame)),
        "win_rate": float((pnl > 0.0).mean()),
        "total_net_pnl": float(pnl.sum()),
        "max_drawdown": float(max_dd),
        "worst_day": float(min(0.0, daily.min())),
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else (999999.0 if gross_profit > 0 else 0.0),
    }


def prefix_metrics(prefix: str, row: dict[str, Any]) -> dict[str, Any]:
    stem = f"{prefix}_" if prefix else ""
    return {f"{stem}{key}": round(value, 6) if isinstance(value, float) else value for key, value in row.items()}


def pass_flags(row: dict[str, Any], args: argparse.Namespace) -> dict[str, bool]:
    flags = {
        "pass_validation_trades": int(row["validation_trades"]) >= int(args.min_validation_trades),
        "pass_validation_win": float(row["validation_win_rate"]) >= float(args.target_win_rate),
        "pass_validation_pnl": float(row["validation_total_net_pnl"]) > 0.0,
        "pass_validation_worst_day": float(row["validation_worst_day"]) >= -float(args.daily_loss_limit) - 1e-6,
        "pass_recent_pnl": float(row["recent_total_net_pnl"]) > 0.0,
    }
    flags["manufacturing_pass"] = all(flags.values())
    return flags


def summarize_gates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["gate_name"]),
            str(row["feature"]),
            str(row["direction"]),
            float(row["quantile"]),
            str(row["fail_action"]),
        )
        grouped[key].append(row)
    out = []
    for (gate_name, feature, direction, quantile, fail_action), group in grouped.items():
        out.append(
            {
                "gate_name": gate_name,
                "feature": feature,
                "direction": direction,
                "quantile": quantile,
                "fail_action": fail_action,
                "scenarios": len(group),
                "promotable_scenarios": sum(bool(row.get("promotable_scenario")) for row in group),
                "manufacturing_pass_scenarios": sum(bool(row.get("manufacturing_pass")) for row in group),
                "min_validation_trades": min(int(row["validation_trades"]) for row in group),
                "min_validation_win_rate": min(float(row["validation_win_rate"]) for row in group),
                "min_delta_validation_net": min(float(row["delta_validation_total_net_pnl"]) for row in group),
                "sum_delta_validation_net": sum(float(row["delta_validation_total_net_pnl"]) for row in group),
                "min_delta_recent_net": min(float(row["delta_recent_total_net_pnl"]) for row in group),
                "sum_validation_net": sum(float(row["validation_total_net_pnl"]) for row in group),
                "pass_orders": int(group[0]["pass_orders"]),
                "fail_orders": int(group[0]["fail_orders"]),
            }
        )
    return out


def scenario_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(row.get("promotable_scenario", False)),
        bool(row.get("manufacturing_pass", False)),
        float(row.get("delta_validation_total_net_pnl", 0.0)),
        float(row.get("validation_total_net_pnl", 0.0)),
        float(row.get("recent_total_net_pnl", 0.0)),
        int(row.get("validation_trades", 0)),
    )


def gate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row["promotable_scenarios"]),
        int(row["manufacturing_pass_scenarios"]),
        float(row["min_delta_validation_net"]),
        float(row["sum_delta_validation_net"]),
        float(row["min_validation_win_rate"]),
        int(row["min_validation_trades"]),
    )


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Selected-Trade Context Gate Scan",
        "",
        "## Summary",
        "",
        f"- source orders: `{summary['audit']['orders']}`",
        f"- history features: `{summary['audit']['history_features']}`",
        f"- scenario rows: {summary['rows']}",
        f"- one order per session: `{summary['audit']['one_order_per_session']}`",
        f"- chronological train before session: `{summary['audit']['chronological_train_before_session_all_pass']}`",
        "",
        "## Baselines",
        "",
        "| scenario | validation trades | validation win | validation net | validation DD | recent net | pass |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["baselines"]:
        lines.append(
            f"| `{row['scenario_label']}` | {row['validation_trades']} | {row['validation_win_rate']:.1%} | "
            f"${row['validation_total_net_pnl']:,.2f} | ${row['validation_max_drawdown']:,.2f} | "
            f"${row['recent_total_net_pnl']:,.2f} | `{row['manufacturing_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Top Gates",
            "",
            "| rank | feature | direction | q | action | pass/fail orders | promotable scenarios | min valid trades | min valid win | min delta valid net | sum delta valid net |",
            "|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, row in enumerate(summary["top_gates"][:30], start=1):
        lines.append(
            f"| {index} | `{row['feature']}` | `{row['direction']}` | {row['quantile']:.2f} | "
            f"`{row['fail_action']}` | {row['pass_orders']}/{row['fail_orders']} | "
            f"{row['promotable_scenarios']}/{row['scenarios']} | {row['min_validation_trades']} | "
            f"{row['min_validation_win_rate']:.1%} | ${row['min_delta_validation_net']:,.2f} | "
            f"${row['sum_delta_validation_net']:,.2f} |"
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            "- This scan uses already replayed stress trade files and does not retrain or reselect entries.",
            "- Thresholds are computed from each order's reconstructed walk-forward train window only.",
            "- Because q0.45 has at most one selected order per session, dropping/scaling a session cannot reveal a second selected order that the fast replay missed.",
            "- This is a research overlay scan; feature-family selection is still in-sample until baked into the original scanner.",
            "",
            "## Files",
            "",
            f"- scenario CSV: `{summary['outputs']['scenario_csv']}`",
            f"- gate summary CSV: `{summary['outputs']['gate_summary_csv']}`",
            f"- baseline CSV: `{summary['outputs']['baseline_csv']}`",
            f"- summary JSON: `{summary['outputs']['summary_json']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_str_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
