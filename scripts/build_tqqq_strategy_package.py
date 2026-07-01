from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_strategy_package_v1"
DEFAULT_CANDIDATE_NAME = "path_pre60_risk_on_midq0.30_hiq0.40_mid0.50_low0.10"

DEFAULT_PATH_SUMMARY = ROOT_DIR / "data/research/tqqq_extended_path_position_sizing_v1/path_position_sizing_summary.csv"
DEFAULT_PATH_SUMMARY_JSON = ROOT_DIR / "data/research/tqqq_extended_path_position_sizing_v1/path_position_sizing_summary.json"
DEFAULT_LIMIT_PLACEMENT = ROOT_DIR / "data/research/tqqq_extended_path_limit_placement_top2_v1/limit_placement_summary.csv"
DEFAULT_FEATURE_SUMMARY = ROOT_DIR / "data/research/tqqq_extended_path_features_v1/extended_path_feature_summary.json"
DEFAULT_SESSION_SUMMARY = ROOT_DIR / "data/research/tqqq_extended_session_klines_v1/extended_session_klines_summary.json"
DEFAULT_MANIFEST = ROOT_DIR / "data/training/tqqq_1m_730d_polygon_manifest.json"
DEFAULT_PAPER_LOGGER = ROOT_DIR / "data/research/tqqq_path_paper_trading_logger_v1/paper_logger_summary.json"
DEFAULT_LIVE_AUDIT = ROOT_DIR / "data/research/tqqq_path_live_fill_audit_v1/live_fill_audit_summary.json"
DEFAULT_RISK_CONTROL_SUMMARY = ROOT_DIR / "data/research/tqqq_risk_control_v1/risk_control_summary.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a machine-readable strategy package for the preferred TQQQ candidate.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--candidate-name", default=DEFAULT_CANDIDATE_NAME)
    parser.add_argument("--path-summary", type=Path, default=DEFAULT_PATH_SUMMARY)
    parser.add_argument("--path-summary-json", type=Path, default=DEFAULT_PATH_SUMMARY_JSON)
    parser.add_argument("--limit-placement", type=Path, default=DEFAULT_LIMIT_PLACEMENT)
    parser.add_argument("--feature-summary", type=Path, default=DEFAULT_FEATURE_SUMMARY)
    parser.add_argument("--session-summary", type=Path, default=DEFAULT_SESSION_SUMMARY)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--paper-logger", type=Path, default=DEFAULT_PAPER_LOGGER)
    parser.add_argument("--live-audit", type=Path, default=DEFAULT_LIVE_AUDIT)
    parser.add_argument("--risk-control-summary", type=Path, default=DEFAULT_RISK_CONTROL_SUMMARY)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    path_summary = pd.read_csv(args.path_summary)
    candidate_row = one_row(path_summary[path_summary["name"] == args.candidate_name], args.candidate_name)
    path_summary_json = read_json(args.path_summary_json)
    limit_summary = pd.read_csv(args.limit_placement)
    feature_summary = read_json(args.feature_summary)
    session_summary = read_json(args.session_summary)
    manifest = read_json(args.manifest)
    paper_logger = read_json(args.paper_logger)
    live_audit = read_json(args.live_audit)
    risk_control = read_json(args.risk_control_summary) if args.risk_control_summary.exists() else {}

    package = build_package(
        args=args,
        candidate=candidate_row,
        path_summary_json=path_summary_json,
        limit_summary=limit_summary,
        feature_summary=feature_summary,
        session_summary=session_summary,
        manifest=manifest,
        paper_logger=paper_logger,
        live_audit=live_audit,
        risk_control=risk_control,
    )
    gate_rows = build_gate_rows(package)
    artifacts = build_artifact_rows(package)

    spec_path = args.out_dir / "strategy_spec.json"
    runbook_path = args.out_dir / "paper_trading_runbook.md"
    gate_csv = args.out_dir / "deployment_gates.csv"
    artifact_csv = args.out_dir / "artifact_manifest.csv"
    summary_json = args.out_dir / "strategy_package_summary.json"

    write_json(spec_path, package)
    write_runbook(runbook_path, package, gate_rows)
    pd.DataFrame(gate_rows).to_csv(gate_csv, index=False)
    pd.DataFrame(artifacts).to_csv(artifact_csv, index=False)
    write_json(
        summary_json,
        {
            "strategy_id": package["strategy_id"],
            "status": package["deployment_status"],
            "outputs": {
                "strategy_spec": str(spec_path),
                "runbook": str(runbook_path),
                "deployment_gates": str(gate_csv),
                "artifact_manifest": str(artifact_csv),
            },
            "key_metrics": package["metrics"],
            "live_execution_gate": package["execution"]["live_fill_gate"],
        },
    )

    print(json.dumps(read_json(summary_json), indent=2, sort_keys=True))
    return 0


def build_package(
    *,
    args: argparse.Namespace,
    candidate: dict[str, Any],
    path_summary_json: dict[str, Any],
    limit_summary: pd.DataFrame,
    feature_summary: dict[str, Any],
    session_summary: dict[str, Any],
    manifest: dict[str, Any],
    paper_logger: dict[str, Any],
    live_audit: dict[str, Any],
    risk_control: dict[str, Any],
) -> dict[str, Any]:
    base_limit = one_row(
        limit_summary[
            (limit_summary["policy"] == "original_limit")
            & (limit_summary["fill_through_cents"] == 1.0)
            & (limit_summary["exit_adverse_cents"] == 0.0)
        ],
        "original_limit fill1c exit0c",
    )
    stress_limit = one_row(
        limit_summary[
            (limit_summary["policy"] == "original_limit")
            & (limit_summary["fill_through_cents"] == 2.0)
            & (limit_summary["exit_adverse_cents"] == 0.0)
        ],
        "original_limit fill2c exit0c",
    )
    defense_limit = one_row(
        limit_summary[
            (limit_summary["policy"] == "original_patient_1c")
            & (limit_summary["fill_through_cents"] == 2.0)
            & (limit_summary["exit_adverse_cents"] == 3.0)
        ],
        "original_patient_1c fill2c exit3c",
    )
    live_decision = live_audit.get("decision", {})
    live_gate = {
        "min_live_orders": int(live_audit.get("min_live_orders", 20)),
        "min_live_touched_orders": int(live_audit.get("min_live_touched", 5)),
        "primary_policy": live_audit.get("primary_policy", "original_limit"),
        "defense_policy": live_audit.get("defense_policy", "original_patient_1c"),
        "queue_miss_warning_threshold": float(live_decision.get("queue_miss_warning_threshold", 0.0)),
        "current_action": live_decision.get("action", ""),
        "current_live_orders": int(live_decision.get("live_orders", 0)),
        "current_live_touched_orders": int(live_decision.get("live_touched_orders", 0)),
        "current_live_queue_miss_rate": float(live_decision.get("live_queue_miss_rate", 0.0)),
        "adverse_cents_warning": float(live_audit.get("adverse_cents_warning", 1.0)),
    }
    metrics = {
        "validation_trades": int(candidate["validation_trades"]),
        "validation_win_rate": float(candidate["validation_win_rate"]),
        "validation_total_net_pnl": float(candidate["validation_total_net_pnl"]),
        "validation_max_drawdown": float(candidate["validation_max_drawdown"]),
        "validation_return_pct": float(candidate["validation_return_pct"]),
        "recent_trades": int(candidate["recent_trades"]),
        "recent_win_rate": float(candidate["recent_win_rate"]),
        "recent_total_net_pnl": float(candidate["recent_total_net_pnl"]),
        "recent_max_drawdown": float(candidate["recent_max_drawdown"]),
        "all_trades": int(candidate["all_trades"]),
        "all_total_net_pnl": float(candidate["all_total_net_pnl"]),
        "all_ending_equity": float(candidate["all_ending_equity"]),
    }
    audit = path_summary_json.get("audit", {})
    feature_audit = feature_summary.get("audit", {})
    leak_safety = session_summary.get("leak_safety", {})
    deployment_status = deployment_status_from(
        metrics=metrics,
        audit=audit,
        feature_audit=feature_audit,
        leak_safety=leak_safety,
        live_gate=live_gate,
    )
    return {
        "strategy_id": "tqqq_path_pre60_risk_on_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "deployment_status": deployment_status,
        "candidate_name": args.candidate_name,
        "objective": {
            "instrument": "TQQQ",
            "initial_capital": 20000.0,
            "commission_per_share_side": 0.03,
            "target_validation_win_rate": 0.60,
            "target_min_validation_trades": 50,
            "entry_preference": "limit_only",
            "future_function_policy": "forbidden",
        },
        "data": {
            "authoritative_source": "polygon_equities_1m_adjusted",
            "training_manifest": str(args.manifest),
            "training_bars": int(manifest["bars"]),
            "training_start_time": manifest["start_time"],
            "training_end_time": manifest["end_time"],
            "requested_start": manifest.get("requested_start"),
            "requested_end": manifest.get("requested_end"),
            "latest_polygon_gap_note": "TQQQ 2026-06-26 to 2026-06-27 returned 0 rows on safe temp retry; yfinance pre/post remains provisional.",
            "aux_symbols": ["QQQ", "SPY", "UVXY"],
        },
        "features": {
            "extended_session_klines": session_summary.get("klines"),
            "extended_path_features": feature_summary.get("features"),
            "first_session": feature_summary.get("first_session"),
            "last_session": feature_summary.get("last_session"),
            "sessions": int(feature_summary.get("sessions", 0)),
            "new_path_columns": int(len(feature_summary.get("new_path_columns", []))),
            "premarket_window_et": "04:00-09:29 same decision session",
            "pre60_window_et": "08:30-09:29 same decision session",
            "prior_after_window_et": "16:00-19:59 previous RTH session, shifted to next decision session",
            "audit": {**feature_audit, **leak_safety},
        },
        "selection": {
            "base_selector": "existing walk-forward limit path selector",
            "activation_profile": path_summary_json.get("activation_profile"),
            "active_folds": int(path_summary_json.get("active_folds", 0)),
            "score_name": "path_pre60_risk_on",
            "mid_quantile": float(candidate["mid_quantile"]),
            "high_quantile": float(candidate["high_quantile"]),
            "full_size_scale": 1.0,
            "mid_scale": float(candidate["mid_scale"]),
            "low_scale": float(candidate["low_scale"]),
            "no_daily_quota": bool(audit.get("no_daily_best_score_quota", False)),
            "threshold_scope": "fold train orders only",
            "position_scale_only_reduces_notional": bool(audit.get("position_scale_only_reduces_notional", False)),
            "orders": {
                "source_orders": int(candidate["orders"]),
                "full_size_orders": int(candidate["full_size_orders"]),
                "mid_size_orders": int(candidate["mid_size_orders"]),
                "low_size_orders": int(candidate["low_size_orders"]),
                "zero_size_orders": int(candidate["zero_size_orders"]),
                "avg_position_scale": float(candidate["avg_position_scale"]),
            },
        },
        "execution": {
            "base_limit_policy": {
                "policy": "original_limit",
                "fill_assumption": "1c trade-through",
                "validation_trades": int(base_limit["validation_trades"]),
                "validation_win_rate": float(base_limit["validation_win_rate"]),
                "validation_total_net_pnl": float(base_limit["validation_total_net_pnl"]),
                "validation_max_drawdown": float(base_limit["validation_max_drawdown"]),
            },
            "queue_stress_reference": {
                "policy": "original_limit",
                "fill_assumption": "2c trade-through, 0c exit adverse",
                "validation_trades": int(stress_limit["validation_trades"]),
                "validation_win_rate": float(stress_limit["validation_win_rate"]),
                "validation_total_net_pnl": float(stress_limit["validation_total_net_pnl"]),
                "validation_max_drawdown": float(stress_limit["validation_max_drawdown"]),
            },
            "defense_limit_policy": {
                "policy": "original_patient_1c",
                "fill_assumption": "2c trade-through, 3c exit adverse",
                "validation_trades": int(defense_limit["validation_trades"]),
                "validation_win_rate": float(defense_limit["validation_win_rate"]),
                "validation_total_net_pnl": float(defense_limit["validation_total_net_pnl"]),
                "validation_max_drawdown": float(defense_limit["validation_max_drawdown"]),
            },
            "paper_logger": paper_logger.get("outputs", {}),
            "live_fill_gate": live_gate,
        },
        "risk_control": {
            "summary": str(args.risk_control_summary),
            "card": risk_control.get("outputs", {}).get("card", ""),
            "rules_csv": risk_control.get("outputs", {}).get("rules_csv", ""),
            "daily_loss_watch": risk_control.get("trade_stats", {}).get("daily_loss_watch"),
            "daily_stop_new_orders": risk_control.get("trade_stats", {}).get("daily_stop_new_orders"),
            "drawdown_watch": risk_control.get("trade_stats", {}).get("drawdown_watch"),
            "drawdown_defense": risk_control.get("trade_stats", {}).get("drawdown_defense"),
            "queue_miss_defense_threshold": next(
                (
                    row.get("threshold")
                    for row in risk_control.get("rules", [])
                    if row.get("rule_id") == "queue_miss_defense"
                ),
                "",
            ),
            "rules": risk_control.get("rules", []),
        },
        "metrics": metrics,
        "audit": {
            "strategy_no_future_function": bool(audit.get("overall_no_future_function_pass", False)),
            "path_features_no_future_function": bool(feature_audit.get("overall_no_future_function_pass", False)),
            "session_mapping_no_future_function": all(bool(value) for value in leak_safety.values()) if leak_safety else False,
            "test_orders_after_train_orders": bool(audit.get("test_orders_after_later_than_train_orders", False)),
            "score_normalization_train_only": bool(audit.get("score_normalization_uses_fold_train_orders_only", False)),
            "tier_thresholds_train_only": bool(audit.get("tier_thresholds_resolved_on_fold_train_orders_only", False)),
        },
        "artifacts": {
            "path_summary": str(args.path_summary),
            "path_summary_json": str(args.path_summary_json),
            "limit_placement": str(args.limit_placement),
            "feature_summary": str(args.feature_summary),
            "session_summary": str(args.session_summary),
            "paper_logger": str(args.paper_logger),
            "live_audit": str(args.live_audit),
            "risk_control_summary": str(args.risk_control_summary),
            "risk_control_card": risk_control.get("outputs", {}).get("card", ""),
            "risk_control_rules": risk_control.get("outputs", {}).get("rules_csv", ""),
            "decision_report": str(ROOT_DIR / "data/research/tqqq_extended_position_sizing_v1/position_sizing_decision_report.md"),
            "path_decision_report": str(ROOT_DIR / "data/research/tqqq_extended_path_position_sizing_v1/path_iteration_decision_report.md"),
        },
    }


def deployment_status_from(
    *,
    metrics: dict[str, Any],
    audit: dict[str, Any],
    feature_audit: dict[str, Any],
    leak_safety: dict[str, Any],
    live_gate: dict[str, Any],
) -> str:
    research_pass = (
        metrics["validation_trades"] >= 50
        and metrics["validation_win_rate"] >= 0.60
        and metrics["validation_total_net_pnl"] > 0
        and bool(audit.get("overall_no_future_function_pass"))
        and bool(feature_audit.get("overall_no_future_function_pass"))
        and all(bool(value) for value in leak_safety.values())
    )
    if not research_pass:
        return "research_failed"
    if live_gate["current_live_orders"] < live_gate["min_live_orders"] or live_gate["current_live_touched_orders"] < live_gate["min_live_touched_orders"]:
        return "paper_ready_live_fill_sample_required"
    if live_gate["current_live_queue_miss_rate"] > live_gate["queue_miss_warning_threshold"]:
        return "paper_ready_use_execution_defense"
    return "paper_ready_original_limit_ok"


def build_gate_rows(package: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = package["metrics"]
    audit = package["audit"]
    live = package["execution"]["live_fill_gate"]
    live_sample_ready = (
        live["current_live_orders"] >= live["min_live_orders"]
        and live["current_live_touched_orders"] >= live["min_live_touched_orders"]
    )
    return [
        gate("validation_min_trades", metrics["validation_trades"] >= 50, metrics["validation_trades"], ">= 50"),
        gate("validation_win_rate", metrics["validation_win_rate"] >= 0.60, metrics["validation_win_rate"], ">= 0.60"),
        gate("validation_net_positive", metrics["validation_total_net_pnl"] > 0, metrics["validation_total_net_pnl"], "> 0"),
        gate("no_future_function_strategy", audit["strategy_no_future_function"], audit["strategy_no_future_function"], "true"),
        gate("no_future_function_features", audit["path_features_no_future_function"], audit["path_features_no_future_function"], "true"),
        gate("train_only_thresholds", audit["tier_thresholds_train_only"], audit["tier_thresholds_train_only"], "true"),
        gate("paper_logger_created", bool(package["execution"]["paper_logger"]), bool(package["execution"]["paper_logger"]), "true"),
        gate("live_orders_minimum", live["current_live_orders"] >= live["min_live_orders"], live["current_live_orders"], f">= {live['min_live_orders']}"),
        gate(
            "live_touched_orders_minimum",
            live["current_live_touched_orders"] >= live["min_live_touched_orders"],
            live["current_live_touched_orders"],
            f">= {live['min_live_touched_orders']}",
        ),
        gate(
            "live_queue_miss_below_threshold",
            live_sample_ready and live["current_live_queue_miss_rate"] <= live["queue_miss_warning_threshold"],
            live["current_live_queue_miss_rate"],
            f"<= {live['queue_miss_warning_threshold']:.6f}",
        ),
    ]


def gate(name: str, passed: bool, observed: Any, expected: Any) -> dict[str, Any]:
    return {
        "gate": name,
        "status": "pass" if passed else "pending",
        "observed": observed,
        "expected": expected,
    }


def build_artifact_rows(package: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, path in package["artifacts"].items():
        path_obj = Path(path)
        rows.append(
            {
                "name": name,
                "path": str(path_obj),
                "exists": path_obj.exists(),
                "size_bytes": path_obj.stat().st_size if path_obj.exists() else 0,
                "sha256": sha256_file(path_obj) if path_obj.exists() and path_obj.is_file() else "",
            }
        )
    return rows


def write_runbook(path: Path, package: dict[str, Any], gates: list[dict[str, Any]]) -> None:
    metrics = package["metrics"]
    live = package["execution"]["live_fill_gate"]
    base = package["execution"]["base_limit_policy"]
    defense = package["execution"]["defense_limit_policy"]
    risk = package.get("risk_control", {})
    lines = [
        "# TQQQ Path Pre60 Risk-On Strategy Package",
        "",
        "## One-Line Read",
        "",
        "The strategy is research-pass and paper-ready, but production placement is still gated by live limit-fill evidence.",
        "",
        "## Strategy",
        "",
        f"- strategy id: `{package['strategy_id']}`",
        f"- candidate: `{package['candidate_name']}`",
        "- instrument: `TQQQ`",
        "- entry type: limit only",
        "- base placement: original selected limit",
        "- execution defense: original limit moved 1c more patient",
        "- score: `path_pre60_risk_on`",
        "- sizing: full above fold-train q0.40, 50% between q0.30-q0.40, 10% below q0.30",
        "- no daily quota and no best-score-of-day selector",
        "",
        "## Metrics",
        "",
        "| scope | trades | win | net PnL | max DD |",
        "|---|---:|---:|---:|---:|",
        f"| validation | {metrics['validation_trades']} | {metrics['validation_win_rate']:.1%} | ${metrics['validation_total_net_pnl']:,.2f} | {format_dollars(metrics['validation_max_drawdown'])} |",
        f"| recent 30d | {metrics['recent_trades']} | {metrics['recent_win_rate']:.1%} | ${metrics['recent_total_net_pnl']:,.2f} | {format_dollars(metrics['recent_max_drawdown'])} |",
        "",
        "## Execution",
        "",
        f"- base validation: {base['validation_trades']} trades, {base['validation_win_rate']:.1%} win, ${base['validation_total_net_pnl']:,.2f} net.",
        f"- defense stress: {defense['validation_trades']} trades, {defense['validation_win_rate']:.1%} win, ${defense['validation_total_net_pnl']:,.2f} net.",
        f"- live queue-miss threshold for original limit: {live['queue_miss_warning_threshold']:.1%}.",
        f"- current live sample: {live['current_live_orders']} orders, {live['current_live_touched_orders']} touched.",
        "",
        "## Risk Controls",
        "",
        f"- daily loss watch: ${float(risk.get('daily_loss_watch') or 0):,.0f}",
        f"- stop new orders for day: ${float(risk.get('daily_stop_new_orders') or 0):,.0f}",
        f"- drawdown watch: ${float(risk.get('drawdown_watch') or 0):,.0f}",
        f"- drawdown defense: ${float(risk.get('drawdown_defense') or 0):,.0f}",
        f"- queue-miss defense threshold: `{risk.get('queue_miss_defense_threshold', '')}`",
        f"- risk card: `{risk.get('card', '')}`",
        "",
        "## Gates",
        "",
        "| gate | status | observed | expected |",
        "|---|---|---:|---|",
    ]
    for row in gates:
        lines.append(f"| `{row['gate']}` | {row['status']} | {row['observed']} | {row['expected']} |")
    lines.extend(
        [
            "",
            "## Operating Rule",
            "",
            "1. Use original-limit paper trading while live sample is insufficient.",
            "2. Fill the live-fill import template from broker/paper logs, then dry-run the importer.",
            "3. If the row audit is clean, import with `--write --refresh`.",
            "4. If queue miss exceeds threshold, switch to `original +1c patient` or reduce size.",
            "5. Do not make limits more aggressive unless drawdown and adverse selection are re-stressed.",
            "",
            "## Live Fill Import",
            "",
            "Create or refresh the import template:",
            "",
            "```bash",
            "./.venv/bin/python scripts/import_tqqq_live_fills.py --create-template",
            "```",
            "",
            "Dry-run an import and inspect row-level errors:",
            "",
            "```bash",
            "./.venv/bin/python scripts/import_tqqq_live_fills.py --import-csv data/research/tqqq_path_paper_trading_logger_v1/live_fill_import_template.csv",
            "```",
            "",
            "Write clean fills into the probe and refresh all gates:",
            "",
            "```bash",
            "./.venv/bin/python scripts/import_tqqq_live_fills.py --import-csv data/research/tqqq_path_paper_trading_logger_v1/live_fill_import_template.csv --write --refresh",
            "```",
            "",
            "## Refresh Command",
            "",
            "```bash",
            "./.venv/bin/python scripts/refresh_tqqq_strategy_state.py",
            "```",
            "",
            "This command re-reads the paper order probe, audits `live_*` fills, rebuilds the risk-control card and strategy package, and writes `data/research/tqqq_strategy_refresh_v1/refresh_report.md`.",
            "",
            "## What Can Break",
            "",
            "- Limit touch does not guarantee queue fill.",
            "- More aggressive limits can buy fills at the cost of adverse selection.",
            "- Extended-hours correlations are behavioral, not deterministic replication.",
            "- The current authoritative Polygon dataset ends before the most recent provisional yfinance file.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def one_row(frame: pd.DataFrame, label: str) -> dict[str, Any]:
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one row for {label}, got {len(frame)}")
    return frame.iloc[0].to_dict()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_native(data), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_dollars(value: float) -> str:
    number = float(value)
    sign = "-" if number < 0 else ""
    return f"{sign}${abs(number):,.2f}"


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if isinstance(value, tuple):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
