from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


try:
    from scripts.tqqq_live_config import broker_remark_prefix_from_env, broker_remark_prefix_with_colon
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import broker_remark_prefix_from_env, broker_remark_prefix_with_colon  # type: ignore


STRATEGY_REMARK_PREFIX = broker_remark_prefix_with_colon(broker_remark_prefix_from_env())
MUTATING_ACTIONS = {"place_order", "place_exit_order", "cancel_order", "cancel_stale_entry_timeout"}
TRADE_CODE = "US.TQQQ"
OPEN_ORDER_STATUSES = {
    "SUBMITTING",
    "SUBMITTED",
    "WAITING_SUBMIT",
    "FILLED_PART",
}
READY_CALC_AUDIT_FIELDS = [
    "deployment_artifact",
    "model_bundle",
    "model_bundle_loaded",
    "threshold_source",
    "thresholds",
    "soft_fill_threshold",
    "feature_columns",
]


def main() -> int:
    global STRATEGY_REMARK_PREFIX
    parser = argparse.ArgumentParser(description="Check daily TQQQ live-paper plus Futu broker-paper/REAL outputs.")
    parser.add_argument("--session-date", required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Daily outer dir, e.g. data/live/tqqq_futu_sim_paper/YYYY-MM-DD.")
    parser.add_argument("--broker-dir", type=Path)
    parser.add_argument("--broker-prefix", choices=("futu_sim", "futu_real"), default="futu_sim")
    parser.add_argument("--strategy-remark-prefix", default=STRATEGY_REMARK_PREFIX.rstrip(":"))
    args = parser.parse_args()
    STRATEGY_REMARK_PREFIX = broker_remark_prefix_with_colon(args.strategy_remark_prefix)

    report = build_check(
        str(args.session_date),
        args.out_dir,
        broker_dir=args.broker_dir,
        broker_prefix=args.broker_prefix,
        strategy_remark_prefix=args.strategy_remark_prefix,
    )
    output_stem = "daily_futu_sim_check" if args.broker_prefix == "futu_sim" else "daily_futu_real_check"
    json_path = args.out_dir / f"{output_stem}_{args.session_date}.json"
    md_path = args.out_dir / f"{output_stem}_{args.session_date}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def build_check(
    session_date: str,
    out_dir: Path,
    *,
    broker_dir: Path | None = None,
    broker_prefix: str = "futu_sim",
    strategy_remark_prefix: str | None = None,
) -> dict[str, Any]:
    global STRATEGY_REMARK_PREFIX
    STRATEGY_REMARK_PREFIX = broker_remark_prefix_with_colon(strategy_remark_prefix or broker_remark_prefix_from_env())
    broker_dir = broker_dir or out_dir / ("broker_real" if broker_prefix == "futu_real" else "broker_sim")
    paths = {
        "local_summary": out_dir / f"paper_summary_{session_date}.json",
        "local_report": out_dir / f"paper_report_{session_date}.md",
        "local_state": out_dir / f"paper_state_{session_date}.json",
        "local_bars": out_dir / f"futu_sub_1m_bars_{session_date}.csv",
        "local_events": out_dir / f"paper_events_{session_date}.jsonl",
        "local_calc": out_dir / f"calc_logs_{session_date}.jsonl",
        "local_signals": out_dir / f"live_signal_candidates_{session_date}.csv",
        "local_orders": out_dir / f"paper_orders_{session_date}.csv",
        "local_trades": out_dir / f"paper_trades_{session_date}.csv",
        "manifest": out_dir / f"daily_run_manifest_{session_date}.json",
        "broker_summary": broker_dir / f"{broker_prefix}_summary_{session_date}.json",
        "broker_report": broker_dir / f"{broker_prefix}_report_{session_date}.md",
        "broker_plan": broker_dir / f"{broker_prefix}_plan_{session_date}.csv",
        "broker_orders": broker_dir / f"{broker_prefix}_broker_orders_{session_date}.csv",
        "broker_positions": broker_dir / f"{broker_prefix}_positions_{session_date}.csv",
        "broker_accinfo": broker_dir / f"{broker_prefix}_accinfo_{session_date}.csv",
        "broker_submit": broker_dir / f"{broker_prefix}_submit_results_{session_date}.csv",
        "broker_cancel": broker_dir / f"{broker_prefix}_cancel_results_{session_date}.csv",
        "broker_exit_decisions": broker_dir / f"{broker_prefix}_exit_decisions_{session_date}.csv",
        "broker_exit_submit": broker_dir / f"{broker_prefix}_exit_submit_results_{session_date}.csv",
        "broker_ledger": broker_dir / f"{broker_prefix}_local_ledger.csv",
        "broker_sync_events": out_dir / f"broker_sync_events_{session_date}.jsonl",
        "reconciliation_csv": out_dir / f"broker_local_reconciliation_{session_date}.csv",
        "reconciliation_json": out_dir / f"broker_local_reconciliation_{session_date}.json",
        "reconciliation_md": out_dir / f"broker_local_reconciliation_{session_date}.md",
    }
    if broker_prefix == "futu_real":
        paths["real_preflight_check"] = broker_dir / f"real_preflight_check_{session_date}.json"
        paths["real_order_blotter_csv"] = out_dir / f"real_order_blotter_{session_date}.csv"
        paths["real_order_blotter_json"] = out_dir / f"real_order_blotter_{session_date}.json"
        paths["real_order_blotter_md"] = out_dir / f"real_order_blotter_{session_date}.md"
    checks: dict[str, dict[str, Any]] = {}
    checks["out_dir_exists"] = check_bool(out_dir.exists(), str(out_dir))
    checks["broker_dir_exists"] = check_bool(broker_dir.exists(), str(broker_dir))
    optional_zero_row_files = {"local_signals", "local_orders", "local_trades"}
    for key, path in paths.items():
        if key in optional_zero_row_files and not path.exists():
            continue
        checks[f"{key}_exists"] = check_bool(path.exists(), str(path))
    csv_file_keys = {
        "local_bars",
        "local_signals",
        "local_orders",
        "local_trades",
        "broker_plan",
        "broker_orders",
        "broker_positions",
        "broker_accinfo",
        "broker_submit",
        "broker_cancel",
        "broker_exit_decisions",
        "broker_exit_submit",
        "broker_ledger",
        "reconciliation_csv",
    }
    if broker_prefix == "futu_real":
        csv_file_keys.add("real_order_blotter_csv")
    for key in sorted(csv_file_keys):
        path = paths[key]
        if key in optional_zero_row_files and not path.exists():
            continue
        detail = csv_parse_detail(path)
        checks[f"{key}_parse_ok"] = check_bool(detail == "ok", detail)

    local_summary = read_json(paths["local_summary"])
    manifest = read_json(paths["manifest"])
    broker_summary = read_json(paths["broker_summary"])
    reconciliation_summary = read_json(paths["reconciliation_json"])
    real_order_blotter = read_json(paths["real_order_blotter_json"]) if broker_prefix == "futu_real" else {}
    local_calc_events = read_jsonl(paths["local_calc"])
    local_calc_type_counts = event_type_counts(local_calc_events)
    entry_duplicate_submit_keys = duplicate_successful_mutation_keys(
        paths["broker_submit"],
        action="place_order",
        session_date=session_date,
    )
    exit_duplicate_submit_keys = duplicate_successful_mutation_keys(
        paths["broker_exit_submit"],
        action="place_exit_order",
        session_date=session_date,
    )
    checks["local_summary_parse"] = check_bool(bool(local_summary), str(paths["local_summary"]))
    checks["manifest_parse"] = check_bool(bool(manifest), str(paths["manifest"]))
    expected_manifest_mode = "real" if broker_prefix == "futu_real" else "sim"
    checks["manifest_mode"] = check_bool(
        str(manifest.get("mode", "")) == expected_manifest_mode,
        str(manifest.get("mode", "")),
    )
    checks["manifest_session_date"] = check_bool(
        str(manifest.get("session_date", "")) == session_date,
        str(manifest.get("session_date", "")),
    )
    checks["broker_summary_parse"] = check_bool(bool(broker_summary), str(paths["broker_summary"]))
    checks["reconciliation_summary_parse"] = check_bool(bool(reconciliation_summary), str(paths["reconciliation_json"]))

    counts = {
        "local_bars_rows": csv_rows(paths["local_bars"]),
        "local_event_rows": jsonl_rows(paths["local_events"]),
        "local_calc_rows": jsonl_rows(paths["local_calc"]),
        "local_event_parse_error_rows": jsonl_parse_error_rows(paths["local_events"]),
        "local_calc_parse_error_rows": jsonl_parse_error_rows(paths["local_calc"]),
        "local_calc_session_mismatch_rows": calc_session_mismatch_rows(local_calc_events, session_date),
        "local_calc_live_signal_engine_ready_rows": int(local_calc_type_counts.get("live_signal_engine_ready", 0)),
        "local_calc_event_type_counts": dict(sorted(local_calc_type_counts.items())),
        "local_signal_rows": csv_rows(paths["local_signals"]),
        "local_order_rows": csv_rows(paths["local_orders"]),
        "local_trade_rows": csv_rows(paths["local_trades"]),
        "broker_plan_rows": csv_rows(paths["broker_plan"]),
        "broker_order_rows": csv_rows(paths["broker_orders"]),
        "broker_submit_rows": csv_rows(paths["broker_submit"]),
        "broker_cancel_rows": csv_rows(paths["broker_cancel"]),
        "broker_exit_decision_rows": csv_rows(paths["broker_exit_decisions"]),
        "broker_exit_submit_rows": csv_rows(paths["broker_exit_submit"]),
        "broker_ledger_rows": csv_rows(paths["broker_ledger"]),
        "real_order_blotter_rows": csv_rows(paths["real_order_blotter_csv"]) if broker_prefix == "futu_real" else 0,
        "reconciliation_rows": csv_rows(paths["reconciliation_csv"]),
        "broker_submit_ret_error_rows": csv_ret_errors(paths["broker_submit"]),
        "broker_cancel_ret_error_rows": csv_ret_errors(paths["broker_cancel"]),
        "broker_exit_submit_ret_error_rows": csv_ret_errors(paths["broker_exit_submit"]),
        "broker_api_mutation_rows": mutation_row_count(
            [paths["broker_submit"], paths["broker_cancel"], paths["broker_exit_submit"]],
            session_date=session_date,
        ),
        "broker_ledger_mutation_rows": mutation_row_count(
            [paths["broker_ledger"]],
            session_date=session_date,
        ),
        "broker_mutation_rows": mutation_row_count(
            [paths["broker_submit"], paths["broker_cancel"], paths["broker_exit_submit"], paths["broker_ledger"]],
            session_date=session_date,
        ),
        "broker_api_mutation_unscoped_rows": mutation_unscoped_rows(
            [paths["broker_submit"], paths["broker_cancel"], paths["broker_exit_submit"]],
        ),
        "broker_ledger_mutation_unscoped_rows": mutation_unscoped_rows(
            [paths["broker_ledger"]],
        ),
        "broker_mutation_unscoped_rows": mutation_unscoped_rows(
            [paths["broker_submit"], paths["broker_cancel"], paths["broker_exit_submit"], paths["broker_ledger"]],
        ),
        "broker_mutation_unattributed_rows": mutation_unattributed_rows(
            [paths["broker_submit"], paths["broker_cancel"], paths["broker_exit_submit"]],
            session_date=session_date,
        ),
        "broker_ledger_unattributed_mutation_rows": mutation_unattributed_rows(
            [paths["broker_ledger"]],
            session_date=session_date,
        ),
        "broker_positions_query_error_rows": csv_query_errors(paths["broker_positions"]),
        "broker_accinfo_query_error_rows": csv_query_errors(paths["broker_accinfo"]),
        "broker_sync_event_rows": jsonl_rows(paths["broker_sync_events"]),
        "broker_sync_parse_error_rows": jsonl_parse_error_rows(paths["broker_sync_events"]),
        "broker_sync_failed_rows": jsonl_status_rows(paths["broker_sync_events"], "failed"),
        "broker_entry_submit_duplicate_key_count": int(len(entry_duplicate_submit_keys)),
        "broker_exit_submit_duplicate_key_count": int(len(exit_duplicate_submit_keys)),
        **broker_exposure_counts(paths["broker_orders"], paths["broker_positions"]),
    }
    checks["local_events_parse_ok"] = check_bool(
        counts["local_event_parse_error_rows"] == 0,
        str(counts["local_event_parse_error_rows"]),
    )
    checks["local_calc_parse_ok"] = check_bool(
        counts["local_calc_parse_error_rows"] == 0,
        str(counts["local_calc_parse_error_rows"]),
    )
    checks["broker_sync_events_parse_ok"] = check_bool(
        counts["broker_sync_parse_error_rows"] == 0,
        str(counts["broker_sync_parse_error_rows"]),
    )
    checks["broker_sync_events_present"] = check_bool(
        counts["broker_sync_event_rows"] > 0,
        str(counts["broker_sync_event_rows"]),
    )
    checks["broker_sync_no_failures"] = check_bool(
        counts["broker_sync_failed_rows"] == 0,
        str(counts["broker_sync_failed_rows"]),
    )
    checks["broker_positions_query_ok"] = check_bool(
        counts["broker_positions_query_error_rows"] == 0,
        str(counts["broker_positions_query_error_rows"]),
    )
    checks["broker_accinfo_query_ok"] = check_bool(
        counts["broker_accinfo_query_error_rows"] == 0,
        str(counts["broker_accinfo_query_error_rows"]),
    )
    checks["broker_entry_submit_keys_unique"] = check_bool(
        not entry_duplicate_submit_keys,
        ",".join(entry_duplicate_submit_keys),
    )
    checks["broker_exit_submit_keys_unique"] = check_bool(
        not exit_duplicate_submit_keys,
        ",".join(exit_duplicate_submit_keys),
    )
    if broker_prefix == "futu_real":
        preflight_check = read_json(paths["real_preflight_check"])
        checks["real_preflight_check_parse"] = check_bool(bool(preflight_check), str(paths["real_preflight_check"]))
        checks["real_preflight_check_passed"] = check_bool(
            bool(preflight_check.get("passed")),
            str(preflight_check.get("passed", "")),
        )
        manifest_config = manifest.get("config", {}) if isinstance(manifest.get("config"), dict) else {}
        checks["manifest_real_account_set"] = check_bool(
            bool(manifest_config.get("futu_acc_id_set")),
            str(manifest_config.get("futu_acc_id_set", "")),
        )
        manifest_max_submit_orders = int_field(manifest_config.get("broker_max_submit_orders"), default=-1)
        checks["manifest_broker_max_submit_orders_positive"] = check_bool(
            manifest_max_submit_orders > 0,
            f"broker_max_submit_orders={manifest_config.get('broker_max_submit_orders')}",
        )
        preflight_summary = preflight_check.get("summary", {}) if isinstance(preflight_check.get("summary"), dict) else {}
        preflight_acc_id = account_id(preflight_summary)
        broker_acc_id = account_id(broker_summary)
        checks["real_preflight_account_matches_broker"] = check_bool(
            preflight_acc_id > 0 and broker_acc_id > 0 and preflight_acc_id == broker_acc_id,
            f"preflight_acc_id={preflight_acc_id} broker_acc_id={broker_acc_id}",
        )
        checks["real_order_blotter_parse"] = check_bool(bool(real_order_blotter), str(paths["real_order_blotter_json"]))
        blotter_summary = real_order_blotter.get("summary", {}) if isinstance(real_order_blotter.get("summary"), dict) else {}
        checks["real_order_blotter_rows_match"] = check_bool(
            int(blotter_summary.get("rows", 0) or 0) == counts["real_order_blotter_rows"],
            f"summary={blotter_summary.get('rows', 0)} file={counts['real_order_blotter_rows']}",
        )
        checks["real_order_blotter_attribution_ok"] = check_bool(
            bool(blotter_summary.get("attribution_ok", False)),
            f"unattributed={blotter_summary.get('unattributed_mutation_rows', '')}",
        )
        checks["real_order_blotter_session_scoping_ok"] = check_bool(
            bool(blotter_summary.get("session_scoping_ok", False)),
            f"unscoped={blotter_summary.get('unscoped_mutation_rows', '')}",
        )
        checks["real_order_blotter_mutation_rows_match"] = check_bool(
            int(blotter_summary.get("mutation_rows", 0) or 0) == counts["broker_mutation_rows"],
            f"summary={blotter_summary.get('mutation_rows', 0)} source={counts['broker_mutation_rows']}",
        )
        checks["broker_real_flat_position_at_end"] = check_bool(
            float(counts["broker_tqqq_position_abs_qty"]) <= 0.0,
            f"qty={counts['broker_tqqq_position_abs_qty']} rows={counts['broker_tqqq_position_rows']}",
        )
        checks["broker_real_no_open_orders_at_end"] = check_bool(
            int(counts["broker_tqqq_open_order_rows"]) == 0,
            (
                f"total={counts['broker_tqqq_open_order_rows']} "
                f"strategy={counts['broker_strategy_open_order_rows']} "
                f"non_strategy={counts['broker_non_strategy_tqqq_open_order_rows']}"
            ),
        )

    if local_summary:
        calc_log_events = int(local_summary.get("calc_log_events", 0))
        ready_events = [row for row in local_calc_events if row.get("type") == "live_signal_engine_ready"]
        checks["local_live_signals_enabled"] = check_bool(
            bool(local_summary.get("live_signals_enabled")),
            str(local_summary.get("live_signals_enabled")),
        )
        checks["local_bars_seen"] = check_bool(int(local_summary.get("bars_seen", 0)) > 0, str(local_summary.get("bars_seen", 0)))
        checks["local_calc_log_events_present"] = check_bool(
            calc_log_events > 0 and counts["local_calc_rows"] > 0,
            f"summary={calc_log_events} file={counts['local_calc_rows']}",
        )
        checks["local_calc_log_events"] = check_bool(
            calc_log_events == counts["local_calc_rows"],
            f"summary={calc_log_events} file={counts['local_calc_rows']}",
        )
        if bool(local_summary.get("live_signals_enabled")):
            checks["local_calc_live_signal_engine_ready_present"] = check_bool(
                bool(ready_events),
                f"ready_events={len(ready_events)}",
            )
            checks["local_calc_events_session_scoped"] = check_bool(
                counts["local_calc_session_mismatch_rows"] == 0,
                str(counts["local_calc_session_mismatch_rows"]),
            )
            missing_ready_fields = missing_ready_calc_audit_fields(ready_events[-1]) if ready_events else READY_CALC_AUDIT_FIELDS
            checks["local_calc_ready_audit_fields_present"] = check_bool(
                not missing_ready_fields,
                ",".join(missing_ready_fields),
            )
        checks["local_signal_rows_match"] = check_bool(
            int(local_summary.get("live_signal_rows", 0)) == counts["local_signal_rows"],
            f"summary={local_summary.get('live_signal_rows')} file={counts['local_signal_rows']}",
        )
        checks["local_order_rows_match"] = check_bool(
            int(local_summary.get("order_events", 0)) == counts["local_order_rows"],
            f"summary={local_summary.get('order_events')} file={counts['local_order_rows']}",
        )
        checks["local_trade_rows_match"] = check_bool(
            int(local_summary.get("closed_trades", 0)) == counts["local_trade_rows"],
            f"summary={local_summary.get('closed_trades')} file={counts['local_trade_rows']}",
        )
        checks["local_flat_at_end"] = check_bool(
            int(local_summary.get("open_positions", 0)) == 0 and int(local_summary.get("pending_orders", 0)) == 0,
            f"open={local_summary.get('open_positions')} pending={local_summary.get('pending_orders')}",
        )
        if bool(local_summary.get("require_live_model_bundle")):
            loaded = bool(ready_events and ready_events[-1].get("model_bundle_loaded"))
            checks["local_model_bundle_loaded"] = check_bool(
                loaded,
                f"ready_events={len(ready_events)} model_bundle_loaded={ready_events[-1].get('model_bundle_loaded') if ready_events else ''}",
            )

    if broker_summary:
        submit_rows = int(broker_summary.get("submit_results", {}).get("rows", 0))
        cancel_rows = int(broker_summary.get("cancel_results", {}).get("rows", 0))
        exit_decision_rows = int(broker_summary.get("exit_decisions", {}).get("rows", 0))
        exit_submit_rows = int(broker_summary.get("exit_submit_results", {}).get("rows", 0))
        if broker_prefix == "futu_sim":
            checks["broker_simulate_only"] = check_bool(
                bool(broker_summary.get("uses_futu_simulate_only")),
                str(broker_summary.get("uses_futu_simulate_only")),
            )
        else:
            checks["broker_real_env"] = check_bool(
                str(broker_summary.get("trd_env", "")).upper() == "REAL"
                and not bool(broker_summary.get("uses_futu_simulate_only")),
                f"trd_env={broker_summary.get('trd_env')} uses_futu_simulate_only={broker_summary.get('uses_futu_simulate_only')}",
            )
            checks["broker_real_daily_executor_mode"] = check_bool(
                not bool(broker_summary.get("real_preflight"))
                and bool(broker_summary.get("real_mutation_enabled")),
                (
                    f"real_preflight={broker_summary.get('real_preflight')} "
                    f"real_mutation_enabled={broker_summary.get('real_mutation_enabled')}"
                ),
            )
            max_submit_orders = int_field(
                broker_summary.get("max_submit_orders", broker_summary.get("broker_max_submit_orders")),
                default=-1,
            )
            checks["broker_real_max_submit_orders_positive"] = check_bool(
                max_submit_orders > 0,
                f"max_submit_orders={broker_summary.get('max_submit_orders', broker_summary.get('broker_max_submit_orders'))}",
            )
            checks["broker_real_single_active_guard_enabled"] = check_bool(
                bool(broker_summary.get("single_active_guard")),
                f"single_active_guard={broker_summary.get('single_active_guard')}",
            )
        checks["broker_plan_rows_match"] = check_bool(
            int(broker_summary.get("plan_rows", 0)) == counts["broker_plan_rows"],
            f"summary={broker_summary.get('plan_rows')} file={counts['broker_plan_rows']}",
        )
        checks["broker_order_rows_match"] = check_bool(
            int(broker_summary.get("broker_orders_total", 0)) == counts["broker_order_rows"],
            f"summary={broker_summary.get('broker_orders_total')} file={counts['broker_order_rows']}",
        )
        checks["broker_submit_rows_match"] = check_bool(
            submit_rows == counts["broker_submit_rows"],
            f"summary={submit_rows} file={counts['broker_submit_rows']}",
        )
        checks["broker_submit_no_ret_errors"] = check_bool(
            result_ret_errors(broker_summary, "submit_results") == 0
            and counts["broker_submit_ret_error_rows"] == 0,
            f"summary={result_ret_errors(broker_summary, 'submit_results')} file={counts['broker_submit_ret_error_rows']}",
        )
        checks["broker_cancel_rows_match"] = check_bool(
            cancel_rows == counts["broker_cancel_rows"],
            f"summary={cancel_rows} file={counts['broker_cancel_rows']}",
        )
        checks["broker_cancel_no_ret_errors"] = check_bool(
            result_ret_errors(broker_summary, "cancel_results") == 0
            and counts["broker_cancel_ret_error_rows"] == 0,
            f"summary={result_ret_errors(broker_summary, 'cancel_results')} file={counts['broker_cancel_ret_error_rows']}",
        )
        checks["broker_exit_decision_rows_match"] = check_bool(
            exit_decision_rows == counts["broker_exit_decision_rows"],
            f"summary={exit_decision_rows} file={counts['broker_exit_decision_rows']}",
        )
        checks["broker_exit_submit_rows_match"] = check_bool(
            exit_submit_rows == counts["broker_exit_submit_rows"],
            f"summary={exit_submit_rows} file={counts['broker_exit_submit_rows']}",
        )
        checks["broker_exit_submit_no_ret_errors"] = check_bool(
            result_ret_errors(broker_summary, "exit_submit_results") == 0
            and counts["broker_exit_submit_ret_error_rows"] == 0,
            f"summary={result_ret_errors(broker_summary, 'exit_submit_results')} file={counts['broker_exit_submit_ret_error_rows']}",
        )
        checks["broker_ledger_covers_mutations"] = check_bool(
            counts["broker_ledger_mutation_rows"] >= counts["broker_api_mutation_rows"],
            f"ledger_session_mutations={counts['broker_ledger_mutation_rows']} api_mutations={counts['broker_api_mutation_rows']}",
        )
        if broker_prefix == "futu_real":
            checks["broker_mutation_records_attributed"] = check_bool(
                counts["broker_mutation_unattributed_rows"] == 0,
                str(counts["broker_mutation_unattributed_rows"]),
            )
            checks["broker_ledger_mutations_attributed"] = check_bool(
                counts["broker_ledger_unattributed_mutation_rows"] == 0,
                str(counts["broker_ledger_unattributed_mutation_rows"]),
            )
            checks["broker_mutation_records_session_scoped"] = check_bool(
                counts["broker_api_mutation_unscoped_rows"] == 0,
                str(counts["broker_api_mutation_unscoped_rows"]),
            )
            checks["broker_ledger_mutations_session_scoped"] = check_bool(
                counts["broker_ledger_mutation_unscoped_rows"] == 0,
                str(counts["broker_ledger_mutation_unscoped_rows"]),
            )
    if reconciliation_summary:
        recon_rows = int(reconciliation_summary.get("summary", {}).get("rows", 0))
        checks["reconciliation_rows_match"] = check_bool(
            recon_rows == counts["reconciliation_rows"],
            f"summary={recon_rows} file={counts['reconciliation_rows']}",
        )

    passed = all(bool(item["pass"]) for item in checks.values())
    return {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "out_dir": str(out_dir),
        "broker_dir": str(broker_dir),
        "broker_prefix": broker_prefix,
        "strategy_remark_prefix": STRATEGY_REMARK_PREFIX,
        "passed": passed,
        "counts": counts,
        "local_summary": summary_subset(local_summary),
        "manifest": summary_subset(manifest),
        "broker_summary": summary_subset(broker_summary),
        "real_order_blotter_summary": real_order_blotter.get("summary", {}) if real_order_blotter else {},
        "reconciliation_summary": reconciliation_summary.get("summary", {}) if reconciliation_summary else {},
        "checks": checks,
    }


def check_bool(value: bool, detail: str) -> dict[str, Any]:
    return {"pass": bool(value), "detail": detail}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def csv_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        return int(len(pd.read_csv(path)))
    except Exception:
        return 0


def csv_parse_detail(path: Path) -> str:
    if not path.exists():
        return "missing"
    if path.stat().st_size == 0:
        return "empty"
    try:
        pd.read_csv(path)
    except Exception as exc:
        return f"parse_error:{type(exc).__name__}"
    return "ok"


def csv_ret_errors(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        frame = pd.read_csv(path)
    except Exception:
        return 0
    if "ret" not in frame.columns:
        return 0
    ret = pd.to_numeric(frame["ret"], errors="coerce")
    return int(((ret.notna()) & (ret != 0)).sum())


def csv_query_errors(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        frame = pd.read_csv(path)
    except Exception:
        return 0
    if "query_error" not in frame.columns:
        return 0
    return int(frame["query_error"].fillna("").astype(str).str.len().gt(0).sum())


def jsonl_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    except OSError:
        return []
    return rows


def jsonl_parse_error_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    errors = 0
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    errors += 1
                    continue
                if not isinstance(value, dict):
                    errors += 1
    except OSError:
        return 1
    return errors


def jsonl_status_rows(path: Path, status: str) -> int:
    return sum(1 for row in read_jsonl(path) if str(row.get("status", "")) == status)


def event_type_counts(rows: list[dict[str, Any]]) -> Counter[str]:
    return Counter(str(row.get("type", "")) for row in rows if str(row.get("type", "")))


def calc_session_mismatch_rows(rows: list[dict[str, Any]], session_date: str) -> int:
    return sum(1 for row in rows if str(row.get("session_date", "")) != str(session_date))


def missing_ready_calc_audit_fields(row: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in READY_CALC_AUDIT_FIELDS:
        if key not in row:
            missing.append(key)
            continue
        value = row.get(key)
        if key in {"deployment_artifact", "model_bundle", "threshold_source"}:
            if not str(value or "").strip():
                missing.append(key)
        elif key == "thresholds":
            if not isinstance(value, dict) or not value:
                missing.append(key)
        elif key == "feature_columns":
            try:
                if int(value) <= 0:
                    missing.append(key)
            except (TypeError, ValueError):
                missing.append(key)
    return missing


def mutation_unattributed_rows(paths: list[Path], *, session_date: str) -> int:
    bad = 0
    for path in paths:
        frame = read_csv_frame(path)
        if frame.empty or "action" not in frame.columns:
            continue
        frame = scoped_session_rows(frame, session_date)
        actions = frame["action"].fillna("").astype(str)
        mutations = frame[actions.isin(MUTATING_ACTIONS)].copy()
        if mutations.empty:
            continue
        bad += int((~mutations.apply(mutation_row_attributed, axis=1)).sum())
    return bad


def mutation_unscoped_rows(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        frame = read_csv_frame(path)
        if frame.empty or "action" not in frame.columns:
            continue
        actions = frame["action"].fillna("").astype(str)
        mutations = frame[actions.isin(MUTATING_ACTIONS)].copy()
        if mutations.empty:
            continue
        if "session_date" not in mutations.columns:
            total += int(len(mutations))
        else:
            total += int(mutations["session_date"].fillna("").astype(str).eq("").sum())
    return total


def mutation_row_count(paths: list[Path], *, session_date: str) -> int:
    total = 0
    for path in paths:
        frame = read_csv_frame(path)
        if frame.empty or "action" not in frame.columns:
            continue
        frame = scoped_session_rows(frame, session_date)
        actions = frame["action"].fillna("").astype(str)
        total += int(actions.isin(MUTATING_ACTIONS).sum())
    return total


def read_csv_frame(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def scoped_session_rows(frame: pd.DataFrame, session_date: str) -> pd.DataFrame:
    if "session_date" not in frame.columns:
        return frame
    return frame[frame["session_date"].fillna("").astype(str) == str(session_date)].copy()


def mutation_row_attributed(row: pd.Series) -> bool:
    remark = str(row.get("remark", "") or "")
    if not remark.startswith(STRATEGY_REMARK_PREFIX):
        return False
    parsed_key = parse_exec_order_key(remark)
    explicit_key = str(row.get("exec_order_key", "") or "")
    return bool(parsed_key) and (not explicit_key or explicit_key == parsed_key)


def duplicate_successful_mutation_keys(path: Path, *, action: str, session_date: str) -> list[str]:
    frame = read_csv_frame(path)
    if frame.empty or "action" not in frame.columns or "ret" not in frame.columns:
        return []
    frame = scoped_session_rows(frame, session_date)
    actions = frame["action"].fillna("").astype(str)
    ret = pd.to_numeric(frame["ret"], errors="coerce")
    scoped = frame[actions.eq(action) & ret.eq(0)].copy()
    if scoped.empty:
        return []
    keys = [parse_exec_order_key(str(row.get("remark", "") or "")) for _, row in scoped.iterrows() if mutation_row_attributed(row)]
    counts = Counter(key for key in keys if key)
    return sorted(key for key, count in counts.items() if count > 1)


def parse_exec_order_key(remark: str) -> str:
    rest = str(remark or "")[len(STRATEGY_REMARK_PREFIX) :] if str(remark or "").startswith(STRATEGY_REMARK_PREFIX) else ""
    if not rest:
        return ""
    parts = rest.split(":")
    if parts[0] == "exit" and len(parts) >= 2:
        return parts[1]
    return parts[0]


def result_ret_errors(summary: dict[str, Any], key: str) -> int:
    value = summary.get(key, {})
    if not isinstance(value, dict):
        return 0
    return int(value.get("ret_error", 0) or 0)


def account_id(summary: dict[str, Any]) -> int:
    account = summary.get("account", {}) if isinstance(summary.get("account"), dict) else {}
    try:
        return int(account.get("acc_id", 0) or 0)
    except (TypeError, ValueError):
        return 0


def broker_exposure_counts(orders_path: Path, positions_path: Path) -> dict[str, int | float]:
    orders = read_csv_frame(orders_path)
    positions = read_csv_frame(positions_path)
    tqqq_positions = filter_code(positions, TRADE_CODE)
    tqqq_open_orders = open_orders(filter_code(orders, TRADE_CODE))
    strategy_open_orders = strategy_orders(tqqq_open_orders)
    return {
        "broker_tqqq_position_rows": int(len(tqqq_positions)),
        "broker_tqqq_position_abs_qty": float(round(position_abs_quantity(tqqq_positions), 6)),
        "broker_tqqq_open_order_rows": int(len(tqqq_open_orders)),
        "broker_strategy_open_order_rows": int(len(strategy_open_orders)),
        "broker_non_strategy_tqqq_open_order_rows": int(max(0, len(tqqq_open_orders) - len(strategy_open_orders))),
    }


def filter_code(frame: pd.DataFrame, code: str) -> pd.DataFrame:
    if frame.empty or "query_error" in frame.columns or "code" not in frame.columns:
        return frame.head(0).copy()
    return frame[frame["code"].fillna("").astype(str).eq(code)].copy()


def position_abs_quantity(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    total = 0.0
    for row in frame.to_dict("records"):
        total += abs(numeric_first(row, ["qty", "quantity", "can_sell_qty", "sellable_qty", "position_qty"]))
    return total


def open_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.head(0).copy()
    status_column = "order_status" if "order_status" in frame.columns else "status" if "status" in frame.columns else ""
    if not status_column:
        return frame.copy()
    status = frame[status_column].map(normalized_text)
    return frame[status.isin(OPEN_ORDER_STATUSES)].copy()


def strategy_orders(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "remark" not in frame.columns:
        return frame.head(0).copy()
    return frame[frame["remark"].fillna("").astype(str).str.startswith(STRATEGY_REMARK_PREFIX)].copy()


def normalized_text(value: Any) -> str:
    return str(value or "").split(".")[-1].upper()


def numeric_first(row: dict[str, Any], keys: list[str]) -> float:
    for key in keys:
        if key not in row:
            continue
        try:
            value = float(row.get(key) or 0.0)
        except (TypeError, ValueError):
            continue
        if pd.notna(value):
            return value
    return 0.0


def int_field(value: Any, *, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def summary_subset(summary: dict[str, Any]) -> dict[str, Any]:
    if not summary:
        return {}
    keys = [
        "bars_seen",
        "live_signal_rows",
        "calc_log_events",
        "order_events",
        "closed_trades",
        "daily_net",
        "open_positions",
        "pending_orders",
        "mode",
        "uses_futu_simulate_only",
        "trd_env",
        "real_preflight",
        "real_mutation_enabled",
        "max_submit_orders",
        "single_active_guard",
        "plan_rows",
        "plan_eligible_rows",
        "plan_blocked_by_max_submit_orders",
        "broker_orders_total",
        "broker_strategy_orders",
    ]
    return {key: summary.get(key) for key in keys if key in summary}


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# TQQQ Daily {report['broker_prefix']} Check",
        "",
        f"- generated_at_utc: `{report['generated_at_utc']}`",
        f"- session_date: `{report['session_date']}`",
        f"- passed: `{report['passed']}`",
        f"- out_dir: `{report['out_dir']}`",
        f"- broker_dir: `{report['broker_dir']}`",
        f"- broker_prefix: `{report['broker_prefix']}`",
        "",
        "## Counts",
        "",
    ]
    for key, value in report["counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Checks", ""])
    for key, value in report["checks"].items():
        mark = "PASS" if value["pass"] else "FAIL"
        lines.append(f"- {mark} `{key}`: {value['detail']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
