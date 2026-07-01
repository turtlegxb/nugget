#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SESSION_DATE="${1:-$(TZ=America/New_York date +%F)}"
TODAY_ET="$(TZ=America/New_York date +%F)"
OUT_ROOT="${NUGGET_TQQQ_REAL_HEALTH_OUT_ROOT:-data/live/tqqq_real_health_snapshot}"
OUT_DIR="${OUT_ROOT}/${SESSION_DATE}"
REAL_OUT_ROOT="${NUGGET_TQQQ_REAL_OUT_ROOT:-data/live/tqqq_futu_real_trade}"
READINESS_ROOT="${NUGGET_TQQQ_READINESS_ROOT:-data/live/tqqq_readiness}"
LAUNCH_PREVIEW_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT:-data/live/tqqq_real_launch_preview}"
PRETRADE_ROOT="${NUGGET_TQQQ_REAL_PRETRADE_ROOT:-data/live/tqqq_real_pretrade_checklist}"
LAUNCH_REFUSAL_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_REFUSAL_ROOT:-data/live/tqqq_real_launch_refusal}"
PREFLIGHT_OUT_ROOT="${NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT:-data/live/tqqq_real_preflight}"
OPS_AUDIT_ROOT="${NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT:-data/live/tqqq_real_ops_audit}"
PRODUCTION_ROOT="${NUGGET_TQQQ_REAL_PRODUCTION_ROOT:-data/live/tqqq_real_production_readiness}"
STATUS_ROOT="${NUGGET_TQQQ_REAL_STATUS_ROOT:-data/live/tqqq_real_daily_status}"
EVIDENCE_ROOT="${NUGGET_TQQQ_REAL_EVIDENCE_ROOT:-data/live/tqqq_real_evidence_bundle}"
LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-data/live/tqqq_launchd}"
RERUN_ARCHIVE_ROOT="${NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT:-data/live/tqqq_real_rerun_archives}"

write_refusal_report() {
  local reason_code="$1"
  local message="$2"
  local args=(
    --kind health
    --session-date "$SESSION_DATE"
    --out-dir "$OUT_DIR"
    --reason-code "$reason_code"
    --message "$message"
    --expected-acc-id "${FUTU_ACC_ID:-0}"
  )
  if [[ "${NUGGET_TQQQ_REAL_HEALTH_REQUIRE_FLAT:-0}" == "1" ]]; then
    args+=(--require-flat)
  fi
  .venv/bin/python scripts/write_tqqq_real_refusal_report.py "${args[@]}" >/dev/null || true
}

refresh_health_operator_evidence() {
  local context="$1"
  local daily_out_dir="${REAL_OUT_ROOT}/${SESSION_DATE}"
  local broker_dir="${daily_out_dir}/broker_real"
  local health_report="${OUT_DIR}/futu_real_broker_health_check_${SESSION_DATE}.json"
  local post_run_audit="${OPS_AUDIT_ROOT}/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json"
  local status_args=(
    --session-date "$SESSION_DATE"
    --out-root "$STATUS_ROOT"
    --daily-out-dir "$daily_out_dir"
    --broker-dir "$broker_dir"
    --readiness-root "$READINESS_ROOT"
    --pretrade-root "$PRETRADE_ROOT"
    --launch-refusal-root "$LAUNCH_REFUSAL_ROOT"
    --preflight-root "$PREFLIGHT_OUT_ROOT"
    --health-root "$OUT_ROOT"
    --ops-audit-root "$OPS_AUDIT_ROOT"
    --production-root "$PRODUCTION_ROOT"
    --status-root "$STATUS_ROOT"
    --evidence-root "$EVIDENCE_ROOT"
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT"
    --launchd-out-root "$LAUNCHD_OUT_ROOT"
    --health-report "$health_report"
    --post-run-audit "$post_run_audit"
  )
  if [[ "$SESSION_DATE" != "$TODAY_ET" ]]; then
    status_args+=(--allow-non-today-status)
  fi
  if [[ -n "${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-}" ]]; then
    status_args+=(--kill-switch-path "$NUGGET_TQQQ_REAL_KILL_SWITCH_PATH")
  fi
  if [[ -n "${NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE:-}" ]]; then
    status_args+=(--market-calendar-override-file "$NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE")
  fi

  echo "refreshing REAL operator status/evidence after ${context}..." >&2
  .venv/bin/python scripts/audit_tqqq_real_daily_ops.py \
    --session-date "$SESSION_DATE" \
    --phase post_run \
    --daily-out-dir "$daily_out_dir" \
    --broker-dir "$broker_dir" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --preflight-report "$PREFLIGHT_OUT_ROOT/${SESSION_DATE}/real_preflight_check_${SESSION_DATE}.json" \
    --daily-index "$daily_out_dir/daily_run_index_${SESSION_DATE}.json" \
    --audit-out-dir "$OPS_AUDIT_ROOT/${SESSION_DATE}" \
    --health-report "$health_report" >/dev/null || true
  .venv/bin/python scripts/audit_tqqq_real_production_readiness.py \
    --session-date "$SESSION_DATE" \
    --out-root "$PRODUCTION_ROOT" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --preflight-report "$PREFLIGHT_OUT_ROOT/${SESSION_DATE}/real_preflight_check_${SESSION_DATE}.json" \
    --health-report "$health_report" \
    --pre-open-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json" \
    --post-run-audit "$post_run_audit" \
    --daily-index "$daily_out_dir/daily_run_index_${SESSION_DATE}.json" \
    --launchd-out-root "$LAUNCHD_OUT_ROOT" >/dev/null || true
  .venv/bin/python scripts/summarize_tqqq_real_daily_status.py "${status_args[@]}" >/dev/null || true
  .venv/bin/python scripts/archive_tqqq_real_daily_evidence_bundle.py \
    --session-date "$SESSION_DATE" \
    --out-root "$EVIDENCE_ROOT" \
    --daily-out-dir "$daily_out_dir" \
    --broker-dir "$broker_dir" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --launch-preview "$LAUNCH_PREVIEW_ROOT/${SESSION_DATE}/real_launch_preview_${SESSION_DATE}.json" \
    --pretrade-checklist "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_${SESSION_DATE}.json" \
    --pretrade-checklist-bundle-link "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_bundle_link_${SESSION_DATE}.json" \
    --launch-refusal "$LAUNCH_REFUSAL_ROOT/${SESSION_DATE}/real_daily_launch_refusal_${SESSION_DATE}.json" \
    --preflight-report "$PREFLIGHT_OUT_ROOT/${SESSION_DATE}/real_preflight_check_${SESSION_DATE}.json" \
    --health-dir "$OUT_DIR" \
    --health-report "$health_report" \
    --pre-open-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json" \
    --post-run-audit "$post_run_audit" \
    --production-readiness "$PRODUCTION_ROOT/${SESSION_DATE}/production_readiness_${SESSION_DATE}.json" \
    --operator-status "$STATUS_ROOT/${SESSION_DATE}/real_daily_status_${SESSION_DATE}.json" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" \
    --launchd-out-root "$LAUNCHD_OUT_ROOT" >/dev/null || true
}

refresh_health_refusal_evidence() {
  refresh_health_operator_evidence "health refusal"
}

refresh_health_success_evidence() {
  refresh_health_operator_evidence "health success"
}

refuse_health() {
  local reason_code="$1"
  local message="$2"
  write_refusal_report "$reason_code" "$message"
  refresh_health_refusal_evidence
  echo "$message" >&2
}

if [[ "${NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT:-}" != "1" ]]; then
  REFUSAL_MESSAGE="Refusing REAL health snapshot: set NUGGET_TQQQ_REAL_HEALTH_SNAPSHOT=1."
  refuse_health "missing_health_snapshot_gate" "$REFUSAL_MESSAGE"
  exit 2
fi
if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then
  REFUSAL_MESSAGE="Refusing REAL health snapshot: set FUTU_ACC_ID to the target non-MASTER REAL account id."
  refuse_health "missing_futu_acc_id" "$REFUSAL_MESSAGE"
  exit 2
fi

if [[ "$SESSION_DATE" != "$TODAY_ET" && "${NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION:-0}" != "1" ]]; then
  REFUSAL_MESSAGE="Refusing REAL health snapshot: session date ${SESSION_DATE} is not America/New_York today ${TODAY_ET}."
  refuse_health "session_date_not_today_et" "$REFUSAL_MESSAGE"
  echo "Set NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION=1 only for intentional historical troubleshooting." >&2
  exit 2
fi
LOG_DIR="${OUT_DIR}/logs"
EMPTY_CANDIDATES="data/tmp/empty_tqqq_candidate_orders.csv"
BROKER_ORDER_REMARK_PREFIX="${NUGGET_TQQQ_BROKER_REMARK_PREFIX:-nugget_tqqq_pct0088}"

mkdir -p "$LOG_DIR" data/tmp

if [[ ! -f "$EMPTY_CANDIDATES" ]]; then
  printf '%s\n' 'strategy_label,paper_policy,session_date,signal_time,signal_index,minute,side,paper_limit_price,entry_timeout_bars,estimated_intended_qty,wf_position_scale,ml_score,ml_fill_probability,wf_target_per_share,wf_stop_per_share,wf_max_hold_minutes' > "$EMPTY_CANDIDATES"
fi

RUN_LOG="${LOG_DIR}/real_health_snapshot_${SESSION_DATE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1

echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "mode=REAL read-only health snapshot"
echo "session_date=${SESSION_DATE}"
echo "out_dir=${OUT_DIR}"
echo "run_log=${RUN_LOG}"
echo "futu_acc_id=${FUTU_ACC_ID}"
echo "broker_order_remark_prefix=${BROKER_ORDER_REMARK_PREFIX}"
HEALTH_CHECK_ARGS=(--session-date "$SESSION_DATE" --out-dir "$OUT_DIR" --broker-prefix futu_real --expected-acc-id "$FUTU_ACC_ID")
HEALTH_CHECK_ARGS+=(--order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX")
if [[ "${NUGGET_TQQQ_REAL_HEALTH_REQUIRE_FLAT:-0}" == "1" ]]; then
  HEALTH_CHECK_ARGS+=(--require-flat)
  echo "require_flat=1"
else
  echo "require_flat=0"
fi

.venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
  --probe "$EMPTY_CANDIDATES" \
  --out-dir "$OUT_DIR" \
  --session-date "$SESSION_DATE" \
  --trd-env REAL \
  --acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --real-preflight

echo "running REAL broker health checker..."
.venv/bin/python scripts/check_tqqq_futu_broker_health_outputs.py "${HEALTH_CHECK_ARGS[@]}"

refresh_health_success_evidence

echo "finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "broker_summary=${OUT_DIR}/futu_real_summary_${SESSION_DATE}.json"
echo "broker_orders=${OUT_DIR}/futu_real_broker_orders_${SESSION_DATE}.csv"
echo "positions=${OUT_DIR}/futu_real_positions_${SESSION_DATE}.csv"
echo "accinfo=${OUT_DIR}/futu_real_accinfo_${SESSION_DATE}.csv"
echo "health_check=${OUT_DIR}/futu_real_broker_health_check_${SESSION_DATE}.json"
