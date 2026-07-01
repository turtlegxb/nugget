#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SESSION_DATE="${1:-$(TZ=America/New_York date +%F)}"
TODAY_ET="$(TZ=America/New_York date +%F)"
OUT_ROOT="${NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT:-data/live/tqqq_real_preflight}"
OUT_DIR="${OUT_ROOT}/${SESSION_DATE}"
REAL_OUT_ROOT="${NUGGET_TQQQ_REAL_OUT_ROOT:-data/live/tqqq_futu_real_trade}"
READINESS_ROOT="${NUGGET_TQQQ_READINESS_ROOT:-data/live/tqqq_readiness}"
LAUNCH_PREVIEW_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT:-data/live/tqqq_real_launch_preview}"
PRETRADE_ROOT="${NUGGET_TQQQ_REAL_PRETRADE_ROOT:-data/live/tqqq_real_pretrade_checklist}"
LAUNCH_REFUSAL_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_REFUSAL_ROOT:-data/live/tqqq_real_launch_refusal}"
HEALTH_OUT_ROOT="${NUGGET_TQQQ_REAL_HEALTH_OUT_ROOT:-data/live/tqqq_real_health_snapshot}"
OPS_AUDIT_ROOT="${NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT:-data/live/tqqq_real_ops_audit}"
PRODUCTION_ROOT="${NUGGET_TQQQ_REAL_PRODUCTION_ROOT:-data/live/tqqq_real_production_readiness}"
STATUS_ROOT="${NUGGET_TQQQ_REAL_STATUS_ROOT:-data/live/tqqq_real_daily_status}"
EVIDENCE_ROOT="${NUGGET_TQQQ_REAL_EVIDENCE_ROOT:-data/live/tqqq_real_evidence_bundle}"
LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-data/live/tqqq_launchd}"
RERUN_ARCHIVE_ROOT="${NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT:-data/live/tqqq_real_rerun_archives}"

write_refusal_report() {
  local reason_code="$1"
  local message="$2"
  .venv/bin/python scripts/write_tqqq_real_refusal_report.py \
    --kind preflight \
    --session-date "$SESSION_DATE" \
    --out-dir "$OUT_DIR" \
    --reason-code "$reason_code" \
    --message "$message" \
    --expected-acc-id "${FUTU_ACC_ID:-0}" >/dev/null || true
}

refresh_preflight_operator_evidence() {
  local context="$1"
  local daily_out_dir="${REAL_OUT_ROOT}/${SESSION_DATE}"
  local broker_dir="${daily_out_dir}/broker_real"
  local preflight_report="${OUT_DIR}/real_preflight_check_${SESSION_DATE}.json"
  local pre_open_audit="${OPS_AUDIT_ROOT}/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json"
  local status_args=(
    --session-date "$SESSION_DATE"
    --out-root "$STATUS_ROOT"
    --daily-out-dir "$daily_out_dir"
    --broker-dir "$broker_dir"
    --readiness-root "$READINESS_ROOT"
    --pretrade-root "$PRETRADE_ROOT"
    --launch-refusal-root "$LAUNCH_REFUSAL_ROOT"
    --preflight-root "$OUT_ROOT"
    --health-root "$HEALTH_OUT_ROOT"
    --ops-audit-root "$OPS_AUDIT_ROOT"
    --production-root "$PRODUCTION_ROOT"
    --status-root "$STATUS_ROOT"
    --evidence-root "$EVIDENCE_ROOT"
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT"
    --launchd-out-root "$LAUNCHD_OUT_ROOT"
    --preflight-report "$preflight_report"
    --pre-open-audit "$pre_open_audit"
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
    --phase pre_open \
    --daily-out-dir "$daily_out_dir" \
    --broker-dir "$broker_dir" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --audit-out-dir "$OPS_AUDIT_ROOT/${SESSION_DATE}" \
    --preflight-report "$preflight_report" >/dev/null || true
  .venv/bin/python scripts/audit_tqqq_real_production_readiness.py \
    --session-date "$SESSION_DATE" \
    --out-root "$PRODUCTION_ROOT" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --preflight-report "$preflight_report" \
    --health-report "$HEALTH_OUT_ROOT/${SESSION_DATE}/futu_real_broker_health_check_${SESSION_DATE}.json" \
    --pre-open-audit "$pre_open_audit" \
    --post-run-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json" \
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
    --preflight-report "$preflight_report" \
    --health-dir "$HEALTH_OUT_ROOT/${SESSION_DATE}" \
    --pre-open-audit "$pre_open_audit" \
    --post-run-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json" \
    --production-readiness "$PRODUCTION_ROOT/${SESSION_DATE}/production_readiness_${SESSION_DATE}.json" \
    --operator-status "$STATUS_ROOT/${SESSION_DATE}/real_daily_status_${SESSION_DATE}.json" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" \
    --launchd-out-root "$LAUNCHD_OUT_ROOT" >/dev/null || true
}

refresh_preflight_refusal_evidence() {
  refresh_preflight_operator_evidence "preflight refusal"
}

refresh_preflight_success_evidence() {
  refresh_preflight_operator_evidence "preflight success"
}

refuse_preflight() {
  local reason_code="$1"
  local message="$2"
  write_refusal_report "$reason_code" "$message"
  refresh_preflight_refusal_evidence
  echo "$message" >&2
}

if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then
  REFUSAL_MESSAGE="Refusing REAL preflight: set FUTU_ACC_ID to the target non-MASTER REAL account id."
  refuse_preflight "missing_futu_acc_id" "$REFUSAL_MESSAGE"
  exit 2
fi

if [[ "$SESSION_DATE" != "$TODAY_ET" && "${NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION:-0}" != "1" ]]; then
  REFUSAL_MESSAGE="Refusing REAL preflight: session date ${SESSION_DATE} is not America/New_York today ${TODAY_ET}."
  refuse_preflight "session_date_not_today_et" "$REFUSAL_MESSAGE"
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

RUN_LOG="${LOG_DIR}/real_preflight_${SESSION_DATE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1

echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "session_date=${SESSION_DATE}"
echo "out_dir=${OUT_DIR}"
echo "run_log=${RUN_LOG}"
echo "mode=REAL read-only preflight"
echo "futu_acc_id=${FUTU_ACC_ID}"
echo "broker_order_remark_prefix=${BROKER_ORDER_REMARK_PREFIX}"

.venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
  --probe "$EMPTY_CANDIDATES" \
  --out-dir "$OUT_DIR" \
  --session-date "$SESSION_DATE" \
  --trd-env REAL \
  --acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --real-preflight

echo "running REAL preflight output checker..."
.venv/bin/python scripts/check_tqqq_futu_real_preflight_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --expected-acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX"

refresh_preflight_success_evidence

echo "finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "summary=${OUT_DIR}/futu_real_summary_${SESSION_DATE}.json"
echo "report=${OUT_DIR}/futu_real_report_${SESSION_DATE}.md"
echo "orders=${OUT_DIR}/futu_real_broker_orders_${SESSION_DATE}.csv"
echo "positions=${OUT_DIR}/futu_real_positions_${SESSION_DATE}.csv"
echo "accinfo=${OUT_DIR}/futu_real_accinfo_${SESSION_DATE}.csv"
echo "preflight_check=${OUT_DIR}/real_preflight_check_${SESSION_DATE}.json"
