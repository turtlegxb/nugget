#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRMATION_PHRASE="I_ACCEPT_REAL_TQQQ_TRADING"
SESSION_DATE="${1:-$(TZ=America/New_York date +%F)}"
TODAY_ET="$(TZ=America/New_York date +%F)"
OUT_ROOT="${NUGGET_TQQQ_REAL_OUT_ROOT:-data/live/tqqq_futu_real_trade}"
READINESS_ROOT="${NUGGET_TQQQ_READINESS_ROOT:-data/live/tqqq_readiness}"
LAUNCH_PREVIEW_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT:-data/live/tqqq_real_launch_preview}"
LAUNCH_REFUSAL_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_REFUSAL_ROOT:-data/live/tqqq_real_launch_refusal}"
LAUNCH_REFUSAL_DIR="${LAUNCH_REFUSAL_ROOT}/${SESSION_DATE}"
PRETRADE_ROOT="${NUGGET_TQQQ_REAL_PRETRADE_ROOT:-data/live/tqqq_real_pretrade_checklist}"
PREFLIGHT_OUT_ROOT="${NUGGET_TQQQ_REAL_PREFLIGHT_OUT_ROOT:-data/live/tqqq_real_preflight}"
HEALTH_OUT_ROOT="${NUGGET_TQQQ_REAL_HEALTH_OUT_ROOT:-data/live/tqqq_real_health_snapshot}"
OPS_AUDIT_ROOT="${NUGGET_TQQQ_REAL_OPS_AUDIT_ROOT:-data/live/tqqq_real_ops_audit}"
PRODUCTION_ROOT="${NUGGET_TQQQ_REAL_PRODUCTION_ROOT:-data/live/tqqq_real_production_readiness}"
STATUS_ROOT="${NUGGET_TQQQ_REAL_STATUS_ROOT:-data/live/tqqq_real_daily_status}"
EVIDENCE_ROOT="${NUGGET_TQQQ_REAL_EVIDENCE_ROOT:-data/live/tqqq_real_evidence_bundle}"
LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-data/live/tqqq_launchd}"
LAUNCHD_RENDERED_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_RENDERED_AGENT_DIR:-data/live/tqqq_launchd}"
LAUNCHD_INSTALLED_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR:-${HOME}/Library/LaunchAgents}"
LAUNCHD_ENV_FILE="${NUGGET_TQQQ_REAL_ENV_FILE:-${ROOT_DIR}/config/tqqq_real_launchd.env}"
KILL_SWITCH_PATH="${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-data/live/tqqq_real_kill_switch/REAL_TRADING_DISABLED.json}"
RERUN_ARCHIVE_ROOT="${NUGGET_TQQQ_REAL_RERUN_ARCHIVE_ROOT:-data/live/tqqq_real_rerun_archives}"

write_launch_refusal() {
  local reason_code="$1"
  local message="$2"
  .venv/bin/python scripts/write_tqqq_real_refusal_report.py \
    --kind daily_launch \
    --session-date "$SESSION_DATE" \
    --out-dir "$LAUNCH_REFUSAL_DIR" \
    --reason-code "$reason_code" \
    --message "$message" \
    --expected-acc-id "${FUTU_ACC_ID:-0}" >/dev/null || true
}

refresh_launch_refusal_evidence() {
  local daily_out_dir="${OUT_ROOT}/${SESSION_DATE}"
  local status_args=(
    --session-date "$SESSION_DATE"
    --out-root "$STATUS_ROOT"
    --daily-out-dir "$daily_out_dir"
    --readiness-root "$READINESS_ROOT"
    --pretrade-root "$PRETRADE_ROOT"
    --launch-refusal-root "$LAUNCH_REFUSAL_ROOT"
    --preflight-root "$PREFLIGHT_OUT_ROOT"
    --health-root "$HEALTH_OUT_ROOT"
    --ops-audit-root "$OPS_AUDIT_ROOT"
    --production-root "$PRODUCTION_ROOT"
    --status-root "$STATUS_ROOT"
    --evidence-root "$EVIDENCE_ROOT"
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT"
    --launchd-out-root "$LAUNCHD_OUT_ROOT"
    --launchd-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR"
    --installed-launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"
    --launchd-env-file "$LAUNCHD_ENV_FILE"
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

  echo "refreshing REAL operator status/evidence after launch refusal..." >&2
  .venv/bin/python scripts/summarize_tqqq_real_daily_status.py "${status_args[@]}" >/dev/null || true
  .venv/bin/python scripts/archive_tqqq_real_daily_evidence_bundle.py \
    --session-date "$SESSION_DATE" \
    --out-root "$EVIDENCE_ROOT" \
    --daily-out-dir "$daily_out_dir" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --launch-preview "$LAUNCH_PREVIEW_ROOT/${SESSION_DATE}/real_launch_preview_${SESSION_DATE}.json" \
    --pretrade-checklist "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_${SESSION_DATE}.json" \
    --pretrade-checklist-bundle-link "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_bundle_link_${SESSION_DATE}.json" \
    --launch-refusal "$LAUNCH_REFUSAL_DIR/real_daily_launch_refusal_${SESSION_DATE}.json" \
    --preflight-report "$PREFLIGHT_OUT_ROOT/${SESSION_DATE}/real_preflight_check_${SESSION_DATE}.json" \
    --health-dir "$HEALTH_OUT_ROOT/${SESSION_DATE}" \
    --pre-open-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json" \
    --post-run-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json" \
    --production-readiness "$PRODUCTION_ROOT/${SESSION_DATE}/production_readiness_${SESSION_DATE}.json" \
    --operator-status "$STATUS_ROOT/${SESSION_DATE}/real_daily_status_${SESSION_DATE}.json" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" \
    --launchd-out-root "$LAUNCHD_OUT_ROOT" >/dev/null || true
}

refuse_launch() {
  local reason_code="$1"
  local message="$2"
  write_launch_refusal "$reason_code" "$message"
  refresh_launch_refusal_evidence
  echo "$message" >&2
}

KILL_SWITCH_ARGS=(check)
KILL_SWITCH_ARGS+=(--kill-switch-path "$KILL_SWITCH_PATH")
if ! KILL_SWITCH_JSON="$(.venv/bin/python scripts/check_tqqq_real_kill_switch.py "${KILL_SWITCH_ARGS[@]}")"; then
  echo "$KILL_SWITCH_JSON" >&2
  REFUSAL_MESSAGE="Refusing REAL daily run: global REAL kill switch is active."
  refuse_launch "kill_switch_active" "$REFUSAL_MESSAGE"
  exit 2
fi

if [[ "${NUGGET_TQQQ_REAL_DAILY_ENABLED:-}" != "1" ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: set NUGGET_TQQQ_REAL_DAILY_ENABLED=1."
  refuse_launch "missing_real_daily_enabled_gate" "$REFUSAL_MESSAGE"
  exit 2
fi
if [[ "${NUGGET_ALLOW_REAL_TRADING:-}" != "1" ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: set NUGGET_ALLOW_REAL_TRADING=1."
  refuse_launch "missing_allow_real_trading_gate" "$REFUSAL_MESSAGE"
  exit 2
fi
if [[ "${NUGGET_REAL_TRADING_CONFIRMATION:-}" != "$CONFIRMATION_PHRASE" ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: set NUGGET_REAL_TRADING_CONFIRMATION=${CONFIRMATION_PHRASE}."
  refuse_launch "missing_real_trading_confirmation" "$REFUSAL_MESSAGE"
  exit 2
fi
if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: set FUTU_ACC_ID to the target non-MASTER REAL account id."
  refuse_launch "missing_futu_acc_id" "$REFUSAL_MESSAGE"
  exit 2
fi

if [[ "$SESSION_DATE" != "$TODAY_ET" ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: session date ${SESSION_DATE} is not America/New_York today ${TODAY_ET}."
  refuse_launch "session_date_not_today_et" "$REFUSAL_MESSAGE"
  echo "Use the current New York session date for REAL daily trading." >&2
  exit 2
fi
MARKET_SESSION_ARGS=(--session-date "$SESSION_DATE" --format env --fail-if-closed)
if [[ -n "${NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE:-}" ]]; then
  MARKET_SESSION_ARGS+=(--override-file "$NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE")
fi
MARKET_SESSION_STATUS=0
MARKET_SESSION_ENV="$(.venv/bin/python scripts/check_tqqq_us_market_session.py "${MARKET_SESSION_ARGS[@]}")" || MARKET_SESSION_STATUS=$?
if [[ "$MARKET_SESSION_STATUS" -ne 0 ]]; then
  if [[ "$MARKET_SESSION_STATUS" -eq 1 ]]; then
    REFUSAL_MESSAGE="Refusing REAL daily run: US market is closed for NY session ${SESSION_DATE}."
    refuse_launch "us_market_closed" "$REFUSAL_MESSAGE"
    echo "$MARKET_SESSION_ENV" >&2
    exit 2
  fi
  REFUSAL_MESSAGE="Refusing REAL daily run: US market session checker failed for NY session ${SESSION_DATE}."
  refuse_launch "us_market_session_checker_failed" "$REFUSAL_MESSAGE"
  echo "$MARKET_SESSION_ENV" >&2
  exit 2
fi
eval "$MARKET_SESSION_ENV"
OUT_DIR="${OUT_ROOT}/${SESSION_DATE}"
BROKER_OUT_DIR="${OUT_DIR}/broker_real"
PREFLIGHT_OUT_DIR="${PREFLIGHT_OUT_ROOT}/${SESSION_DATE}"
HEALTH_OUT_DIR="${HEALTH_OUT_ROOT}/${SESSION_DATE}"
LOG_DIR="${OUT_DIR}/logs"
LOCK_DIR="${OUT_DIR}/.real_daily_run.lock"
EMPTY_CANDIDATES="data/tmp/empty_tqqq_candidate_orders.csv"
STRATEGY_DIR="data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
ARTIFACT="${STRATEGY_DIR}/futu_live_deployment_artifact.json"
MODEL_BUNDLE="${NUGGET_TQQQ_LIVE_MODEL_BUNDLE:-${STRATEGY_DIR}/futu_live_model_bundle.joblib}"
LIVE_FEATURE_PARITY_REPORT="${NUGGET_TQQQ_LIVE_FEATURE_PARITY_REPORT:-${STRATEGY_DIR}/live_feature_builder_parity_audit/live_feature_builder_parity_2026-06-05.json}"
SIGNAL_CSV="${OUT_DIR}/live_signal_candidates_${SESSION_DATE}.csv"
BROKER_SYNC_EVENTS="${OUT_DIR}/broker_sync_events_${SESSION_DATE}.jsonl"

QUOTE_SESSION="${QUOTE_SESSION:-ALL}"
BOOTSTRAP_BARS="${BOOTSTRAP_BARS:-240}"
DURATION_SECONDS="${DURATION_SECONDS:-25200}"
if [[ "${NUGGET_TQQQ_REAL_AUTO_EARLY_CLOSE_DURATION:-1}" == "1" && "${NUGGET_US_MARKET_EARLY_CLOSE:-0}" == "1" ]]; then
  DURATION_SECONDS="${NUGGET_US_MARKET_RECOMMENDED_DURATION_SECONDS}"
fi
MAX_ORDERS="${MAX_ORDERS:-0}"
BROKER_POLL_SECONDS="${BROKER_POLL_SECONDS:-15}"
BROKER_ORDER_SESSION="${BROKER_ORDER_SESSION:-RTH}"
BROKER_MAX_SUBMIT_ORDERS="${BROKER_MAX_SUBMIT_ORDERS:-1}"
BROKER_ORDER_REMARK_PREFIX="${NUGGET_TQQQ_BROKER_REMARK_PREFIX:-nugget_tqqq_pct0088}"
MAX_BROKER_SYNC_FAILURES="${MAX_BROKER_SYNC_FAILURES:-3}"
RERUN_ALLOWED="${NUGGET_TQQQ_REAL_RERUN_ALLOWED:-0}"
PARTIAL_RERUN_ALLOWED="${NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED:-0}"
LIVE_PID=""

if ! [[ "$BROKER_MAX_SUBMIT_ORDERS" =~ ^[0-9]+$ ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: BROKER_MAX_SUBMIT_ORDERS must be a positive integer."
  refuse_launch "invalid_broker_max_submit_orders" "$REFUSAL_MESSAGE"
  exit 2
fi
if [[ "$BROKER_MAX_SUBMIT_ORDERS" -le 0 ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: BROKER_MAX_SUBMIT_ORDERS=0 would allow uncapped entry submits."
  refuse_launch "uncapped_broker_submit_orders" "$REFUSAL_MESSAGE"
  exit 2
fi

if ! [[ "$MAX_BROKER_SYNC_FAILURES" =~ ^[0-9]+$ ]]; then
  REFUSAL_MESSAGE="Refusing REAL daily run: MAX_BROKER_SYNC_FAILURES must be a non-negative integer."
  refuse_launch "invalid_max_broker_sync_failures" "$REFUSAL_MESSAGE"
  exit 2
fi

mkdir -p "$LOG_DIR" "$BROKER_OUT_DIR" "$PREFLIGHT_OUT_DIR" "$HEALTH_OUT_DIR" data/tmp

COMPLETED_GUARD_ARGS=(
  --session-date "$SESSION_DATE"
  --daily-out-dir "$OUT_DIR"
  --ops-audit-root "$OPS_AUDIT_ROOT"
  --evidence-root "$EVIDENCE_ROOT"
)
if [[ "$RERUN_ALLOWED" == "1" ]]; then
  COMPLETED_GUARD_ARGS+=(--allow-rerun)
fi
if ! COMPLETED_GUARD_JSON="$(.venv/bin/python scripts/check_tqqq_real_completed_run_guard.py "${COMPLETED_GUARD_ARGS[@]}")"; then
  echo "$COMPLETED_GUARD_JSON" >&2
  REFUSAL_MESSAGE="Refusing REAL daily run: completed REAL daily evidence already exists for ${SESSION_DATE}."
  refuse_launch "completed_run_exists" "$REFUSAL_MESSAGE"
  echo "Set NUGGET_TQQQ_REAL_RERUN_ALLOWED=1 only for an intentional supervised rerun." >&2
  exit 2
fi

PARTIAL_GUARD_ARGS=(
  --session-date "$SESSION_DATE"
  --daily-out-dir "$OUT_DIR"
  --launch-preview-root "$LAUNCH_PREVIEW_ROOT"
  --readiness-root "$READINESS_ROOT"
  --pretrade-root "$PRETRADE_ROOT"
  --launch-refusal-root "$LAUNCH_REFUSAL_ROOT"
  --preflight-root "$PREFLIGHT_OUT_ROOT"
  --health-root "$HEALTH_OUT_ROOT"
  --ops-audit-root "$OPS_AUDIT_ROOT"
  --production-root "$PRODUCTION_ROOT"
  --status-root "$STATUS_ROOT"
  --evidence-root "$EVIDENCE_ROOT"
)
if [[ "$PARTIAL_RERUN_ALLOWED" == "1" || "$RERUN_ALLOWED" == "1" ]]; then
  PARTIAL_GUARD_ARGS+=(--allow-partial-rerun)
fi
if ! PARTIAL_GUARD_JSON="$(.venv/bin/python scripts/check_tqqq_real_partial_outputs_guard.py "${PARTIAL_GUARD_ARGS[@]}")"; then
  echo "$PARTIAL_GUARD_JSON" >&2
  REFUSAL_MESSAGE="Refusing REAL daily run: partial REAL daily outputs already exist for ${SESSION_DATE}."
  refuse_launch "partial_outputs_exist" "$REFUSAL_MESSAGE"
  echo "Archive/inspect them first, or set NUGGET_TQQQ_REAL_PARTIAL_RERUN_ALLOWED=1 only for a supervised retry." >&2
  exit 2
fi

if [[ "$RERUN_ALLOWED" == "1" || "$PARTIAL_RERUN_ALLOWED" == "1" ]]; then
  echo "archiving existing REAL daily outputs before supervised rerun..."
  .venv/bin/python scripts/archive_tqqq_real_rerun_outputs.py \
    --session-date "$SESSION_DATE" \
    --daily-out-dir "$OUT_DIR" \
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
    --readiness-root "$READINESS_ROOT" \
    --pretrade-root "$PRETRADE_ROOT" \
    --launch-refusal-root "$LAUNCH_REFUSAL_ROOT" \
    --preflight-root "$PREFLIGHT_OUT_ROOT" \
    --health-root "$HEALTH_OUT_ROOT" \
    --ops-audit-root "$OPS_AUDIT_ROOT" \
    --production-root "$PRODUCTION_ROOT" \
    --status-root "$STATUS_ROOT" \
    --evidence-root "$EVIDENCE_ROOT" \
    --archive-root "$RERUN_ARCHIVE_ROOT" \
    --reason "launcher_supervised_rerun"
fi

if [[ ! -f "$EMPTY_CANDIDATES" ]]; then
  printf '%s\n' 'strategy_label,paper_policy,session_date,signal_time,signal_index,minute,side,paper_limit_price,entry_timeout_bars,estimated_intended_qty,wf_position_scale,ml_score,ml_fill_probability,wf_target_per_share,wf_stop_per_share,wf_max_hold_minutes' > "$EMPTY_CANDIDATES"
fi

RUN_LOG="${LOG_DIR}/real_runner_${SESSION_DATE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1

cleanup() {
  if [[ -n "${LIVE_PID:-}" ]] && kill -0 "$LIVE_PID" 2>/dev/null; then
    kill "$LIVE_PID" 2>/dev/null || true
  fi
  if [[ -d "${LOCK_DIR:-}" ]]; then
    rm -rf "$LOCK_DIR"
  fi
}

if mkdir "$LOCK_DIR" 2>/dev/null; then
  printf '{"pid":%s,"started_at_utc":"%s","session_date":"%s","futu_acc_id":"%s","run_log":"%s"}\n' \
    "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SESSION_DATE" "$FUTU_ACC_ID" "$RUN_LOG" > "$LOCK_DIR/metadata.json"
else
  REFUSAL_MESSAGE="Refusing REAL daily run: lock exists at ${LOCK_DIR}."
  echo "$REFUSAL_MESSAGE" >&2
  if [[ -f "$LOCK_DIR/metadata.json" ]]; then
    echo "Existing lock metadata:" >&2
    cat "$LOCK_DIR/metadata.json" >&2 || true
  fi
  write_launch_refusal "lock_exists" "$REFUSAL_MESSAGE"
  refresh_launch_refusal_evidence
  echo "If this is a stale lock after a crash, inspect the metadata and remove the lock directory manually." >&2
  exit 2
fi
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "mode=REAL daily trading"
echo "session_date=${SESSION_DATE}"
echo "out_dir=${OUT_DIR}"
echo "broker_out_dir=${BROKER_OUT_DIR}"
echo "preflight_out_dir=${PREFLIGHT_OUT_DIR}"
echo "health_out_dir=${HEALTH_OUT_DIR}"
echo "rerun_archive_root=${RERUN_ARCHIVE_ROOT}"
echo "lock_dir=${LOCK_DIR}"
echo "run_log=${RUN_LOG}"
echo "futu_acc_id=${FUTU_ACC_ID}"
echo "broker_poll_seconds=${BROKER_POLL_SECONDS}"
echo "broker_order_session=${BROKER_ORDER_SESSION}"
echo "broker_order_remark_prefix=${BROKER_ORDER_REMARK_PREFIX}"
echo "max_broker_sync_failures=${MAX_BROKER_SYNC_FAILURES}"
echo "us_market_session=${NUGGET_US_MARKET_SESSION_DATE:-}"
echo "us_market_early_close=${NUGGET_US_MARKET_EARLY_CLOSE:-0}"
echo "us_market_early_close_reason=${NUGGET_US_MARKET_EARLY_CLOSE_REASON:-}"
echo "rerun_allowed=${RERUN_ALLOWED}"
echo "partial_rerun_allowed=${PARTIAL_RERUN_ALLOWED}"
echo "live_feature_parity_report=${LIVE_FEATURE_PARITY_REPORT}"
: > "$BROKER_SYNC_EVENTS"

record_broker_sync_event() {
  local label="$1"
  local status="$2"
  local exit_status="$3"
  local detail="$4"
  printf '{"time_utc":"%s","session_date":"%s","label":"%s","status":"%s","exit_status":%s,"detail":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$SESSION_DATE" "$label" "$status" "$exit_status" "$detail" >> "$BROKER_SYNC_EVENTS"
}

run_production_readiness_audit() {
  .venv/bin/python scripts/audit_tqqq_real_production_readiness.py \
    --session-date "$SESSION_DATE" \
    --out-root "$PRODUCTION_ROOT" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --pretrade-checklist "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_${SESSION_DATE}.json" \
    --preflight-report "$PREFLIGHT_OUT_DIR/real_preflight_check_${SESSION_DATE}.json" \
    --health-report "$HEALTH_OUT_DIR/futu_real_broker_health_check_${SESSION_DATE}.json" \
    --pre-open-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json" \
    --post-run-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json" \
    --daily-index "$OUT_DIR/daily_run_index_${SESSION_DATE}.json" \
    --lock-dir "$LOCK_DIR" \
    --launchd-out-root "$LAUNCHD_OUT_ROOT" \
    --launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR" \
    --launchd-env-file "$LAUNCHD_ENV_FILE" \
    --allow-active-lock-pid "$$"
}

run_operator_status() {
  local status_args=(
    --session-date "$SESSION_DATE"
    --out-root "$STATUS_ROOT"
    --daily-out-dir "$OUT_DIR"
    --broker-dir "$BROKER_OUT_DIR"
    --readiness-root "$READINESS_ROOT"
    --pretrade-root "$PRETRADE_ROOT"
    --launch-refusal-root "$LAUNCH_REFUSAL_ROOT"
    --preflight-root "$PREFLIGHT_OUT_ROOT"
    --health-root "$HEALTH_OUT_ROOT"
    --ops-audit-root "$OPS_AUDIT_ROOT"
    --production-root "$PRODUCTION_ROOT"
    --status-root "$STATUS_ROOT"
    --evidence-root "$EVIDENCE_ROOT"
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT"
    --launchd-out-root "$LAUNCHD_OUT_ROOT"
    --launchd-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR"
    --installed-launchd-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR"
    --launchd-env-file "$LAUNCHD_ENV_FILE"
    --allow-active-lock-pid "$$"
  )
  if [[ -n "${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-}" ]]; then
    status_args+=(--kill-switch-path "$NUGGET_TQQQ_REAL_KILL_SWITCH_PATH")
  fi
  if [[ -n "${NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE:-}" ]]; then
    status_args+=(--market-calendar-override-file "$NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE")
  fi
  .venv/bin/python scripts/summarize_tqqq_real_daily_status.py "${status_args[@]}"
}

write_evidence_bundle() {
  .venv/bin/python scripts/archive_tqqq_real_daily_evidence_bundle.py \
    --session-date "$SESSION_DATE" \
    --out-root "$EVIDENCE_ROOT" \
    --daily-out-dir "$OUT_DIR" \
    --broker-dir "$BROKER_OUT_DIR" \
    --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
    --launch-preview "$LAUNCH_PREVIEW_ROOT/${SESSION_DATE}/real_launch_preview_${SESSION_DATE}.json" \
    --pretrade-checklist "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_${SESSION_DATE}.json" \
    --pretrade-checklist-bundle-link "$PRETRADE_ROOT/${SESSION_DATE}/real_pretrade_checklist_bundle_link_${SESSION_DATE}.json" \
    --launch-refusal "$LAUNCH_REFUSAL_ROOT/${SESSION_DATE}/real_daily_launch_refusal_${SESSION_DATE}.json" \
    --preflight-report "$PREFLIGHT_OUT_DIR/real_preflight_check_${SESSION_DATE}.json" \
    --health-dir "$HEALTH_OUT_DIR" \
    --pre-open-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json" \
    --post-run-audit "$OPS_AUDIT_ROOT/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json" \
    --daily-index "$OUT_DIR/daily_run_index_${SESSION_DATE}.json" \
    --production-readiness "$PRODUCTION_ROOT/${SESSION_DATE}/production_readiness_${SESSION_DATE}.json" \
    --operator-status "$STATUS_ROOT/${SESSION_DATE}/real_daily_status_${SESSION_DATE}.json" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" \
    --launchd-out-root "$LAUNCHD_OUT_ROOT" \
    "$@"
}

archive_preflight_outputs_if_present() {
  echo "archiving REAL read-only preflight outputs..."
  for preflight_file in \
    "futu_real_summary_${SESSION_DATE}.json" \
    "futu_real_report_${SESSION_DATE}.md" \
    "futu_real_plan_${SESSION_DATE}.csv" \
    "futu_real_broker_orders_${SESSION_DATE}.csv" \
    "futu_real_positions_${SESSION_DATE}.csv" \
    "futu_real_accinfo_${SESSION_DATE}.csv" \
    "futu_real_submit_results_${SESSION_DATE}.csv" \
    "futu_real_cancel_results_${SESSION_DATE}.csv" \
    "futu_real_exit_decisions_${SESSION_DATE}.csv" \
    "futu_real_exit_submit_results_${SESSION_DATE}.csv" \
    "futu_real_local_ledger.csv" \
    "real_preflight_check_${SESSION_DATE}.json" \
    "real_preflight_check_${SESSION_DATE}.md"; do
    if [[ -f "${BROKER_OUT_DIR}/${preflight_file}" ]]; then
      cp "${BROKER_OUT_DIR}/${preflight_file}" "${PREFLIGHT_OUT_DIR}/${preflight_file}"
    fi
  done
}

LAUNCH_PREVIEW_STATUS=0
READINESS_STATUS=0
PREFLIGHT_STATUS=0
PREFLIGHT_CHECK_STATUS=0
PRE_OPEN_OPS_AUDIT_STATUS=0
DEPLOYMENT_ARTIFACT_STATUS=0
MODEL_BUNDLE_STATUS=0
MANIFEST_STATUS=0

finalize_early_failure() {
  local stage="$1"
  local exit_status="$2"
  echo "early_failure_stage=${stage}"
  echo "early_failure_exit_status=${exit_status}"

  EARLY_INDEX_STATUS=0
  echo "writing early daily run index after ${stage} failure..."
  .venv/bin/python scripts/write_tqqq_daily_run_index.py \
    --mode real \
    --session-date "$SESSION_DATE" \
    --out-dir "$OUT_DIR" \
    --broker-dir "$BROKER_OUT_DIR" \
    --broker-prefix futu_real \
    --health-dir "$HEALTH_OUT_DIR" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" || EARLY_INDEX_STATUS=$?

  EARLY_PRODUCTION_STATUS=0
  echo "running early REAL production readiness audit after ${stage} failure..."
  run_production_readiness_audit || EARLY_PRODUCTION_STATUS=$?

  EARLY_OPERATOR_STATUS=0
  echo "running early REAL daily operator status after ${stage} failure..."
  run_operator_status || EARLY_OPERATOR_STATUS=$?

  EARLY_EVIDENCE_STATUS=0
  echo "writing early REAL daily evidence bundle after ${stage} failure..."
  write_evidence_bundle || EARLY_EVIDENCE_STATUS=$?

  EARLY_EXIT_SUMMARY_STATUS=0
  echo "writing early REAL daily exit summary after ${stage} failure..."
  .venv/bin/python scripts/write_tqqq_real_daily_exit_summary.py \
    --session-date "$SESSION_DATE" \
    --out-dir "$OUT_DIR" \
    --broker-dir "$BROKER_OUT_DIR" \
    --readiness-root "$READINESS_ROOT" \
    --health-out-dir "$HEALTH_OUT_DIR" \
    --preflight-out-dir "$PREFLIGHT_OUT_DIR" \
    --ops-audit-root "$OPS_AUDIT_ROOT" \
    --production-root "$PRODUCTION_ROOT" \
    --operator-status-root "$STATUS_ROOT" \
    --evidence-bundle-root "$EVIDENCE_ROOT" \
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
    --run-log "$RUN_LOG" \
    --launch-preview-status "$LAUNCH_PREVIEW_STATUS" \
    --readiness-status "$READINESS_STATUS" \
    --preflight-status "$PREFLIGHT_STATUS" \
    --preflight-check-status "$PREFLIGHT_CHECK_STATUS" \
    --pre-open-ops-audit-status "$PRE_OPEN_OPS_AUDIT_STATUS" \
    --deployment-artifact-status "$DEPLOYMENT_ARTIFACT_STATUS" \
    --model-bundle-status "$MODEL_BUNDLE_STATUS" \
    --manifest-status "$MANIFEST_STATUS" \
    --production-audit-status "$EARLY_PRODUCTION_STATUS" \
    --operator-status "$EARLY_OPERATOR_STATUS" \
    --evidence-bundle-status "$EARLY_EVIDENCE_STATUS" \
    --final-index-status "$EARLY_INDEX_STATUS" || EARLY_EXIT_SUMMARY_STATUS=$?

  EARLY_FINAL_INDEX_STATUS=0
  echo "refreshing early daily run index after exit summary..."
  .venv/bin/python scripts/write_tqqq_daily_run_index.py \
    --mode real \
    --session-date "$SESSION_DATE" \
    --out-dir "$OUT_DIR" \
    --broker-dir "$BROKER_OUT_DIR" \
    --broker-prefix futu_real \
    --health-dir "$HEALTH_OUT_DIR" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" || EARLY_FINAL_INDEX_STATUS=$?

  EARLY_FINAL_EVIDENCE_STATUS=0
  echo "refreshing early REAL daily evidence bundle after exit summary..."
  write_evidence_bundle \
    --exit-summary "$OUT_DIR/real_daily_exit_summary_${SESSION_DATE}.json" || EARLY_FINAL_EVIDENCE_STATUS=$?

  EARLY_FINAL_EXIT_SUMMARY_STATUS=0
  echo "refreshing early REAL daily exit summary after finalizers..."
  .venv/bin/python scripts/write_tqqq_real_daily_exit_summary.py \
    --session-date "$SESSION_DATE" \
    --out-dir "$OUT_DIR" \
    --broker-dir "$BROKER_OUT_DIR" \
    --readiness-root "$READINESS_ROOT" \
    --health-out-dir "$HEALTH_OUT_DIR" \
    --preflight-out-dir "$PREFLIGHT_OUT_DIR" \
    --ops-audit-root "$OPS_AUDIT_ROOT" \
    --production-root "$PRODUCTION_ROOT" \
    --operator-status-root "$STATUS_ROOT" \
    --evidence-bundle-root "$EVIDENCE_ROOT" \
    --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
    --run-log "$RUN_LOG" \
    --launch-preview-status "$LAUNCH_PREVIEW_STATUS" \
    --readiness-status "$READINESS_STATUS" \
    --preflight-status "$PREFLIGHT_STATUS" \
    --preflight-check-status "$PREFLIGHT_CHECK_STATUS" \
    --pre-open-ops-audit-status "$PRE_OPEN_OPS_AUDIT_STATUS" \
    --deployment-artifact-status "$DEPLOYMENT_ARTIFACT_STATUS" \
    --model-bundle-status "$MODEL_BUNDLE_STATUS" \
    --manifest-status "$MANIFEST_STATUS" \
    --production-audit-status "$EARLY_PRODUCTION_STATUS" \
    --operator-status "$EARLY_OPERATOR_STATUS" \
    --evidence-bundle-status "$EARLY_EVIDENCE_STATUS" \
    --final-index-status "$EARLY_FINAL_INDEX_STATUS" \
    --final-evidence-bundle-status "$EARLY_FINAL_EVIDENCE_STATUS" || EARLY_FINAL_EXIT_SUMMARY_STATUS=$?

  EARLY_TERMINAL_INDEX_STATUS=0
  echo "refreshing early daily run index after final exit summary..."
  .venv/bin/python scripts/write_tqqq_daily_run_index.py \
    --mode real \
    --session-date "$SESSION_DATE" \
    --out-dir "$OUT_DIR" \
    --broker-dir "$BROKER_OUT_DIR" \
    --broker-prefix futu_real \
    --health-dir "$HEALTH_OUT_DIR" \
    --rerun-archive-root "$RERUN_ARCHIVE_ROOT" || EARLY_TERMINAL_INDEX_STATUS=$?

  EARLY_TERMINAL_EVIDENCE_STATUS=0
  echo "refreshing early REAL daily evidence bundle after final exit summary..."
  write_evidence_bundle \
    --exit-summary "$OUT_DIR/real_daily_exit_summary_${SESSION_DATE}.json" || EARLY_TERMINAL_EVIDENCE_STATUS=$?

  echo "early_exit_summary_exit_status=${EARLY_EXIT_SUMMARY_STATUS}"
  echo "early_final_index_exit_status=${EARLY_FINAL_INDEX_STATUS}"
  echo "early_final_evidence_bundle_exit_status=${EARLY_FINAL_EVIDENCE_STATUS}"
  echo "early_final_exit_summary_exit_status=${EARLY_FINAL_EXIT_SUMMARY_STATUS}"
  echo "early_terminal_index_exit_status=${EARLY_TERMINAL_INDEX_STATUS}"
  echo "early_terminal_evidence_bundle_exit_status=${EARLY_TERMINAL_EVIDENCE_STATUS}"
}

echo "writing REAL launch preview..."
.venv/bin/python scripts/preview_tqqq_real_daily_launch.py \
  --session-date "$SESSION_DATE" \
  --daily-out-dir "$OUT_DIR" \
  --lock-dir "$LOCK_DIR" \
  --current-run-log "$RUN_LOG" \
  --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
  --readiness-root "$READINESS_ROOT" \
  --preflight-root "$PREFLIGHT_OUT_ROOT" \
  --health-root "$HEALTH_OUT_ROOT" \
  --ops-audit-root "$OPS_AUDIT_ROOT" \
  --production-root "$PRODUCTION_ROOT" \
  --status-root "$STATUS_ROOT" \
  --evidence-root "$EVIDENCE_ROOT" \
  --env-file "$LAUNCHD_ENV_FILE" \
  --allow-active-lock-pid "$$" || LAUNCH_PREVIEW_STATUS=$?
if [[ "$LAUNCH_PREVIEW_STATUS" -ne 0 ]]; then
  finalize_early_failure "launch_preview" "$LAUNCH_PREVIEW_STATUS"
  exit "$LAUNCH_PREVIEW_STATUS"
fi

echo "running REAL readiness checker..."
.venv/bin/python scripts/check_tqqq_live_readiness.py \
  --session-date "$SESSION_DATE" \
  --mode real \
  --env-file "$LAUNCHD_ENV_FILE" || READINESS_STATUS=$?
if [[ "$READINESS_STATUS" -ne 0 ]]; then
  finalize_early_failure "readiness" "$READINESS_STATUS"
  exit "$READINESS_STATUS"
fi

echo "running REAL read-only preflight..."
.venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
  --probe "$EMPTY_CANDIDATES" \
  --out-dir "$BROKER_OUT_DIR" \
  --session-date "$SESSION_DATE" \
  --trd-env REAL \
  --acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --real-preflight || PREFLIGHT_STATUS=$?
if [[ "$PREFLIGHT_STATUS" -ne 0 ]]; then
  archive_preflight_outputs_if_present
  finalize_early_failure "preflight" "$PREFLIGHT_STATUS"
  exit "$PREFLIGHT_STATUS"
fi

echo "checking REAL read-only preflight outputs..."
.venv/bin/python scripts/check_tqqq_futu_real_preflight_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$BROKER_OUT_DIR" \
  --expected-acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" || PREFLIGHT_CHECK_STATUS=$?

archive_preflight_outputs_if_present
if [[ "$PREFLIGHT_CHECK_STATUS" -ne 0 ]]; then
  finalize_early_failure "preflight_checker" "$PREFLIGHT_CHECK_STATUS"
  exit "$PREFLIGHT_CHECK_STATUS"
fi

echo "running pre-open REAL ops audit..."
.venv/bin/python scripts/audit_tqqq_real_daily_ops.py \
  --session-date "$SESSION_DATE" \
  --phase pre_open \
  --daily-out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
  --audit-out-dir "$OPS_AUDIT_ROOT/${SESSION_DATE}" \
  --preflight-report "$PREFLIGHT_OUT_DIR/real_preflight_check_${SESSION_DATE}.json" || PRE_OPEN_OPS_AUDIT_STATUS=$?
if [[ "$PRE_OPEN_OPS_AUDIT_STATUS" -ne 0 ]]; then
  finalize_early_failure "pre_open_ops_audit" "$PRE_OPEN_OPS_AUDIT_STATUS"
  exit "$PRE_OPEN_OPS_AUDIT_STATUS"
fi

echo "building deployment artifact..."
.venv/bin/python scripts/build_tqqq_futu_live_deployment_artifact.py --out "$ARTIFACT" || DEPLOYMENT_ARTIFACT_STATUS=$?
if [[ "$DEPLOYMENT_ARTIFACT_STATUS" -ne 0 ]]; then
  finalize_early_failure "deployment_artifact" "$DEPLOYMENT_ARTIFACT_STATUS"
  exit "$DEPLOYMENT_ARTIFACT_STATUS"
fi
if [[ "${REBUILD_LIVE_MODEL_BUNDLE:-0}" == "1" ]]; then
  echo "rebuilding live model bundle..."
  .venv/bin/python scripts/build_tqqq_futu_live_model_bundle.py \
    --session-date "$SESSION_DATE" \
    --out "$MODEL_BUNDLE" \
    --live-deployment-artifact "$ARTIFACT" || MODEL_BUNDLE_STATUS=$?
  if [[ "$MODEL_BUNDLE_STATUS" -ne 0 ]]; then
    finalize_early_failure "model_bundle" "$MODEL_BUNDLE_STATUS"
    exit "$MODEL_BUNDLE_STATUS"
  fi
fi
if [[ ! -f "$MODEL_BUNDLE" ]]; then
  MODEL_BUNDLE_STATUS=2
  echo "missing live model bundle: ${MODEL_BUNDLE}" >&2
  echo "run: .venv/bin/python scripts/build_tqqq_futu_live_model_bundle.py --session-date ${SESSION_DATE} --out ${MODEL_BUNDLE}" >&2
  finalize_early_failure "model_bundle" "$MODEL_BUNDLE_STATUS"
  exit "$MODEL_BUNDLE_STATUS"
fi

echo "writing daily run manifest..."
.venv/bin/python scripts/write_tqqq_daily_manifest.py \
  --mode real \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --run-log "$RUN_LOG" \
  --candidate-orders "$EMPTY_CANDIDATES" \
  --live-deployment-artifact "$ARTIFACT" \
  --live-model-bundle "$MODEL_BUNDLE" \
  --live-feature-parity-report "$LIVE_FEATURE_PARITY_REPORT" \
  --quote-session "$QUOTE_SESSION" \
  --bootstrap-bars "$BOOTSTRAP_BARS" \
  --duration-seconds "$DURATION_SECONDS" \
  --max-orders "$MAX_ORDERS" \
  --broker-poll-seconds "$BROKER_POLL_SECONDS" \
  --broker-order-session "$BROKER_ORDER_SESSION" \
  --broker-max-submit-orders "$BROKER_MAX_SUBMIT_ORDERS" \
  --broker-order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --broker-sync-events "$BROKER_SYNC_EVENTS" \
  --readiness-root "$READINESS_ROOT" \
  --pretrade-root "$PRETRADE_ROOT" \
  --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
  --launch-refusal-root "$LAUNCH_REFUSAL_ROOT" \
  --preflight-root "$PREFLIGHT_OUT_ROOT" \
  --health-root "$HEALTH_OUT_ROOT" \
  --ops-audit-root "$OPS_AUDIT_ROOT" \
  --production-root "$PRODUCTION_ROOT" \
  --status-root "$STATUS_ROOT" \
  --evidence-root "$EVIDENCE_ROOT" \
  --rerun-archive-root "$RERUN_ARCHIVE_ROOT" \
  --launchd-out-root "$LAUNCHD_OUT_ROOT" \
  --launchd-rendered-agent-dir "$LAUNCHD_RENDERED_AGENT_DIR" \
  --launchd-installed-agent-dir "$LAUNCHD_INSTALLED_AGENT_DIR" \
  --launchd-env-file "$LAUNCHD_ENV_FILE" \
  --kill-switch-path "$KILL_SWITCH_PATH" \
  --max-broker-sync-failures "$MAX_BROKER_SYNC_FAILURES" \
  --futu-acc-id-set || MANIFEST_STATUS=$?
if [[ "$MANIFEST_STATUS" -ne 0 ]]; then
  finalize_early_failure "manifest" "$MANIFEST_STATUS"
  exit "$MANIFEST_STATUS"
fi

echo "starting Futu sub live-paper runner in background..."
LIVE_FEATURE_PARITY_ARGS=(
  --live-feature-parity-report "$LIVE_FEATURE_PARITY_REPORT"
  --require-live-feature-parity-pass
)
if [[ "${NUGGET_TQQQ_ALLOW_UNVALIDATED_LIVE_FEATURE_BUILDER:-0}" == "1" ]]; then
  LIVE_FEATURE_PARITY_ARGS+=(--allow-unvalidated-live-feature-builder)
fi
.venv/bin/python scripts/run_tqqq_futu_sub_paper_trade.py \
  --enable-live-signals \
  --candidate-orders "$EMPTY_CANDIDATES" \
  --out-dir "$OUT_DIR" \
  --session-date "$SESSION_DATE" \
  --quote-session "$QUOTE_SESSION" \
  --bootstrap-bars "$BOOTSTRAP_BARS" \
  --duration-seconds "$DURATION_SECONDS" \
  --live-deployment-artifact "$ARTIFACT" \
  --live-model-bundle "$MODEL_BUNDLE" \
  "${LIVE_FEATURE_PARITY_ARGS[@]}" \
  --require-live-model-bundle \
  --max-orders "$MAX_ORDERS" &
LIVE_PID=$!

run_broker_sync() {
  local label="$1"
  local allow_empty="${2:-0}"
  local probe="$SIGNAL_CSV"
  if [[ ! -s "$SIGNAL_CSV" ]]; then
    if [[ "$allow_empty" != "1" ]]; then
      echo "real_broker_sync_${label}=skipped_no_signal_csv"
      record_broker_sync_event "$label" "skipped" 0 "no_signal_csv"
      return 0
    fi
    probe="$EMPTY_CANDIDATES"
    echo "real_broker_sync_${label}=using_empty_probe"
  fi
  echo "real_broker_sync_${label}_started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if ! .venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
    --probe "$probe" \
    --out-dir "$BROKER_OUT_DIR" \
    --session-date "$SESSION_DATE" \
    --trd-env REAL \
    --acc-id "$FUTU_ACC_ID" \
    --place-orders \
    --monitor-exits \
    --place-exit-orders \
    --cancel-stale-entries \
    --i-understand-real-money \
    --real-trading-confirmation "$CONFIRMATION_PHRASE" \
    --max-submit-orders "$BROKER_MAX_SUBMIT_ORDERS" \
    --order-session "$BROKER_ORDER_SESSION" \
    --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX"; then
    echo "real_broker_sync_${label}=failed_manual_attention_required"
    record_broker_sync_event "$label" "failed" 1 "executor_failed_manual_attention_required"
    return 1
  fi
  echo "real_broker_sync_${label}=ok"
  record_broker_sync_event "$label" "ok" 0 "executor_ok"
}

BROKER_ITERATION=0
BROKER_SYNC_FAILURES=0
BROKER_SYNC_STATUS=0
while kill -0 "$LIVE_PID" 2>/dev/null; do
  BROKER_ITERATION=$((BROKER_ITERATION + 1))
  if run_broker_sync "$BROKER_ITERATION"; then
    BROKER_SYNC_FAILURES=0
  else
    BROKER_SYNC_FAILURES=$((BROKER_SYNC_FAILURES + 1))
    if [[ "$MAX_BROKER_SYNC_FAILURES" -gt 0 && "$BROKER_SYNC_FAILURES" -ge "$MAX_BROKER_SYNC_FAILURES" ]]; then
      BROKER_SYNC_STATUS=97
      echo "broker_sync_abort=max_consecutive_failures failures=${BROKER_SYNC_FAILURES}"
      record_broker_sync_event "abort" "failed" "$BROKER_SYNC_STATUS" "max_consecutive_broker_sync_failures"
      if kill -0 "$LIVE_PID" 2>/dev/null; then
        kill "$LIVE_PID" 2>/dev/null || true
      fi
      break
    fi
  fi
  sleep "$BROKER_POLL_SECONDS"
done

LIVE_STATUS=0
wait "$LIVE_PID" || LIVE_STATUS=$?
LIVE_PID=""
trap - INT TERM

echo "live_runner_exit_status=${LIVE_STATUS}"
FINAL_BROKER_SYNC_STATUS=0
run_broker_sync "final" "1" || FINAL_BROKER_SYNC_STATUS=$?
if [[ "$BROKER_SYNC_STATUS" -eq 0 && "$FINAL_BROKER_SYNC_STATUS" -ne 0 ]]; then
  BROKER_SYNC_STATUS="$FINAL_BROKER_SYNC_STATUS"
fi

echo "running broker/local reconciliation..."
RECON_STATUS=0
.venv/bin/python scripts/reconcile_tqqq_broker_vs_local_paper.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --broker-prefix futu_real \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" || RECON_STATUS=$?

echo "building REAL order blotter..."
BLOTTER_STATUS=0
.venv/bin/python scripts/build_tqqq_real_order_blotter.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" || BLOTTER_STATUS=$?

echo "running daily REAL output checker..."
CHECK_STATUS=0
.venv/bin/python scripts/check_tqqq_daily_futu_sim_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --broker-prefix futu_real \
  --strategy-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" || CHECK_STATUS=$?

echo "writing daily run index..."
.venv/bin/python scripts/write_tqqq_daily_run_index.py \
  --mode real \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --broker-prefix futu_real \
  --rerun-archive-root "$RERUN_ARCHIVE_ROOT"

echo "running post-run REAL broker health snapshot..."
HEALTH_STATUS=0
.venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
  --probe "$EMPTY_CANDIDATES" \
  --out-dir "$HEALTH_OUT_DIR" \
  --session-date "$SESSION_DATE" \
  --trd-env REAL \
  --acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --real-preflight || HEALTH_STATUS=$?

echo "running post-run REAL broker health checker..."
HEALTH_CHECK_STATUS=0
.venv/bin/python scripts/check_tqqq_futu_broker_health_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$HEALTH_OUT_DIR" \
  --broker-prefix futu_real \
  --expected-acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --require-flat || HEALTH_CHECK_STATUS=$?

echo "running post-run REAL ops audit..."
OPS_AUDIT_STATUS=0
.venv/bin/python scripts/audit_tqqq_real_daily_ops.py \
  --session-date "$SESSION_DATE" \
  --phase post_run \
  --daily-out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --readiness-report "$READINESS_ROOT/${SESSION_DATE}/readiness_real_${SESSION_DATE}.json" \
  --preflight-report "$PREFLIGHT_OUT_DIR/real_preflight_check_${SESSION_DATE}.json" \
  --daily-index "$OUT_DIR/daily_run_index_${SESSION_DATE}.json" \
  --audit-out-dir "$OPS_AUDIT_ROOT/${SESSION_DATE}" \
  --health-report "$HEALTH_OUT_DIR/futu_real_broker_health_check_${SESSION_DATE}.json" || OPS_AUDIT_STATUS=$?

echo "running REAL production readiness audit..."
PRODUCTION_AUDIT_STATUS=0
run_production_readiness_audit || PRODUCTION_AUDIT_STATUS=$?

echo "running REAL daily operator status..."
OPERATOR_STATUS=0
run_operator_status || OPERATOR_STATUS=$?

echo "writing REAL daily evidence bundle..."
EVIDENCE_BUNDLE_STATUS=0
write_evidence_bundle || EVIDENCE_BUNDLE_STATUS=$?

echo "writing REAL daily exit summary..."
EXIT_SUMMARY_STATUS=0
.venv/bin/python scripts/write_tqqq_real_daily_exit_summary.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --readiness-root "$READINESS_ROOT" \
  --health-out-dir "$HEALTH_OUT_DIR" \
  --preflight-out-dir "$PREFLIGHT_OUT_DIR" \
  --ops-audit-root "$OPS_AUDIT_ROOT" \
  --production-root "$PRODUCTION_ROOT" \
  --operator-status-root "$STATUS_ROOT" \
  --evidence-bundle-root "$EVIDENCE_ROOT" \
  --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
  --run-log "$RUN_LOG" \
  --launch-preview-status "$LAUNCH_PREVIEW_STATUS" \
  --readiness-status "$READINESS_STATUS" \
  --preflight-status "$PREFLIGHT_STATUS" \
  --preflight-check-status "$PREFLIGHT_CHECK_STATUS" \
  --pre-open-ops-audit-status "$PRE_OPEN_OPS_AUDIT_STATUS" \
  --deployment-artifact-status "$DEPLOYMENT_ARTIFACT_STATUS" \
  --model-bundle-status "$MODEL_BUNDLE_STATUS" \
  --manifest-status "$MANIFEST_STATUS" \
  --broker-sync-status "$BROKER_SYNC_STATUS" \
  --live-status "$LIVE_STATUS" \
  --reconciliation-status "$RECON_STATUS" \
  --order-blotter-status "$BLOTTER_STATUS" \
  --daily-check-status "$CHECK_STATUS" \
  --health-status "$HEALTH_STATUS" \
  --health-check-status "$HEALTH_CHECK_STATUS" \
  --ops-audit-status "$OPS_AUDIT_STATUS" \
  --production-audit-status "$PRODUCTION_AUDIT_STATUS" \
  --operator-status "$OPERATOR_STATUS" \
  --evidence-bundle-status "$EVIDENCE_BUNDLE_STATUS" || EXIT_SUMMARY_STATUS=$?

echo "refreshing daily run index after exit summary..."
FINAL_INDEX_STATUS=0
.venv/bin/python scripts/write_tqqq_daily_run_index.py \
  --mode real \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --broker-prefix futu_real \
  --health-dir "$HEALTH_OUT_DIR" \
  --rerun-archive-root "$RERUN_ARCHIVE_ROOT" || FINAL_INDEX_STATUS=$?

echo "refreshing REAL daily evidence bundle after exit summary..."
FINAL_EVIDENCE_BUNDLE_STATUS=0
write_evidence_bundle \
  --exit-summary "$OUT_DIR/real_daily_exit_summary_${SESSION_DATE}.json" || FINAL_EVIDENCE_BUNDLE_STATUS=$?

echo "refreshing REAL daily exit summary after finalizers..."
FINAL_EXIT_SUMMARY_STATUS=0
.venv/bin/python scripts/write_tqqq_real_daily_exit_summary.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --readiness-root "$READINESS_ROOT" \
  --health-out-dir "$HEALTH_OUT_DIR" \
  --preflight-out-dir "$PREFLIGHT_OUT_DIR" \
  --ops-audit-root "$OPS_AUDIT_ROOT" \
  --production-root "$PRODUCTION_ROOT" \
  --operator-status-root "$STATUS_ROOT" \
  --evidence-bundle-root "$EVIDENCE_ROOT" \
  --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
  --run-log "$RUN_LOG" \
  --launch-preview-status "$LAUNCH_PREVIEW_STATUS" \
  --readiness-status "$READINESS_STATUS" \
  --preflight-status "$PREFLIGHT_STATUS" \
  --preflight-check-status "$PREFLIGHT_CHECK_STATUS" \
  --pre-open-ops-audit-status "$PRE_OPEN_OPS_AUDIT_STATUS" \
  --deployment-artifact-status "$DEPLOYMENT_ARTIFACT_STATUS" \
  --model-bundle-status "$MODEL_BUNDLE_STATUS" \
  --manifest-status "$MANIFEST_STATUS" \
  --broker-sync-status "$BROKER_SYNC_STATUS" \
  --live-status "$LIVE_STATUS" \
  --reconciliation-status "$RECON_STATUS" \
  --order-blotter-status "$BLOTTER_STATUS" \
  --daily-check-status "$CHECK_STATUS" \
  --health-status "$HEALTH_STATUS" \
  --health-check-status "$HEALTH_CHECK_STATUS" \
  --ops-audit-status "$OPS_AUDIT_STATUS" \
  --production-audit-status "$PRODUCTION_AUDIT_STATUS" \
  --operator-status "$OPERATOR_STATUS" \
  --evidence-bundle-status "$EVIDENCE_BUNDLE_STATUS" \
  --final-index-status "$FINAL_INDEX_STATUS" \
  --final-evidence-bundle-status "$FINAL_EVIDENCE_BUNDLE_STATUS" || FINAL_EXIT_SUMMARY_STATUS=$?

echo "refreshing daily run index after final exit summary..."
TERMINAL_INDEX_STATUS=0
.venv/bin/python scripts/write_tqqq_daily_run_index.py \
  --mode real \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --broker-prefix futu_real \
  --health-dir "$HEALTH_OUT_DIR" \
  --rerun-archive-root "$RERUN_ARCHIVE_ROOT" || TERMINAL_INDEX_STATUS=$?

echo "refreshing REAL daily evidence bundle after final exit summary..."
TERMINAL_EVIDENCE_BUNDLE_STATUS=0
write_evidence_bundle \
  --exit-summary "$OUT_DIR/real_daily_exit_summary_${SESSION_DATE}.json" || TERMINAL_EVIDENCE_BUNDLE_STATUS=$?

echo "finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "deployment_artifact_exit_status=${DEPLOYMENT_ARTIFACT_STATUS}"
echo "model_bundle_exit_status=${MODEL_BUNDLE_STATUS}"
echo "manifest_exit_status=${MANIFEST_STATUS}"
echo "reconciliation_exit_status=${RECON_STATUS}"
echo "order_blotter_exit_status=${BLOTTER_STATUS}"
echo "broker_sync_exit_status=${BROKER_SYNC_STATUS}"
echo "health_snapshot_exit_status=${HEALTH_STATUS}"
echo "health_check_exit_status=${HEALTH_CHECK_STATUS}"
echo "ops_audit_exit_status=${OPS_AUDIT_STATUS}"
echo "production_audit_exit_status=${PRODUCTION_AUDIT_STATUS}"
echo "operator_status_exit_status=${OPERATOR_STATUS}"
echo "evidence_bundle_exit_status=${EVIDENCE_BUNDLE_STATUS}"
echo "exit_summary_exit_status=${EXIT_SUMMARY_STATUS}"
echo "final_index_exit_status=${FINAL_INDEX_STATUS}"
echo "final_evidence_bundle_exit_status=${FINAL_EVIDENCE_BUNDLE_STATUS}"
echo "final_exit_summary_exit_status=${FINAL_EXIT_SUMMARY_STATUS}"
echo "terminal_index_exit_status=${TERMINAL_INDEX_STATUS}"
echo "terminal_evidence_bundle_exit_status=${TERMINAL_EVIDENCE_BUNDLE_STATUS}"
echo "summary=${OUT_DIR}/paper_summary_${SESSION_DATE}.json"
echo "report=${OUT_DIR}/paper_report_${SESSION_DATE}.md"
echo "calc_logs=${OUT_DIR}/calc_logs_${SESSION_DATE}.jsonl"
echo "local_orders=${OUT_DIR}/paper_orders_${SESSION_DATE}.csv"
echo "local_trades=${OUT_DIR}/paper_trades_${SESSION_DATE}.csv"
echo "broker_summary=${BROKER_OUT_DIR}/futu_real_summary_${SESSION_DATE}.json"
echo "broker_orders=${BROKER_OUT_DIR}/futu_real_broker_orders_${SESSION_DATE}.csv"
echo "broker_submit_results=${BROKER_OUT_DIR}/futu_real_submit_results_${SESSION_DATE}.csv"
echo "broker_exit_decisions=${BROKER_OUT_DIR}/futu_real_exit_decisions_${SESSION_DATE}.csv"
echo "launch_preview=${LAUNCH_PREVIEW_ROOT}/${SESSION_DATE}/real_launch_preview_${SESSION_DATE}.json"
echo "preflight_check=${BROKER_OUT_DIR}/real_preflight_check_${SESSION_DATE}.json"
echo "preflight_archive_check=${PREFLIGHT_OUT_DIR}/real_preflight_check_${SESSION_DATE}.json"
echo "pre_open_ops_audit=${OPS_AUDIT_ROOT}/${SESSION_DATE}/real_ops_audit_pre_open_${SESSION_DATE}.json"
echo "broker_sync_events=${BROKER_SYNC_EVENTS}"
echo "manifest=${OUT_DIR}/daily_run_manifest_${SESSION_DATE}.json"
echo "reconciliation=${OUT_DIR}/broker_local_reconciliation_${SESSION_DATE}.csv"
echo "order_blotter=${OUT_DIR}/real_order_blotter_${SESSION_DATE}.csv"
echo "daily_check=${OUT_DIR}/daily_futu_real_check_${SESSION_DATE}.json"
echo "daily_index=${OUT_DIR}/daily_run_index_${SESSION_DATE}.json"
echo "health_summary=${HEALTH_OUT_DIR}/futu_real_summary_${SESSION_DATE}.json"
echo "health_check=${HEALTH_OUT_DIR}/futu_real_broker_health_check_${SESSION_DATE}.json"
echo "ops_audit=${OPS_AUDIT_ROOT}/${SESSION_DATE}/real_ops_audit_post_run_${SESSION_DATE}.json"
echo "production_audit=${PRODUCTION_ROOT}/${SESSION_DATE}/production_readiness_${SESSION_DATE}.json"
echo "operator_status=${STATUS_ROOT}/${SESSION_DATE}/real_daily_status_${SESSION_DATE}.json"
echo "evidence_bundle=${EVIDENCE_ROOT}/${SESSION_DATE}/real_evidence_bundle_${SESSION_DATE}.json"
echo "exit_summary=${OUT_DIR}/real_daily_exit_summary_${SESSION_DATE}.json"
echo "lock_dir=${LOCK_DIR}"

if [[ "$BROKER_SYNC_STATUS" -ne 0 ]]; then
  exit "$BROKER_SYNC_STATUS"
fi
if [[ "$LIVE_STATUS" -ne 0 ]]; then
  exit "$LIVE_STATUS"
fi
if [[ "$RECON_STATUS" -ne 0 ]]; then
  exit "$RECON_STATUS"
fi
if [[ "$BLOTTER_STATUS" -ne 0 ]]; then
  exit "$BLOTTER_STATUS"
fi
if [[ "$CHECK_STATUS" -ne 0 ]]; then
  exit "$CHECK_STATUS"
fi
if [[ "$HEALTH_STATUS" -ne 0 ]]; then
  exit "$HEALTH_STATUS"
fi
if [[ "$HEALTH_CHECK_STATUS" -ne 0 ]]; then
  exit "$HEALTH_CHECK_STATUS"
fi
if [[ "$OPS_AUDIT_STATUS" -ne 0 ]]; then
  exit "$OPS_AUDIT_STATUS"
fi
if [[ "$PRODUCTION_AUDIT_STATUS" -ne 0 ]]; then
  exit "$PRODUCTION_AUDIT_STATUS"
fi
if [[ "$OPERATOR_STATUS" -ne 0 ]]; then
  exit "$OPERATOR_STATUS"
fi
if [[ "$EXIT_SUMMARY_STATUS" -ne 0 ]]; then
  exit "$EXIT_SUMMARY_STATUS"
fi
if [[ "$FINAL_INDEX_STATUS" -ne 0 ]]; then
  exit "$FINAL_INDEX_STATUS"
fi
if [[ "$FINAL_EVIDENCE_BUNDLE_STATUS" -ne 0 ]]; then
  exit "$FINAL_EVIDENCE_BUNDLE_STATUS"
fi
if [[ "$FINAL_EXIT_SUMMARY_STATUS" -ne 0 ]]; then
  exit "$FINAL_EXIT_SUMMARY_STATUS"
fi
if [[ "$TERMINAL_INDEX_STATUS" -ne 0 ]]; then
  exit "$TERMINAL_INDEX_STATUS"
fi
if [[ "$TERMINAL_EVIDENCE_BUNDLE_STATUS" -ne 0 ]]; then
  exit "$TERMINAL_EVIDENCE_BUNDLE_STATUS"
fi
exit 0
