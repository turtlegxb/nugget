#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRMATION_PHRASE="I_ACCEPT_REAL_TQQQ_TRADING"

if [[ "${NUGGET_TQQQ_REAL_EMERGENCY_STOP:-}" != "1" ]]; then
  echo "Refusing REAL emergency stop: set NUGGET_TQQQ_REAL_EMERGENCY_STOP=1." >&2
  exit 2
fi
if [[ "${NUGGET_ALLOW_REAL_TRADING:-}" != "1" ]]; then
  echo "Refusing REAL emergency stop: set NUGGET_ALLOW_REAL_TRADING=1." >&2
  exit 2
fi
if [[ "${NUGGET_REAL_TRADING_CONFIRMATION:-}" != "$CONFIRMATION_PHRASE" ]]; then
  echo "Refusing REAL emergency stop: set NUGGET_REAL_TRADING_CONFIRMATION=${CONFIRMATION_PHRASE}." >&2
  exit 2
fi
if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then
  echo "Refusing REAL emergency stop: set FUTU_ACC_ID to the target non-MASTER REAL account id." >&2
  exit 2
fi

SESSION_DATE="${1:-$(TZ=America/New_York date +%F)}"
TODAY_ET="$(TZ=America/New_York date +%F)"
if [[ "$SESSION_DATE" != "$TODAY_ET" && "${NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION:-0}" != "1" ]]; then
  echo "Refusing REAL emergency stop: session date ${SESSION_DATE} is not America/New_York today ${TODAY_ET}." >&2
  echo "Set NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION=1 only for intentional historical troubleshooting." >&2
  exit 2
fi
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_ROOT="${NUGGET_TQQQ_REAL_EMERGENCY_OUT_ROOT:-data/live/tqqq_real_emergency_stop}"
OUT_DIR="${OUT_ROOT}/${SESSION_DATE}/${RUN_ID}"
LOG_DIR="${OUT_DIR}/logs"
STATUS_ROOT="${NUGGET_TQQQ_REAL_STATUS_ROOT:-data/live/tqqq_real_daily_status}"
EVIDENCE_ROOT="${NUGGET_TQQQ_REAL_EVIDENCE_ROOT:-data/live/tqqq_real_evidence_bundle}"
EMPTY_CANDIDATES="data/tmp/empty_tqqq_candidate_orders.csv"
BROKER_ORDER_REMARK_PREFIX="${NUGGET_TQQQ_BROKER_REMARK_PREFIX:-nugget_tqqq_pct0088}"

mkdir -p "$LOG_DIR" data/tmp

if [[ ! -f "$EMPTY_CANDIDATES" ]]; then
  printf '%s\n' 'strategy_label,paper_policy,session_date,signal_time,signal_index,minute,side,paper_limit_price,entry_timeout_bars,estimated_intended_qty,wf_position_scale,ml_score,ml_fill_probability,wf_target_per_share,wf_stop_per_share,wf_max_hold_minutes' > "$EMPTY_CANDIDATES"
fi

RUN_LOG="${LOG_DIR}/real_emergency_stop_${SESSION_DATE}_${RUN_ID}.log"
exec > >(tee -a "$RUN_LOG") 2>&1

refresh_emergency_operator_evidence() {
  local status_exit_status=0
  local evidence_exit_status=0
  local status_args=(--session-date "$SESSION_DATE" --out-root "$STATUS_ROOT")

  if [[ "${NUGGET_TQQQ_REAL_ALLOW_NON_TODAY_SESSION:-0}" == "1" ]]; then
    status_args+=(--allow-non-today-status)
  fi

  echo "refreshing REAL operator status/evidence after emergency stop..."
  set +e
  .venv/bin/python scripts/summarize_tqqq_real_daily_status.py "${status_args[@]}"
  status_exit_status=$?
  .venv/bin/python scripts/archive_tqqq_real_daily_evidence_bundle.py \
    --session-date "$SESSION_DATE" \
    --out-root "$EVIDENCE_ROOT" \
    --emergency-root "$OUT_ROOT" \
    --emergency-out-dir "$OUT_DIR" \
    --emergency-check "$OUT_DIR/real_emergency_stop_check_${SESSION_DATE}.json"
  evidence_exit_status=$?
  set -e
  echo "operator_status_exit_status=${status_exit_status}"
  echo "evidence_bundle_exit_status=${evidence_exit_status}"
}

echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "mode=REAL emergency stop"
echo "session_date=${SESSION_DATE}"
echo "run_id=${RUN_ID}"
echo "out_dir=${OUT_DIR}"
echo "run_log=${RUN_LOG}"
echo "futu_acc_id=${FUTU_ACC_ID}"
echo "broker_order_remark_prefix=${BROKER_ORDER_REMARK_PREFIX}"

.venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
  --probe "$EMPTY_CANDIDATES" \
  --out-dir "$OUT_DIR" \
  --session-date "$SESSION_DATE" \
  --trd-env REAL \
  --acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" \
  --cancel-open \
  --i-understand-real-money \
  --real-trading-confirmation "$CONFIRMATION_PHRASE"

echo "running REAL emergency stop output checker..."
.venv/bin/python scripts/check_tqqq_futu_real_emergency_stop_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --expected-acc-id "$FUTU_ACC_ID" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX"

refresh_emergency_operator_evidence

echo "finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "summary=${OUT_DIR}/futu_real_summary_${SESSION_DATE}.json"
echo "report=${OUT_DIR}/futu_real_report_${SESSION_DATE}.md"
echo "orders=${OUT_DIR}/futu_real_broker_orders_${SESSION_DATE}.csv"
echo "positions=${OUT_DIR}/futu_real_positions_${SESSION_DATE}.csv"
echo "accinfo=${OUT_DIR}/futu_real_accinfo_${SESSION_DATE}.csv"
echo "cancel_results=${OUT_DIR}/futu_real_cancel_results_${SESSION_DATE}.csv"
echo "ledger=${OUT_DIR}/futu_real_local_ledger.csv"
echo "emergency_check=${OUT_DIR}/real_emergency_stop_check_${SESSION_DATE}.json"
