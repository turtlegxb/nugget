#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SESSION_DATE="${1:-$(TZ=America/New_York date +%F)}"
OUT_ROOT="${NUGGET_TQQQ_SIM_OUT_ROOT:-data/live/tqqq_futu_sim_paper}"
OUT_DIR="${OUT_ROOT}/${SESSION_DATE}"
BROKER_OUT_DIR="${OUT_DIR}/broker_sim"
LOG_DIR="${OUT_DIR}/logs"
EMPTY_CANDIDATES="data/tmp/empty_tqqq_candidate_orders.csv"
STRATEGY_DIR="data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
ARTIFACT="${STRATEGY_DIR}/futu_live_deployment_artifact.json"
MODEL_BUNDLE="${NUGGET_TQQQ_LIVE_MODEL_BUNDLE:-${STRATEGY_DIR}/futu_live_model_bundle.joblib}"
LIVE_FEATURE_PARITY_REPORT="${NUGGET_TQQQ_LIVE_FEATURE_PARITY_REPORT:-${STRATEGY_DIR}/live_feature_builder_parity_audit/live_feature_builder_parity_2026-06-05.json}"
SIGNAL_CSV="${OUT_DIR}/live_signal_candidates_${SESSION_DATE}.csv"
BARS_CSV="${OUT_DIR}/futu_sub_1m_bars_${SESSION_DATE}.csv"
CALC_LOGS="${OUT_DIR}/calc_logs_${SESSION_DATE}.jsonl"
LOCAL_ORDERS_CSV="${OUT_DIR}/paper_orders_${SESSION_DATE}.csv"
LOCAL_TRADES_CSV="${OUT_DIR}/paper_trades_${SESSION_DATE}.csv"
BROKER_SYNC_EVENTS="${OUT_DIR}/broker_sync_events_${SESSION_DATE}.jsonl"

QUOTE_SESSION="${QUOTE_SESSION:-ALL}"
BOOTSTRAP_BARS="${BOOTSTRAP_BARS:-240}"
DURATION_SECONDS="${DURATION_SECONDS:-25200}"
MAX_ORDERS="${MAX_ORDERS:-0}"
BROKER_POLL_SECONDS="${BROKER_POLL_SECONDS:-15}"
BROKER_ORDER_SESSION="${BROKER_ORDER_SESSION:-RTH}"
BROKER_MAX_SUBMIT_ORDERS="${BROKER_MAX_SUBMIT_ORDERS:-0}"
BROKER_ORDER_REMARK_PREFIX="${NUGGET_TQQQ_BROKER_REMARK_PREFIX:-nugget_tqqq_pct0088}"
REBUILD_LIVE_MODEL_BUNDLE="${REBUILD_LIVE_MODEL_BUNDLE:-1}"

mkdir -p "$LOG_DIR" "$BROKER_OUT_DIR" data/tmp

if [[ ! -f "$EMPTY_CANDIDATES" ]]; then
  printf '%s\n' 'strategy_label,paper_policy,session_date,signal_time,signal_index,minute,side,paper_limit_price,entry_timeout_bars,estimated_intended_qty,wf_position_scale,ml_score,ml_fill_probability,wf_target_per_share,wf_stop_per_share,wf_max_hold_minutes' > "$EMPTY_CANDIDATES"
fi

RUN_LOG="${LOG_DIR}/runner_${SESSION_DATE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1

echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "session_date=${SESSION_DATE}"
echo "out_dir=${OUT_DIR}"
echo "broker_out_dir=${BROKER_OUT_DIR}"
echo "run_log=${RUN_LOG}"
echo "broker_poll_seconds=${BROKER_POLL_SECONDS}"
echo "broker_order_session=${BROKER_ORDER_SESSION}"
echo "broker_order_remark_prefix=${BROKER_ORDER_REMARK_PREFIX}"
echo "rebuild_live_model_bundle=${REBUILD_LIVE_MODEL_BUNDLE}"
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

csv_data_rows() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo 0
    return 0
  fi
  local lines
  lines=$(wc -l < "$path" | tr -d ' ')
  if [[ "$lines" -le 1 ]]; then
    echo 0
  else
    echo $((lines - 1))
  fi
}

jsonl_rows() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo 0
    return 0
  fi
  wc -l < "$path" | tr -d ' '
}

latest_tqqq_bar_summary() {
  if [[ ! -f "$BARS_CSV" ]]; then
    echo "last_tqqq_bar_et=none last_tqqq_close=none"
    return 0
  fi
  local row
  row=$(awk -F, '$3=="US.TQQQ"{line=$0} END{print line}' "$BARS_CSV")
  if [[ -z "$row" ]]; then
    echo "last_tqqq_bar_et=none last_tqqq_close=none"
    return 0
  fi
  awk -F, '{printf "last_tqqq_bar_et=%s last_tqqq_close=%s", $5, $9}' <<< "$row"
}

live_runner_alive_flag() {
  if kill -0 "$LIVE_PID" 2>/dev/null; then
    echo 1
  else
    echo 0
  fi
}

print_live_heartbeat() {
  local label="$1"
  local bars_rows signal_rows order_rows trade_rows calc_rows ready_rows sync_rows
  bars_rows=$(csv_data_rows "$BARS_CSV")
  signal_rows=$(csv_data_rows "$SIGNAL_CSV")
  order_rows=$(csv_data_rows "$LOCAL_ORDERS_CSV")
  trade_rows=$(csv_data_rows "$LOCAL_TRADES_CSV")
  calc_rows=$(jsonl_rows "$CALC_LOGS")
  sync_rows=$(jsonl_rows "$BROKER_SYNC_EVENTS")
  if [[ -f "$CALC_LOGS" ]]; then
    ready_rows=$(grep -c '"type": "live_signal_engine_ready"' "$CALC_LOGS" || true)
  else
    ready_rows=0
  fi
  echo "live_heartbeat_${label}=time_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) live_pid_alive=$(live_runner_alive_flag) bars_rows=${bars_rows} $(latest_tqqq_bar_summary) signal_rows=${signal_rows} order_rows=${order_rows} trade_rows=${trade_rows} calc_rows=${calc_rows} ready_rows=${ready_rows} broker_sync_events=${sync_rows}"
}

echo "building deployment artifact..."
.venv/bin/python scripts/build_tqqq_futu_live_deployment_artifact.py --out "$ARTIFACT"
if [[ "$REBUILD_LIVE_MODEL_BUNDLE" == "1" ]]; then
  echo "rebuilding live model bundle..."
  .venv/bin/python scripts/build_tqqq_futu_live_model_bundle.py \
    --session-date "$SESSION_DATE" \
    --out "$MODEL_BUNDLE" \
    --live-deployment-artifact "$ARTIFACT"
fi
if [[ ! -f "$MODEL_BUNDLE" ]]; then
  echo "missing live model bundle: ${MODEL_BUNDLE}" >&2
  echo "run: .venv/bin/python scripts/build_tqqq_futu_live_model_bundle.py --session-date ${SESSION_DATE} --out ${MODEL_BUNDLE}" >&2
  exit 2
fi

echo "writing daily run manifest..."
.venv/bin/python scripts/write_tqqq_daily_manifest.py \
  --mode sim \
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
  --broker-sync-events "$BROKER_SYNC_EVENTS"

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

cleanup() {
  if kill -0 "$LIVE_PID" 2>/dev/null; then
    kill "$LIVE_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

run_broker_sync() {
  local label="$1"
  local allow_empty="${2:-0}"
  local probe="$SIGNAL_CSV"
  if [[ ! -s "$SIGNAL_CSV" ]]; then
    if [[ "$allow_empty" != "1" ]]; then
      echo "broker_sync_${label}=skipped_no_signal_csv"
      record_broker_sync_event "$label" "skipped" 0 "no_signal_csv"
      return 0
    fi
    probe="$EMPTY_CANDIDATES"
    echo "broker_sync_${label}=using_empty_probe"
  fi
  echo "broker_sync_${label}_started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if ! .venv/bin/python scripts/run_tqqq_futu_sim_executor.py \
    --probe "$probe" \
    --out-dir "$BROKER_OUT_DIR" \
    --session-date "$SESSION_DATE" \
    --place-orders \
    --monitor-exits \
    --place-exit-orders \
    --cancel-stale-entries \
    --max-submit-orders "$BROKER_MAX_SUBMIT_ORDERS" \
    --order-session "$BROKER_ORDER_SESSION" \
    --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX"; then
    echo "broker_sync_${label}=failed"
    record_broker_sync_event "$label" "failed" 1 "executor_failed"
    return 1
  fi
  echo "broker_sync_${label}=ok"
  record_broker_sync_event "$label" "ok" 0 "executor_ok"
}

BROKER_ITERATION=0
while kill -0 "$LIVE_PID" 2>/dev/null; do
  BROKER_ITERATION=$((BROKER_ITERATION + 1))
  print_live_heartbeat "$BROKER_ITERATION"
  run_broker_sync "$BROKER_ITERATION" || true
  sleep "$BROKER_POLL_SECONDS"
done

LIVE_STATUS=0
wait "$LIVE_PID" || LIVE_STATUS=$?
trap - INT TERM

print_live_heartbeat "final_pre_sync"
echo "live_runner_exit_status=${LIVE_STATUS}"
run_broker_sync "final" "1" || true

echo "running broker/local reconciliation..."
RECON_STATUS=0
.venv/bin/python scripts/reconcile_tqqq_broker_vs_local_paper.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --order-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" || RECON_STATUS=$?

echo "running daily SIM output checker..."
CHECK_STATUS=0
.venv/bin/python scripts/check_tqqq_daily_futu_sim_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --strategy-remark-prefix "$BROKER_ORDER_REMARK_PREFIX" || CHECK_STATUS=$?

echo "writing daily run index..."
.venv/bin/python scripts/write_tqqq_daily_run_index.py \
  --mode sim \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --broker-dir "$BROKER_OUT_DIR" \
  --broker-prefix futu_sim

echo "finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "reconciliation_exit_status=${RECON_STATUS}"
echo "summary=${OUT_DIR}/paper_summary_${SESSION_DATE}.json"
echo "report=${OUT_DIR}/paper_report_${SESSION_DATE}.md"
echo "calc_logs=${OUT_DIR}/calc_logs_${SESSION_DATE}.jsonl"
echo "local_orders=${OUT_DIR}/paper_orders_${SESSION_DATE}.csv"
echo "local_trades=${OUT_DIR}/paper_trades_${SESSION_DATE}.csv"
echo "broker_summary=${BROKER_OUT_DIR}/futu_sim_summary_${SESSION_DATE}.json"
echo "broker_orders=${BROKER_OUT_DIR}/futu_sim_broker_orders_${SESSION_DATE}.csv"
echo "broker_submit_results=${BROKER_OUT_DIR}/futu_sim_submit_results_${SESSION_DATE}.csv"
echo "broker_exit_decisions=${BROKER_OUT_DIR}/futu_sim_exit_decisions_${SESSION_DATE}.csv"
echo "broker_sync_events=${BROKER_SYNC_EVENTS}"
echo "manifest=${OUT_DIR}/daily_run_manifest_${SESSION_DATE}.json"
echo "reconciliation=${OUT_DIR}/broker_local_reconciliation_${SESSION_DATE}.csv"
echo "daily_check=${OUT_DIR}/daily_futu_sim_check_${SESSION_DATE}.json"
echo "daily_index=${OUT_DIR}/daily_run_index_${SESSION_DATE}.json"

if [[ "$LIVE_STATUS" -ne 0 ]]; then
  exit "$LIVE_STATUS"
fi
if [[ "$RECON_STATUS" -ne 0 ]]; then
  exit "$RECON_STATUS"
fi
exit "$CHECK_STATUS"
