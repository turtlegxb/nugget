#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SESSION_DATE="${1:-$(TZ=America/New_York date +%F)}"
OUT_ROOT="${NUGGET_TQQQ_LIVE_OUT_ROOT:-data/live/tqqq_paper}"
OUT_DIR="${OUT_ROOT}/${SESSION_DATE}"
LOG_DIR="${OUT_DIR}/logs"
EMPTY_CANDIDATES="data/tmp/empty_tqqq_candidate_orders.csv"
STRATEGY_DIR="data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
ARTIFACT="${STRATEGY_DIR}/futu_live_deployment_artifact.json"
MODEL_BUNDLE="${NUGGET_TQQQ_LIVE_MODEL_BUNDLE:-${STRATEGY_DIR}/futu_live_model_bundle.joblib}"
LIVE_FEATURE_PARITY_REPORT="${NUGGET_TQQQ_LIVE_FEATURE_PARITY_REPORT:-${STRATEGY_DIR}/live_feature_builder_parity_audit/live_feature_builder_parity_2026-06-05.json}"

QUOTE_SESSION="${QUOTE_SESSION:-ALL}"
BOOTSTRAP_BARS="${BOOTSTRAP_BARS:-240}"
DURATION_SECONDS="${DURATION_SECONDS:-25200}"
MAX_ORDERS="${MAX_ORDERS:-0}"

mkdir -p "$LOG_DIR" data/tmp

if [[ ! -f "$EMPTY_CANDIDATES" ]]; then
  printf '%s\n' 'strategy_label,paper_policy,session_date,signal_time,signal_index,minute,side,paper_limit_price,entry_timeout_bars,estimated_intended_qty,wf_position_scale,ml_score,ml_fill_probability,wf_target_per_share,wf_stop_per_share,wf_max_hold_minutes' > "$EMPTY_CANDIDATES"
fi

RUN_LOG="${LOG_DIR}/runner_${SESSION_DATE}_$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$RUN_LOG") 2>&1

echo "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "session_date=${SESSION_DATE}"
echo "out_dir=${OUT_DIR}"
echo "run_log=${RUN_LOG}"
echo "live_feature_parity_report=${LIVE_FEATURE_PARITY_REPORT}"

echo "building deployment artifact..."
.venv/bin/python scripts/build_tqqq_futu_live_deployment_artifact.py --out "$ARTIFACT"
if [[ "${REBUILD_LIVE_MODEL_BUNDLE:-0}" == "1" ]]; then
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
  --mode live \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" \
  --run-log "$RUN_LOG" \
  --candidate-orders "$EMPTY_CANDIDATES" \
  --live-deployment-artifact "$ARTIFACT" \
  --live-model-bundle "$MODEL_BUNDLE" \
  --live-feature-parity-report "$LIVE_FEATURE_PARITY_REPORT" \
  --quote-session "$QUOTE_SESSION" \
  --bootstrap-bars "$BOOTSTRAP_BARS" \
  --duration-seconds "$DURATION_SECONDS" \
  --max-orders "$MAX_ORDERS"

echo "starting Futu sub live-paper runner..."
RUNNER_STATUS=0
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
  --max-orders "$MAX_ORDERS" || RUNNER_STATUS=$?

echo "running daily live-paper output checker..."
CHECK_STATUS=0
.venv/bin/python scripts/check_tqqq_daily_live_outputs.py \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR" || CHECK_STATUS=$?

echo "writing daily run index..."
.venv/bin/python scripts/write_tqqq_daily_run_index.py \
  --mode live \
  --session-date "$SESSION_DATE" \
  --out-dir "$OUT_DIR"

echo "finished_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "live_runner_exit_status=${RUNNER_STATUS}"
echo "summary=${OUT_DIR}/paper_summary_${SESSION_DATE}.json"
echo "report=${OUT_DIR}/paper_report_${SESSION_DATE}.md"
echo "calc_logs=${OUT_DIR}/calc_logs_${SESSION_DATE}.jsonl"
echo "orders=${OUT_DIR}/paper_orders_${SESSION_DATE}.csv"
echo "trades=${OUT_DIR}/paper_trades_${SESSION_DATE}.csv"
echo "manifest=${OUT_DIR}/daily_run_manifest_${SESSION_DATE}.json"
echo "daily_check=${OUT_DIR}/daily_check_${SESSION_DATE}.json"
echo "daily_index=${OUT_DIR}/daily_run_index_${SESSION_DATE}.json"

if [[ "$RUNNER_STATUS" -ne 0 ]]; then
  exit "$RUNNER_STATUS"
fi
exit "$CHECK_STATUS"
