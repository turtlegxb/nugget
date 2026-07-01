#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NY_DATE="$(TZ=America/New_York date +%F)"
NY_HM="$(TZ=America/New_York date +%H%M)"
ENV_FILE="${NUGGET_TQQQ_REAL_ENV_FILE:-${ROOT_DIR}/config/tqqq_real_launchd.env}"
LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-${NUGGET_TQQQ_LAUNCHD_OUT_ROOT:-data/live/tqqq_launchd}}"

record_tick_event() {
  local event="$1"
  local decision="$2"
  local detail="$3"
  local exit_status="${4:-0}"
  local kill_switch_path="${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-}"
  local args=(
    --session-date "$NY_DATE"
    --out-root "$LAUNCHD_OUT_ROOT"
    --event "$event"
    --decision "$decision"
    --detail "$detail"
    --exit-status "$exit_status"
    --env-file "$ENV_FILE"
    --ny-time "$NY_HM"
    --launch-window "${START_HM:-}-${END_HM:-}"
  )
  if [[ -n "$kill_switch_path" ]]; then
    args+=(--kill-switch-path "$kill_switch_path")
  fi
  if ! .venv/bin/python scripts/record_tqqq_real_launchd_tick_event.py "${args[@]}"; then
    echo "warning: failed to record launchd tick event=${event}" >&2
  fi
}

record_tick_event_required() {
  local event="$1"
  local decision="$2"
  local detail="$3"
  local exit_status="${4:-0}"
  local kill_switch_path="${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-}"
  local args=(
    --session-date "$NY_DATE"
    --out-root "$LAUNCHD_OUT_ROOT"
    --event "$event"
    --decision "$decision"
    --detail "$detail"
    --exit-status "$exit_status"
    --env-file "$ENV_FILE"
    --ny-time "$NY_HM"
    --launch-window "${START_HM:-}-${END_HM:-}"
  )
  if [[ -n "$kill_switch_path" ]]; then
    args+=(--kill-switch-path "$kill_switch_path")
  fi
  .venv/bin/python scripts/record_tqqq_real_launchd_tick_event.py "${args[@]}"
}

if [[ ! -f "$ENV_FILE" ]]; then
  echo "skip: launchd env file missing: ${ENV_FILE}"
  record_tick_event "missing_env_file" "SKIP" "$ENV_FILE" 0
  exit 0
fi

ENV_PERM_STATUS=0
ENV_PERM_JSON="$(.venv/bin/python scripts/check_tqqq_real_env_file_permissions.py --env-file "$ENV_FILE")" || ENV_PERM_STATUS=$?
echo "$ENV_PERM_JSON"
if [[ "$ENV_PERM_STATUS" -ne 0 ]]; then
  record_tick_event "env_permission_failed" "REFUSE" "$ENV_FILE" "$ENV_PERM_STATUS"
  exit "$ENV_PERM_STATUS"
fi

set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a
LAUNCHD_OUT_ROOT="${NUGGET_TQQQ_REAL_LAUNCHD_OUT_ROOT:-${NUGGET_TQQQ_LAUNCHD_OUT_ROOT:-$LAUNCHD_OUT_ROOT}}"
LAUNCHD_AGENT_DIR="${NUGGET_TQQQ_REAL_LAUNCHD_AGENT_DIR:-${HOME}/Library/LaunchAgents}"
START_HM="${NUGGET_TQQQ_REAL_LAUNCH_NY_START_HM:-0920}"
END_HM="${NUGGET_TQQQ_REAL_LAUNCH_NY_END_HM:-0935}"
READINESS_ROOT="${NUGGET_TQQQ_READINESS_ROOT:-data/live/tqqq_readiness}"
PRETRADE_ROOT="${NUGGET_TQQQ_REAL_PRETRADE_ROOT:-data/live/tqqq_real_pretrade_checklist}"
LAUNCH_PREVIEW_ROOT="${NUGGET_TQQQ_REAL_LAUNCH_PREVIEW_ROOT:-data/live/tqqq_real_launch_preview}"
PRODUCTION_ROOT="${NUGGET_TQQQ_REAL_PRODUCTION_ROOT:-data/live/tqqq_real_production_readiness}"
STATUS_ROOT="${NUGGET_TQQQ_REAL_STATUS_ROOT:-data/live/tqqq_real_daily_status}"
EVIDENCE_ROOT="${NUGGET_TQQQ_REAL_EVIDENCE_ROOT:-data/live/tqqq_real_evidence_bundle}"

if [[ "${NUGGET_TQQQ_REAL_LAUNCHD_DISABLED:-1}" == "1" ]]; then
  echo "skip: NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1"
  record_tick_event "launchd_disabled" "SKIP" "NUGGET_TQQQ_REAL_LAUNCHD_DISABLED=1" 0
  exit 0
fi

FAILED_REAL_GATES=()
if [[ "${NUGGET_TQQQ_REAL_DAILY_ENABLED:-}" != "1" ]]; then
  FAILED_REAL_GATES+=("NUGGET_TQQQ_REAL_DAILY_ENABLED")
fi
if [[ "${NUGGET_ALLOW_REAL_TRADING:-}" != "1" ]]; then
  FAILED_REAL_GATES+=("NUGGET_ALLOW_REAL_TRADING")
fi
if [[ "${NUGGET_REAL_TRADING_CONFIRMATION:-}" != "I_ACCEPT_REAL_TQQQ_TRADING" ]]; then
  FAILED_REAL_GATES+=("NUGGET_REAL_TRADING_CONFIRMATION")
fi
if [[ -z "${FUTU_ACC_ID:-}" || "${FUTU_ACC_ID:-0}" == "0" ]]; then
  FAILED_REAL_GATES+=("FUTU_ACC_ID")
fi
if ! [[ "${BROKER_MAX_SUBMIT_ORDERS:-1}" =~ ^[0-9]+$ ]] || [[ "${BROKER_MAX_SUBMIT_ORDERS:-1}" -le 0 ]]; then
  FAILED_REAL_GATES+=("BROKER_MAX_SUBMIT_ORDERS")
fi
if [[ "${#FAILED_REAL_GATES[@]}" -gt 0 ]]; then
  FAILED_REAL_GATES_TEXT="$(IFS=,; echo "${FAILED_REAL_GATES[*]}")"
  echo "refuse: launchd REAL gates are not ready: ${FAILED_REAL_GATES_TEXT}" >&2
  record_tick_event "real_gate_failed" "REFUSE" "failed_gates=${FAILED_REAL_GATES_TEXT}" 2
  exit 2
fi

KILL_SWITCH_ARGS=(check)
if [[ -n "${NUGGET_TQQQ_REAL_KILL_SWITCH_PATH:-}" ]]; then
  KILL_SWITCH_ARGS+=(--kill-switch-path "$NUGGET_TQQQ_REAL_KILL_SWITCH_PATH")
fi
if ! KILL_SWITCH_JSON="$(.venv/bin/python scripts/check_tqqq_real_kill_switch.py "${KILL_SWITCH_ARGS[@]}")"; then
  echo "skip: global REAL kill switch is active"
  echo "$KILL_SWITCH_JSON"
  record_tick_event "kill_switch_active" "SKIP" "global REAL kill switch is active" 0
  exit 0
fi

NY_DOW="$(TZ=America/New_York date +%u)"

MARKET_SESSION_ARGS=(--session-date "$NY_DATE" --format env --fail-if-closed)
if [[ -n "${NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE:-}" ]]; then
  MARKET_SESSION_ARGS+=(--override-file "$NUGGET_TQQQ_US_MARKET_CALENDAR_OVERRIDE_FILE")
fi
MARKET_SESSION_STATUS=0
MARKET_SESSION_ENV="$(.venv/bin/python scripts/check_tqqq_us_market_session.py "${MARKET_SESSION_ARGS[@]}")" || MARKET_SESSION_STATUS=$?
if [[ "$MARKET_SESSION_STATUS" -ne 0 ]]; then
  if [[ "$MARKET_SESSION_STATUS" -eq 1 ]]; then
    echo "skip: US market closed for NY session ${NY_DATE}"
    echo "$MARKET_SESSION_ENV"
    record_tick_event "market_closed" "SKIP" "US market closed for NY session ${NY_DATE}" "$MARKET_SESSION_STATUS"
    exit 0
  fi
  echo "refuse: US market session checker failed for NY session ${NY_DATE}" >&2
  echo "$MARKET_SESSION_ENV" >&2
  record_tick_event "market_calendar_error" "REFUSE" "US market session checker failed for NY session ${NY_DATE}" "$MARKET_SESSION_STATUS"
  exit "$MARKET_SESSION_STATUS"
fi
eval "$MARKET_SESSION_ENV"

if [[ "${NUGGET_TQQQ_REAL_AUTO_EARLY_CLOSE_DURATION:-1}" == "1" && "${NUGGET_US_MARKET_EARLY_CLOSE:-0}" == "1" ]]; then
  export DURATION_SECONDS="${NUGGET_US_MARKET_RECOMMENDED_DURATION_SECONDS}"
  echo "early close detected: reason=${NUGGET_US_MARKET_EARLY_CLOSE_REASON} duration_seconds=${DURATION_SECONDS}"
  record_tick_event "early_close_detected" "INFO" "${NUGGET_US_MARKET_EARLY_CLOSE_REASON}" 0
fi

if ! [[ "$START_HM" =~ ^[0-2][0-9][0-5][0-9]$ && "$END_HM" =~ ^[0-2][0-9][0-5][0-9]$ ]]; then
  echo "refuse: launch window must use HHMM, got start=${START_HM} end=${END_HM}" >&2
  record_tick_event "invalid_launch_window" "REFUSE" "start=${START_HM} end=${END_HM}" 2
  exit 2
fi

hm_to_minutes() {
  local hm="$1"
  local hh="${hm:0:2}"
  local mm="${hm:2:2}"
  echo $((10#$hh * 60 + 10#$mm))
}

CURRENT_MINUTES="$(hm_to_minutes "$NY_HM")"
START_MINUTES="$(hm_to_minutes "$START_HM")"
END_MINUTES="$(hm_to_minutes "$END_HM")"

if [[ "$NY_DOW" -gt 5 ]]; then
  echo "skip: weekend in New York, date=${NY_DATE} dow=${NY_DOW}"
  record_tick_event "weekend" "SKIP" "date=${NY_DATE} dow=${NY_DOW}" 0
  exit 0
fi

if [[ "$CURRENT_MINUTES" -lt "$START_MINUTES" || "$CURRENT_MINUTES" -gt "$END_MINUTES" ]]; then
  echo "skip: outside New York launch window, date=${NY_DATE} time=${NY_HM} window=${START_HM}-${END_HM}"
  record_tick_event "outside_launch_window" "SKIP" "time=${NY_HM} window=${START_HM}-${END_HM}" 0
  exit 0
fi

echo "running TQQQ REAL read-only pretrade checklist for NY session ${NY_DATE}"
PRETRADE_STATUS=0
.venv/bin/python scripts/run_tqqq_real_pretrade_checklist.py \
  --session-date "$NY_DATE" \
  --out-root "$PRETRADE_ROOT" \
  --readiness-root "$READINESS_ROOT" \
  --launch-preview-root "$LAUNCH_PREVIEW_ROOT" \
  --production-root "$PRODUCTION_ROOT" \
  --status-root "$STATUS_ROOT" \
  --evidence-root "$EVIDENCE_ROOT" \
  --launchd-agent-dir "$LAUNCHD_AGENT_DIR" \
  --launchd-env-file "$ENV_FILE" || PRETRADE_STATUS=$?
if [[ "$PRETRADE_STATUS" -ne 0 ]]; then
  echo "refuse: REAL pretrade checklist did not pass for NY session ${NY_DATE}" >&2
  record_tick_event "pretrade_checklist_failed" "REFUSE" "session=${NY_DATE} exit_status=${PRETRADE_STATUS}" "$PRETRADE_STATUS"
  exit "$PRETRADE_STATUS"
fi
record_tick_event "pretrade_checklist_ready" "PASS" "session=${NY_DATE} exit_status=0" 0

echo "launching TQQQ REAL daily runner for NY session ${NY_DATE} at NY time ${NY_HM}"
record_tick_event_required "launching_real_daily" "LAUNCH" "session=${NY_DATE} time=${NY_HM}" 0
REAL_DAILY_STATUS=0
bash scripts/run_tqqq_daily_futu_real_trade.sh "$NY_DATE" || REAL_DAILY_STATUS=$?
if [[ "$REAL_DAILY_STATUS" -eq 0 ]]; then
  record_tick_event "real_daily_runner_finished" "COMPLETE" "session=${NY_DATE} exit_status=0" 0
else
  record_tick_event "real_daily_runner_finished" "EXIT_NONZERO" "session=${NY_DATE} exit_status=${REAL_DAILY_STATUS}" "$REAL_DAILY_STATUS"
fi
exit "$REAL_DAILY_STATUS"
