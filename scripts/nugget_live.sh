#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$COMMAND" in
  probe)
    python3 -m nugget.cli probe "$@"
    ;;
  scan|plan)
    python3 -m nugget.cli scan "$@"
    ;;
  fetch-training)
    python3 scripts/fetch_mnq_training_data.py "$@"
    ;;
  build-composite)
    python3 scripts/build_mnq_composite_training_data.py "$@"
    ;;
  fetch-polygon-gap)
    python3 scripts/fetch_polygon_mnq_gap.py "$@"
    ;;
  research)
    python3 scripts/research_mnq_strategies.py "$@"
    ;;
  help|-h|--help)
    cat <<'USAGE'
Nugget commands:
  scripts/nugget_live.sh probe [--refresh] [-- --history-provider schwab]
  scripts/nugget_live.sh scan  [--refresh]
  scripts/nugget_live.sh plan
  scripts/nugget_live.sh fetch-training [--days 730 --chunk-days 7]
  scripts/nugget_live.sh fetch-polygon-gap
  scripts/nugget_live.sh build-composite
  scripts/nugget_live.sh research

Config is read from environment, .env, then ~/.zshrc. Schwab env names match midas.
USAGE
    ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    exit 2
    ;;
esac
