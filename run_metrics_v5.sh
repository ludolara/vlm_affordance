#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"
if [[ -n "${SCRATCH:-}" && -x "${SCRATCH}/env/assets/bin/python" ]]; then
  PYTHON_BIN="${SCRATCH}/env/assets/bin/python"
fi

METRICS_SCRIPT="scripts/eval_affordance_metrics_v5.py"
FORCED_NEGATIVE_SCRIPT="scripts/apply_forced_negative_predictions_v5.py"

if [[ "${1:-}" == "--forced-negative" ]]; then
  shift
  if [[ ! -f "${FORCED_NEGATIVE_SCRIPT}" ]]; then
    echo "error: could not find apply_forced_negative_predictions_v5.py" >&2
    exit 1
  fi

  "${PYTHON_BIN}" "${FORCED_NEGATIVE_SCRIPT}" --affordance all "$@"
  exit 0
fi

if [[ ! -f "${METRICS_SCRIPT}" ]]; then
  METRICS_SCRIPT="eval_affordance_metrics_v5.py"
fi

if [[ ! -f "${METRICS_SCRIPT}" ]]; then
  echo "error: could not find eval_affordance_metrics_v5.py" >&2
  exit 1
fi

"${PYTHON_BIN}" "${METRICS_SCRIPT}" "$@"
