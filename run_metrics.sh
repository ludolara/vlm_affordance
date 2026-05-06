#!/usr/bin/env bash

set -euo pipefail

METRICS_SCRIPT="scripts/eval_affordance_metrics.py"
if [[ ! -f "${METRICS_SCRIPT}" ]]; then
  METRICS_SCRIPT="eval_affordance_metrics.py"
fi

if [[ ! -f "${METRICS_SCRIPT}" ]]; then
  echo "error: could not find eval_affordance_metrics.py" >&2
  exit 1
fi

python "${METRICS_SCRIPT}" "$@"
