#!/usr/bin/env bash

set -euo pipefail

mkdir -p logs

for affordance in sit run grasp; do
    test_job_id="$(
        sbatch \
            --parsable \
            --job-name="qwen3vl-fn-test-${affordance}" \
            run_test_affordance.sh "${affordance}"
    )"
    echo "submitted test ${affordance}: ${test_job_id}"
done
