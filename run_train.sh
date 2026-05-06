#!/usr/bin/env bash

set -euo pipefail

mkdir -p logs

VENV_DIR="${SCRATCH}/env/assets"
if [[ -x "${VENV_DIR}/bin/python" ]]; then
    "${VENV_DIR}/bin/python" scripts/build_forced_negative_affordance_data.py --batch-size 64
else
    python scripts/build_forced_negative_affordance_data.py --batch-size 64
fi

declare -A train_job_ids
for affordance in sit run grasp; do
    train_job_id="$(
        sbatch \
            --parsable \
            --job-name="qwen3vl-fn-train-${affordance}" \
            run_train_affordance.sh "${affordance}"
    )"
    train_job_ids["${affordance}"]="${train_job_id}"
    echo "submitted train ${affordance}: ${train_job_id}"
done

for affordance in sit run grasp; do
    test_job_id="$(
        sbatch \
            --parsable \
            --dependency="afterok:${train_job_ids[${affordance}]}" \
            --job-name="qwen3vl-fn-test-${affordance}" \
            run_test_affordance.sh "${affordance}"
    )"
    echo "submitted test ${affordance}: ${test_job_id} afterok:${train_job_ids[${affordance}]}"
done
