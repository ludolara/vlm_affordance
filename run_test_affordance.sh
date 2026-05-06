#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:4
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.error
#SBATCH --account=aip-pal

set -euo pipefail

affordance="${1:?usage: sbatch run_test_affordance.sh <sit|run|grasp>}"
case "${affordance}" in
    sit|run|grasp) ;;
    *) echo "error: affordance must be sit, run, or grasp: ${affordance}" >&2; exit 2 ;;
esac

mkdir -p logs

module load gcc arrow/
module load cuda/12.6

VENV_DIR="$SCRATCH/env/assets"
source "$VENV_DIR/bin/activate"

export DISABLE_VERSION_CHECK=1
export HF_HOME="models"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "======== GPU REPORT ========"
    nvidia-smi
fi

python - <<'PY'
import torch

print(f"Using torch {torch.__version__} (CUDA {torch.version.cuda})")
print(f"torch.cuda.is_available() = {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA is not available in the selected virtualenv. "
        f"This env uses torch built for CUDA {torch.version.cuda}. "
        "If the Slurm node exposes an older NVIDIA driver/runtime, "
        "PyTorch will fail before the bf16 check. "
        "Rebuild or reinstall torch in this env with a CUDA version "
        "supported by the cluster driver."
    )
PY

resolve_adapter() {
    local adapter_dir="$1"
    if [[ -f "${adapter_dir}/adapter_model.safetensors" ]]; then
        printf "%s\n" "${adapter_dir}"
        return 0
    fi

    local checkpoint
    checkpoint="$(find "${adapter_dir}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
    if [[ -n "${checkpoint}" && -f "${checkpoint}/adapter_model.safetensors" ]]; then
        printf "%s\n" "${checkpoint}"
        return 0
    fi

    echo "error: no adapter_model.safetensors found under ${adapter_dir}" >&2
    return 1
}

eval_config="examples/eval/qwen3vl_lora_test_${affordance}_forced_negative.yaml"
adapter_dir="saves/qwen3-vl-32b-highlighted_images/forced-negative/${affordance}/lora/sft"
adapter_path="$(resolve_adapter "${adapter_dir}")"

llamafactory-cli train "${eval_config}" adapter_name_or_path="${adapter_path}"

all_predictions_ready() {
    for name in sit run grasp; do
        local path="saves/qwen3-vl-32b-highlighted_images/forced-negative/${name}/lora/test_predict/generated_predictions.jsonl"
        [[ -f "${path}" ]] || return 1
    done
}

if all_predictions_ready; then
    (
        flock -n 9 || exit 0
        bash run_metrics_v5.sh --forced-negative
    ) 9>logs/forced_negative_metrics.lock
else
    echo "Not all model prediction files exist yet; final forced-negative metrics will run from the last completed test job."
fi
