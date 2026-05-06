#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:4
#SBATCH --mem=128G
#SBATCH --cpus-per-task=8
#SBATCH --time=1:59:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.error
#SBATCH --account=aip-pal

set -euo pipefail

affordance="${1:?usage: sbatch run_train_affordance.sh <sit|run|grasp>}"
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

if [[ ! -f data/highlighted_images_v5_fixed_forced_negative/summary.json ]]; then
    echo "error: filtered forced-negative data is missing. Run: bash run_train.sh" >&2
    exit 1
fi

llamafactory-cli train "examples/train_lora/qwen3vl_lora_sft_${affordance}_forced_negative.yaml"
