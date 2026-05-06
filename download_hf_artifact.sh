#!/usr/bin/env bash

set -euo pipefail

DEFAULT_ARTIFACT="dataset:ludolara/highlighted_images_v5_fixed"

usage() {
  echo "Usage: $0 [artifact] [output_dir] [hf_download_args...]" >&2
  echo "Default artifact: ${DEFAULT_ARTIFACT}" >&2
  echo "Artifact formats:" >&2
  echo "  owner/repo                  # model repo (default hf behavior)" >&2
  echo "  model:owner/repo            # explicit model repo" >&2
  echo "  dataset:owner/repo          # explicit dataset repo" >&2
  echo "  space:owner/repo            # explicit Space repo" >&2
  echo "  models/owner/repo           # explicit model repo" >&2
  echo "  datasets/owner/repo         # explicit dataset repo" >&2
  echo "  spaces/owner/repo           # explicit Space repo" >&2
  echo "Examples:" >&2
  echo "  $0 Qwen/Qwen3-VL-32B-Thinking models/Qwen3-VL-32B-Thinking" >&2
  echo "  $0 dataset:ludolara/highlighted_images_v5 data/highlighted_images_v5" >&2
  echo "  $0 spaces/gradio/calculator-app spaces/calculator --include '*.py'" >&2
}

parse_artifact() {
  local spec="$1"

  REPO_TYPE=""
  REPO_ID="$spec"

  case "$spec" in
    model:*|dataset:*|space:*)
      REPO_TYPE="${spec%%:*}"
      REPO_ID="${spec#*:}"
      ;;
    models/*)
      REPO_TYPE="model"
      REPO_ID="${spec#models/}"
      ;;
    datasets/*)
      REPO_TYPE="dataset"
      REPO_ID="${spec#datasets/}"
      ;;
    spaces/*)
      REPO_TYPE="space"
      REPO_ID="${spec#spaces/}"
      ;;
  esac
}

has_repo_type_arg() {
  local arg
  for arg in "$@"; do
    if [[ "$arg" == "--repo-type" || "$arg" == --repo-type=* ]]; then
      return 0
    fi
  done
  return 1
}

if [[ $# -gt 0 && ( "${1}" == "-h" || "${1}" == "--help" ) ]]; then
  usage
  exit 0
fi

ARTIFACT="${DEFAULT_ARTIFACT}"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  ARTIFACT="$1"
  shift
fi

parse_artifact "${ARTIFACT}"

if [[ -z "${REPO_ID}" ]]; then
  echo "error: artifact must resolve to a Hugging Face repo id." >&2
  usage
  exit 1
fi

OUTPUT_DIR="data/${REPO_ID##*/}"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  OUTPUT_DIR="$1"
  shift
fi

if [[ -n "${REPO_TYPE}" ]] && has_repo_type_arg "$@"; then
  echo "error: repo type provided twice. Use either an artifact prefix or --repo-type." >&2
  exit 1
fi

if ! command -v hf >/dev/null 2>&1; then
  echo "error: hf CLI not found in PATH." >&2
  echo "install it with: pip install -U \"huggingface_hub[cli]\"" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

cmd=(
  hf download
  "${REPO_ID}"
)

if [[ -n "${REPO_TYPE}" ]]; then
  cmd+=(
    --repo-type "${REPO_TYPE}"
  )
fi

cmd+=(
  --local-dir "${OUTPUT_DIR}"
  --max-workers "${HF_MAX_WORKERS:-4}"
  "$@"
)

if [[ -n "${HF_TOKEN:-}" ]]; then
  cmd+=(--token "${HF_TOKEN}")
fi

echo "Downloading ${ARTIFACT} into ${OUTPUT_DIR}"
"${cmd[@]}"
echo "Download complete: ${OUTPUT_DIR}"
