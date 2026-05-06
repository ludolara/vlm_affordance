#!/usr/bin/env bash

set -euo pipefail

# Compatibility shim while callers move to the generic script name.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "${SCRIPT_DIR}/download_hf_artifact.sh" "$@"
