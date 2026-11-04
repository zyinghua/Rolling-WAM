#!/usr/bin/env bash
# Trains one model on all four LIBERO suites together (spatial/object/goal/10);
# the data config lists all four suite datasets.
# Usage:
#   bash scripts/libero/train_libero_rolling.sh [hydra_overrides...]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Number of GPUs per node; keep the original eight-GPU default.
NUM_GPUS="${NUM_GPUS:-8}"
if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: NUM_GPUS must be a positive integer, got: $NUM_GPUS" >&2
  exit 2
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GPU_IDS=()
  for ((gpu = 0; gpu < NUM_GPUS; gpu++)); do
    GPU_IDS+=("$gpu")
  done
  CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${GPU_IDS[*]}")"
fi

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/checkpoints}" \
DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}" \
bash scripts/train_zero2.sh "$NUM_GPUS" \
  task=libero_rolling_2cam224_1e-4 \
  "$@"
