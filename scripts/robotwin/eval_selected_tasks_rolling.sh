#!/usr/bin/env bash
# Evaluate the task list in the selected-task data configuration, in clean conditions.
# Usage: bash scripts/robotwin/eval_selected_tasks_rolling.sh <checkpoint.pt> [hydra_overrides...]
set -euo pipefail

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "Usage: bash $0 <checkpoint.pt> [hydra_overrides...]"
  exit 0
fi
if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 <checkpoint.pt> [hydra_overrides...]" >&2
  exit 2
fi

CKPT="$1"
shift
# Resolve the checkpoint relative to the caller before changing directories.
[[ "$CKPT" = /* ]] || CKPT="$PWD/$CKPT"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$REPO_ROOT"

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/checkpoints}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN:-python}" experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_selected_tasks_rolling_3cam_384_1e-4 \
  EVALUATION.task_name=selected EVALUATION.task_config=demo_clean \
  "ckpt=$CKPT" "$@"
