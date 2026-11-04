#!/usr/bin/env bash
# Serve a trained RollingWAM G1 policy over WebSocket.
# Usage:
#   bash scripts/g1/serve_g1_policy.sh <checkpoint.pt> [server options]
# Append imagined frames to one MP4 per session on the server:
#   bash scripts/g1/serve_g1_policy.sh <checkpoint.pt> \
#     --save-imagined-rollouts --imagined-dir ./imagined_rollouts
# Disconnect, instruction change, or Ctrl+C finalizes the video.
# Set G1_FPS (or pass --fps) to the action frequency of your training data.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/g1/serve_g1_policy.sh <checkpoint.pt> [server options]" >&2
  exit 2
fi

CHECKPOINT="$1"
shift

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
PYTHONDONTWRITEBYTECODE=1 \
DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/checkpoints}" \
DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}" \
python scripts/serve.py \
  --checkpoint "$CHECKPOINT" \
  --device cuda:0 \
  --num-steps 10 \
  --embodiment unitree_g1_sonic \
  --image-key ego_view \
  --state-key state \
  --action-key action \
  --fps "${G1_FPS:-10}" \
  --host 0.0.0.0 \
  --port 8000 \
  "$@"
