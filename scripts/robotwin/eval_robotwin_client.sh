#!/usr/bin/env bash
# Simulator-side client for a model server running at --server-uri.
# Evaluate all tasks in clean and randomized conditions:
#   bash scripts/robotwin/eval_robotwin_client.sh --server-uri ws://model-host:8000 --all-tasks
# Use --task NAME, --tasks NAME NAME, or --selected-tasks for a subset.
# Pass --help for simulator, output, and connection options.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
exec "${PYTHON_BIN:-python}" experiments/robotwin/eval_robotwin_remote.py "$@"
