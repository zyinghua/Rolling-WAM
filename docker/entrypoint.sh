#!/usr/bin/env bash
# Use the bundled checkout, or a checkout mounted at ROLLINGWAM_REPO_DIR.
set -euo pipefail

REPO_DIR="${ROLLINGWAM_REPO_DIR:-/workspace/Rolling-WAM}"

if [[ ! -f "$REPO_DIR/pyproject.toml" || ! -d "$REPO_DIR/src/rollingwam" ]]; then
  echo "Rolling-WAM checkout not found at $REPO_DIR. Set ROLLINGWAM_REPO_DIR to the mounted checkout." >&2
  exit 1
fi
REPO_DIR="$(cd "$REPO_DIR" && pwd)"

# Prefer mounted source over the editable path baked into the image. Startup
# does not install packages or require a writable Python environment.
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO_DIR"
if [[ $# -eq 0 ]]; then
  set -- bash
fi
exec "$@"
