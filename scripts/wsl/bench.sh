#!/usr/bin/env bash
# Run one benchmark inside Scope's environment. All args go to bench/scope_bench.py; --tag is required.
# Usage (from Windows):
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/git/projects/real-time-gen/scripts/wsl/bench.sh --tag ll_576x320 --vae lighttae
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
PROJ=/mnt/c/git/projects/real-time-gen
tag=""
prev=""
for a in "$@"; do [ "$prev" = "--tag" ] && tag="$a"; prev="$a"; done
[ -n "$tag" ] || { echo "--tag required"; exit 2; }
mkdir -p "$PROJ/bench/runs"
cd "$HOME/src/scope"
uv run python -u "$PROJ/bench/scope_bench.py" "$@" 2>&1 | tee "$PROJ/bench/runs/$tag.log" \
  | grep --line-buffered -E "^\[(bench|mem)\]|Error|error|Traceback" || true
