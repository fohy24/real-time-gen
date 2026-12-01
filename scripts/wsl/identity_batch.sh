#!/usr/bin/env bash
# Score identity for run videos. Without a reference image, frame 6 of the stream is the reference
# (self-consistency). Usage: bash identity_batch.sh [--ref path] <tag> [<tag> ...]
set -euo pipefail
PROJ=/mnt/c/git/projects/real-time-gen
PY="$HOME/src/rtg-bench/.venv/bin/python"
extra=()
if [ "${1:-}" = "--ref" ]; then extra=(--ref "$2"); shift 2; fi
for t in "$@"; do
  printf "%-36s " "$t"
  "$PY" "$PROJ/bench/identity.py" --frames "$PROJ/bench/runs/$t.mp4" --metric arcface \
    --csv "$PROJ/bench/runs/${t}_identity.csv" "${extra[@]}" 2>/dev/null | tail -1
done
