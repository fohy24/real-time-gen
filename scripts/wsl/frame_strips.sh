#!/usr/bin/env bash
# Make a 3-frame strip (frames 40, 200, 440 by default) per run video, for quick visual checks.
# Usage: bash frame_strips.sh <tag> [<tag> ...]     -> bench/runs/frames/<tag>_strip.png
set -euo pipefail
RUNS=/mnt/c/git/projects/real-time-gen/bench/runs
FRAMES="${FRAMES:-40 200 440}"
mkdir -p "$RUNS/frames"
sel=""
n=0
for f in $FRAMES; do sel="${sel:+$sel+}eq(n\\,$f)"; n=$((n+1)); done
for t in "$@"; do
  ffmpeg -loglevel error -y -i "$RUNS/$t.mp4" -vf "select=$sel,tile=${n}x1" -frames:v 1 "$RUNS/frames/${t}_strip.png"
  echo "$RUNS/frames/${t}_strip.png"
done
