#!/usr/bin/env bash
# Frame sheets for the clothing-change runs (the colour tracker misses an open jacket at the frame's edge and a
# pale park, so these are judged by eye): 9 frames from the jacket act to the end.
set -euo pipefail
PY=$HOME/src/rtg-pose/.venv/bin/python
F=/mnt/c/git/projects/real-time-gen/bench/frames_at.py
for t in "$@"; do
  "$PY" -I "$F" "$t" 9.0 14.0 20.0 26.0 30.0 36.0 41.0 48.0 56.0 --scale 0.4 --out "${t}_look"
done
