#!/usr/bin/env bash
# Phase 4 checks: annotated frames at moments where the scorer and the eye may disagree.
set -euo pipefail
PY=$HOME/src/rtg-pose/.venv/bin/python
F=/mnt/c/git/projects/real-time-gen/bench/frames_at.py
for t in p4i_chg_layer_s42 p4i_chg_layer_s43 p4i_chg_plain_s42 p4i_chg_plain_s43 p4i_chg_plain_s44; do
  "$PY" -I "$F" "$t" 9.0 14.0 20.0 26.0 30.0 36.0 41.0 48.0 56.0 --scale 0.4 --out "${t}_look"
done
