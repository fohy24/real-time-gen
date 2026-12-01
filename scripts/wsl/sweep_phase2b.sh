#!/usr/bin/env bash
# Phase 2b: new variants on seed 42 (sink-only ACG, timestep gating, face-crop R2V), then the main
# candidates on seeds 43 and 44. Uses sweep_phase2.sh (same protocol, scores at the end of each call).
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
SEED=42 PRESETS="sink_acg sink_acg_late anchor1_acg_late" bash /tmp/sw2.sh
SEED=42 PRESETS="stock" SUFFIX=_facer2v2 \
  EXTRA="--r2v-every 2 --r2v $P/characters/mara/face_ref_320x576.png" bash /tmp/sw2.sh
for s in 43 44; do
  SEED=$s PRESETS="sink_follow anchor1_acg sink_acg" bash /tmp/sw2.sh
done
echo "=== phase2b done"
