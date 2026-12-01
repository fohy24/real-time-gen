#!/usr/bin/env bash
# Phase 2c: ACG strength on the sink-only variant (seed 42), and seeds 43/44 for the late-step gating variant.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
SEED=42 PRESETS="sink_acg" SUFFIX=_a05 EXTRA="--id-set acg_alpha=0.5" bash /tmp/sw2.sh
SEED=42 PRESETS="sink_acg" SUFFIX=_cache EXTRA="--id-set acg_in_cache_pass=true" bash /tmp/sw2.sh
for s in 43 44; do
  SEED=$s PRESETS="sink_acg_late" bash /tmp/sw2.sh
done
echo "=== phase2c done"
