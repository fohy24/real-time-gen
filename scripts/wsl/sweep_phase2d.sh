#!/usr/bin/env bash
# Phase 2d: confirm sink_acg_cache on seeds 43/44, then the 10-minute exit run (seed 42).
# Waits for Phase 2c to finish first, so runs never share the GPU.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
until grep -q "phase2c done" "$P/bench/runs/sweep_p2c.log" 2>/dev/null; do sleep 30; done
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
for s in 43 44; do
  SEED=$s PRESETS="sink_acg_cache" bash /tmp/sw2.sh
done
# 10-minute session (the exit criterion); the identity layer's RoPE table removes the 4.2-min hard cut
SEED=42 PRESETS="sink_acg_cache" PREFIX=p2d SUFFIX=_10min SECONDS_=600 bash /tmp/sw2.sh
echo "=== phase2d done"
