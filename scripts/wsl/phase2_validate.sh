#!/usr/bin/env bash
# Phase 2 close-out: the plugin default (head_acg_cache) on seeds 43/44 (session_v1, 120 s) to complete its
# 3-seed baseline, then the 10-minute exit-criterion session.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
for s in 43 44; do
  SEED=$s PRESETS="head_acg_cache" bash /tmp/sw2.sh
done
SEED=42 PRESETS="head_acg_cache" PREFIX=p2d SUFFIX=_10min SECONDS_=600 bash /tmp/sw2.sh
echo "=== validate done"
