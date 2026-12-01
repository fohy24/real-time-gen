#!/usr/bin/env bash
# Phase 3: 4 steps (new defaults: fast RoPE + index mirror) vs two 3-step schedules, seed 42, session_v1 120 s.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
SEED=42 PREFIX=p3b PRESETS="sink_acg_cache" SUFFIX=_4step bash /tmp/sw2.sh
SEED=42 PREFIX=p3b PRESETS="sink_acg_cache" SUFFIX=_3step_1000_750_250 EXTRA="--steps 1000,750,250" bash /tmp/sw2.sh
SEED=42 PREFIX=p3b PRESETS="sink_acg_cache" SUFFIX=_3step_1000_667_333 EXTRA="--steps 1000,667,333" bash /tmp/sw2.sh
echo "=== steps done"
