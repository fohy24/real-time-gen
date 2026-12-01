#!/usr/bin/env bash
# Head-turn prompt following: stock vs the identity layer (is the layer making the character rigid?).
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
SEED="${SEED:-42}" PREFIX=p2f SESSION=session_head.json SECONDS_=52 \
  PRESETS="${PRESETS:-stock sink_follow sink_acg_cache}" bash /tmp/sw2.sh
echo "=== head sweep done"
