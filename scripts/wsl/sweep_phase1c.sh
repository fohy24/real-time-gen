#!/usr/bin/env bash
# Phase 1c: how often must the reference be re-sent (VACE R2V) to hold identity? Cost vs benefit.
# Same config as Phase 1a/1b (mara, seed 42, 120 s, session_v1).
set -uo pipefail
B="$HOME/bench.sh"
D=/mnt/c/git/projects/real-time-gen/bench
COMMON=(--pipeline longlive --width 320 --height 576 --vae lighttae --merge-builtin-lora --character mara --seconds 120 --seed 42 --session "$D/session_v1.json")
run() { echo "=== $*"; "$B" "${COMMON[@]}" "$@" | grep -E "summary|ABORT|Traceback|Error:" | cut -c1-300; }
run --r2v-every 2 --tag p1c_mara_i2v_r2v2_s42
run --r2v-every 4 --tag p1c_mara_i2v_r2v4_s42
echo "=== sweep done"
