#!/usr/bin/env bash
# Phase 1b diagnostics for identity drift (mara, seed 42, 120 s, same config as Phase 1a):
#   noswitch : idle prompt only -> is drift caused by action switches?
#   r2v1     : session_v1 + reference image as VACE R2V conditioning on EVERY chunk -> does continuous
#              reference conditioning hold identity, and what does it cost?
set -uo pipefail
B="$HOME/bench.sh"
D=/mnt/c/git/projects/real-time-gen/bench
COMMON=(--pipeline longlive --width 320 --height 576 --vae lighttae --merge-builtin-lora --character mara --seconds 120 --seed 42)
run() { echo "=== $*"; "$B" "${COMMON[@]}" "$@" | grep -E "summary|ABORT|Traceback|Error:" | cut -c1-300; }
run --session "$D/session_idle.json" --tag p1b_mara_i2v_noswitch_s42
run --session "$D/session_v1.json" --r2v-every 1 --tag p1b_mara_i2v_r2v1_s42
echo "=== sweep done"
