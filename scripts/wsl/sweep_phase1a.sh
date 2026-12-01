#!/usr/bin/env bash
# Phase 1a: stock character stream for the test character `mara`.
# LongLive + VACE extension from the one start image, BF16, LightTAE, merged LoRA, 320x576, session_v1,
# 120 s per run, 3 seeds; plus one text-only run (same prompts, no start image) for comparison.
set -uo pipefail
B="$HOME/bench.sh"
SES=/mnt/c/git/projects/real-time-gen/bench/session_v1.json
COMMON=(--pipeline longlive --width 320 --height 576 --vae lighttae --merge-builtin-lora --character mara --session "$SES" --seconds 120)
run() { echo "=== $*"; "$B" "${COMMON[@]}" "$@" | grep -E "summary|ABORT|Traceback|Error:" | cut -c1-300; }
run --seed 42 --tag p1a_mara_i2v_s42
run --seed 43 --tag p1a_mara_i2v_s43
run --seed 44 --tag p1a_mara_i2v_s44
run --seed 42 --text-only --tag p1a_mara_text_s42
echo "=== sweep done"
