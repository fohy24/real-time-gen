#!/usr/bin/env bash
# Phase 0 sweep: decoders, precision, resolution, pipelines. ~30 s of content per run.
# Results: bench/runs/p0_*.json|csv|mp4|log
set -uo pipefail
B="$HOME/bench.sh"
S=30
run() { echo "=== $*"; "$B" --seconds $S --switch-every 6 "$@" | grep -E "summary|ABORT|Error|Traceback" | cut -c1-400; }

# Decoders (LongLive, BF16, 576x320)
run --pipeline longlive --width 576 --height 320 --vae wan      --tag p0_ll_576x320_wan
run --pipeline longlive --width 576 --height 320 --vae lightvae --tag p0_ll_576x320_lightvae
run --pipeline longlive --width 576 --height 320 --vae tae      --tag p0_ll_576x320_tae
run --pipeline longlive --width 576 --height 320 --vae lighttae --tag p0_ll_576x320_lighttae
# Precision
run --pipeline longlive --width 576 --height 320 --vae lighttae --quant fp8 --tag p0_ll_576x320_lighttae_fp8
# Resolution / orientation (lighttae, BF16)
run --pipeline longlive --width 320 --height 576 --vae lighttae --tag p0_ll_320x576_lighttae
run --pipeline longlive --width 640 --height 368 --vae lighttae --tag p0_ll_640x368_lighttae
run --pipeline longlive --width 832 --height 480 --vae lighttae --tag p0_ll_832x480_lighttae
# Other pipelines
run --pipeline memflow        --width 576 --height 320 --vae lighttae --tag p0_mf_576x320_lighttae
run --pipeline reward-forcing --width 576 --height 320 --vae lighttae --tag p0_rf_576x320_lighttae
echo "=== sweep done"
