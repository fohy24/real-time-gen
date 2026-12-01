#!/usr/bin/env bash
# Phase 3 close-out:
#   1. RoPE table cap 16 vs 128 without the allocator flush (regress_ab.py, interleaved in one process)
#   2. the plugin as shipped: warm-up at load, a send every 4 s on the stream-page path, nvidia-smi sampled
#      once a second (load included); scored for identity and motion
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
cd "$HOME/src/scope" || exit 1
echo "=== regress_ab (no flush)"
uv run --no-sync python "$P/plugins/rtg-character/tests/regress_ab.py" --rounds 6 --chunks 10 2>&1 \
  | grep -E "^\[ab|Traceback|Error:" | cut -c1-200
echo "=== plugin as shipped"
tr -d "\r" < "$P/scripts/wsl/phase3_vram.sh" > /tmp/p3v.sh
SKIP_ENC=1 SKIP_BENCH=1 SCORE=1 TAG=p3g_shipped_every4s_s42 bash /tmp/p3v.sh
echo "=== final done"
