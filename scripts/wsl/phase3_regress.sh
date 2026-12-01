#!/usr/bin/env bash
# Is the afternoon slowdown (580 -> 680-800 ms/chunk) our code or the desktop? Two in-process interleaved A/Bs:
#   1. regress_ab.py: RoPE table cap 16 + empty_cache (current) vs cap 128 (earlier), plugin path, 3 steps
#   2. speed_ab.py: the Phase 3 speed flags on vs off at 4 steps; this morning: off 783 ms, on 717-727 ms
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
cd "$HOME/src/scope" || exit 1
echo "=== regress_ab"
uv run --no-sync python "$P/plugins/rtg-character/tests/regress_ab.py" --rounds 4 --chunks 10 2>&1 \
  | grep -E "^\[(round|ab)\]|Traceback|Error:" | cut -c1-200
echo "=== speed_ab"
uv run --no-sync python "$P/plugins/rtg-character/tests/speed_ab.py" --rounds 2 --chunks 16 \
  --presets "sink_acg_cache,sink_acg_cache:fast_rope=false:index_mirror=false:lean_kv=false" 2>&1 \
  | grep -E "^\[round|^\||Traceback|Error:" | cut -c1-200
echo "=== regress done"
