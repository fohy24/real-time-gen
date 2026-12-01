#!/usr/bin/env bash
# Phase 3 VRAM fix check:
#   1. the double-buffered streaming encoder agrees with the full-GPU encode (and its VRAM cost)
#   2. the plugin path (prompt every 4 s, stream-page UI), whole-GPU VRAM sampled once a second, load included
#   3. a 60 s bench run (sink_acg_cache, 3 steps): memory stages comparable with p3c/p3d, plus identity/motion
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
cd "$HOME/src/scope" || exit 1
if [ -z "${SKIP_ENC:-}" ]; then
  echo "=== stream encode check"
  uv run --no-sync python "$P/plugins/rtg-character/tests/stream_encode_check.py" 2>&1 \
    | grep -E "^\[(stream|cmp)\]|Traceback|Error" | cut -c1-300
fi
echo "=== plugin every 4 s"
# shellcheck disable=SC2086
uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" --seconds 60 --ui stream \
  --tag "${TAG:-p3f_vram_every4s_s42}" --timeline "$P/bench/timeline_4s.json" ${PLUGIN_ARGS:-} 2>&1 \
  | grep -E "^\[plugin\] (loaded|vram|[0-9]+ chunks|director)|no progress|Traceback|Error" | cut -c1-900
T="${TAG:-p3f_vram_every4s_s42}"
if [ -n "${SCORE:-}" ] && [ -f "$P/bench/runs/$T.mp4" ]; then
  bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "$T"
  "$HOME/src/rtg-bench/.venv/bin/python" "$P/bench/motion.py" "$T" | grep "==="
fi
if [ -z "${SKIP_BENCH:-}" ]; then
  echo "=== bench 60 s"
  tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
  SEED=42 PREFIX=p3f PRESETS="sink_acg_cache" SUFFIX=_3step_vram SECONDS_=60 EXTRA="--steps 1000,667,333" bash /tmp/sw2.sh
fi
echo "=== p3 vram done"
