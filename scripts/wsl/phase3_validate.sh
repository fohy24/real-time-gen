#!/usr/bin/env bash
# Phase 3 gate for the new defaults (3 steps 1000/667/333, fast RoPE, index mirror, lean KV, 3-frame re-cache):
#   identity/motion: session_v1 3 seeds x 120 s + 10 min (bench path, sink_acg_cache)
#   speed incl. switches: the plugin with a prompt every 4 s (stream-page path), plus the director timeline
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
RB="$HOME/src/rtg-bench/.venv/bin/python"
plugin() {  # tag, extra args
  local tag="$1"; shift
  echo "=== $tag"
  (cd "$HOME/src/scope" && /home/fohy2/.local/bin/uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" \
    --seconds 60 --ui stream --tag "$tag" "$@" 2>&1 | grep -E "^\[plugin\] ([0-9]+ chunks|director)|no progress|Traceback \(most" | cut -c1-240)
  [ -f "$P/bench/runs/$tag.mp4" ] && bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "$tag"
  [ -f "$P/bench/runs/$tag.mp4" ] && "$RB" "$P/bench/motion.py" "$tag" | grep "==="
}
plugin p3e_plugin_every4s_s42 --timeline "$P/bench/timeline_4s.json"
plugin p3e_director_s42
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
for s in 42 43 44; do
  SEED=$s PREFIX=p3c PRESETS="sink_acg_cache" SUFFIX=_3step EXTRA="--steps 1000,667,333" bash /tmp/sw2.sh
done
SEED=42 PREFIX=p3d PRESETS="sink_acg_cache" SUFFIX=_3step_10min SECONDS_=600 EXTRA="--steps 1000,667,333" bash /tmp/sw2.sh
echo "=== p3 validate done"
