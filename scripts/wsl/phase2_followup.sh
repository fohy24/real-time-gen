#!/usr/bin/env bash
# Phase 2 follow-up (user feedback 2026-11-30): one-shot actions (director), head-only identity anchoring.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
PY_SCOPE="/home/fohy2/.local/bin/uv run --no-sync python"
RB="$HOME/src/rtg-bench/.venv/bin/python"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
cd "$HOME/src/scope"

plugin() {  # tag, extra args
  local tag="$1"; shift
  echo "=== $tag"
  $PY_SCOPE "$P/plugins/rtg-character/tests/run_plugin.py" --seconds 60 --tag "$tag" "$@" 2>&1 \
    | grep -E "^\[plugin\]|Traceback|Error:" | cut -c1-220
  [ -f "$P/bench/runs/$tag.mp4" ] && bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "$tag"
}

plugin p2g_director_cache_s42
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
SEED=42 PREFIX=p2f SESSION=session_head.json SECONDS_=52 PRESETS="head_acg_cache" bash /tmp/sw2.sh
SEED=42 PRESETS="head_acg_cache" bash /tmp/sw2.sh
plugin p2g_director_head_s42 --preset head_acg_cache
echo "=== followup done"
