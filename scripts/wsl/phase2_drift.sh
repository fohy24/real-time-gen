#!/usr/bin/env bash
# Fix the 10-minute drift of the head-only default: candidates
#   A  sink_acg_cache   whole start chunk anchored (flat over 10 min) + clothing/scene transitions
#   B  hybrid_acg_cache whole start chunk follows, ACG on head + hair only, + transitions
# Director (stream-page prompt path) for both; full validation (3 seeds, 10 min, head turns) for B.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
plugin() {  # tag preset
  echo "=== $1"
  (cd "$HOME/src/scope" && /home/fohy2/.local/bin/uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" \
    --seconds 60 --ui stream --tag "$1" --preset "$2" 2>&1 | grep -E "^\[plugin\] ([0-9]+ chunks|director)|no progress" | cut -c1-220)
  [ -f "$P/bench/runs/$1.mp4" ] && bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "$1"
}
plugin p2h_director_sinktrans_s42 sink_acg_cache
plugin p2h_director_hybrid_s42 hybrid_acg_cache
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
for s in 42 43 44; do SEED=$s PRESETS="hybrid_acg_cache" bash /tmp/sw2.sh; done
SEED=42 PRESETS="hybrid_acg_cache" PREFIX=p2f SESSION=session_head.json SECONDS_=52 bash /tmp/sw2.sh
SEED=42 PRESETS="hybrid_acg_cache" PREFIX=p2d SUFFIX=_10min SECONDS_=600 bash /tmp/sw2.sh
echo "=== drift done"
