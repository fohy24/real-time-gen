#!/usr/bin/env bash
# Head-only anchoring with the body/background sink tokens dropped from attention: do clothing and scene
# changes take, and does identity hold?
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
cd "$HOME/src/scope"
tag=p2g_director_headdrop_s42
echo "=== $tag"
/home/fohy2/.local/bin/uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" --seconds 60 --tag "$tag" \
  --preset head_acg_cache_drop 2>&1 | grep -E "^\[plugin\] [0-9]+ chunks|Traceback|Error:|no progress" | cut -c1-220
[ -f "$P/bench/runs/$tag.mp4" ] && bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "$tag"
tr -d "\r" < "$P/scripts/wsl/sweep_phase2.sh" > /tmp/sw2.sh
SEED=42 PRESETS="head_acg_cache_drop" bash /tmp/sw2.sh
echo "=== followup2 done"
