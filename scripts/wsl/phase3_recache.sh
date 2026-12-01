#!/usr/bin/env bash
# Phase 3 step 1: prompt-switch cost vs re-cached frames (stock 12, 6, 3), stream-page prompt path.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
RB="$HOME/src/rtg-bench/.venv/bin/python"
for n in 0 6 3; do
  tag="p3a_recache${n}_s42"
  echo "=== $tag"
  (cd "$HOME/src/scope" && /home/fohy2/.local/bin/uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" \
    --seconds 60 --ui stream --tag "$tag" --recache-frames "$n" 2>&1 | grep -E "^\[plugin\] [0-9]+ chunks|no progress|Traceback \(most" | cut -c1-240)
  [ -f "$P/bench/runs/$tag.mp4" ] && bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "$tag"
  [ -f "$P/bench/runs/$tag.mp4" ] && "$RB" "$P/bench/motion.py" "$tag" | grep "==="
done
echo "=== recache sweep done"
