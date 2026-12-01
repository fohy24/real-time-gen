#!/usr/bin/env bash
# A/B/A/B of the text-encoder load path on steady speed (plugin path, prompt every 4 s, 30 s each):
#   old = Scope's load (encoder on the GPU, then parked)   RTG_TE_GPU_LOAD=1
#   new = encoder kept in CPU RAM during load (text_encoder_on_cpu)
# No nvidia-smi sampling and no warm-up in either arm, so only the load path differs.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
cd "$HOME/src/scope" || exit 1
run() {  # tag, then env assignments via `env`
  local tag="$1"; shift
  echo "=== $tag"
  env "$@" uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" --seconds 30 --ui stream \
    --no-smi --no-warmup --tag "$tag" --timeline "$P/bench/timeline_4s.json" 2>&1 \
    | grep -E "^\[plugin\] (vram after|[0-9]+ chunks)|no progress|Traceback|Error:" | cut -c1-500
  free -m | awk 'NR<=3'
}
for i in 1 2; do
  run "p3h_old_$i" RTG_TE_GPU_LOAD=1
  run "p3h_new_$i" RTG_TE_GPU_LOAD=0
done
echo "=== ab done"
