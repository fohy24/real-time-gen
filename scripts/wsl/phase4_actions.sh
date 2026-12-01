#!/usr/bin/env bash
# Phase 4 action protocol: the plugin driven by a timeline of UI sends (stream-page path), several seeds, then
# identity (ArcFace), pose tracking and the action scorer for every run.
#   tr -d "\r" < scripts/wsl/phase4_actions.sh > /tmp/p4a.sh && PREFIX=p4a_base bash /tmp/p4a.sh
# Env:
#   PREFIX       run tag prefix; tags are <PREFIX>_s<seed>
#   SEEDS        default "42 43 44"
#   TIMELINE     default bench/timeline_p4_actions.json
#   SECONDS_     default 75
#   PLUGIN_ARGS  extra run_plugin.py args (e.g. "--set neutral=lively")
#   SKIP_GEN=1   only re-score existing runs
# Never run it while the user's Scope server holds the GPU.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
PREFIX=${PREFIX:?set PREFIX}
SEEDS=${SEEDS:-42 43 44}
TIMELINE=${TIMELINE:-$P/bench/timeline_p4_actions.json}
TAGS=()
for s in $SEEDS; do TAGS+=("${PREFIX}_s$s"); done
if [ -z "${SKIP_GEN:-}" ]; then
  cd "$HOME/src/scope" || exit 1
  for s in $SEEDS; do
    echo "=== run ${PREFIX}_s$s"
    # shellcheck disable=SC2086
    uv run --no-sync python "$P/plugins/rtg-character/tests/run_plugin.py" --seconds "${SECONDS_:-75}" --ui stream \
      --tag "${PREFIX}_s$s" --seed "$s" --timeline "$TIMELINE" --no-smi ${PLUGIN_ARGS:-} 2>&1 \
      | grep -E "^\[plugin\] (loaded|[0-9]+ chunks|director)|no progress|Traceback|Error" | cut -c1-600
  done
fi
echo "=== identity"
bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "${TAGS[@]}" 2>&1 | cut -c1-300
echo "=== pose"
tr -d "\r" < "$P/scripts/wsl/pose_batch.sh" > /tmp/pb.sh
JOBS=3 bash /tmp/pb.sh "${TAGS[@]}"
echo "=== actions"
"$HOME/src/rtg-pose/.venv/bin/python" -W ignore -I "$P/bench/action_score.py" "${TAGS[@]}" ${SCORE_ARGS:-}
echo "=== phase4 actions done"
