#!/usr/bin/env bash
# Phase 2: identity-layer ablation ladder (plugins/rtg-character identity.py), same protocol as Phase 1a
# (mara, 320x576, LightTAE, merged LoRA, session_v1, 120 s). Scores identity + motion at the end.
# Env: SEED (default 42), PRESETS (space-separated preset names), PREFIX (tag prefix, default p2a),
#      EXTRA (extra bench args, e.g. "--id-set anchor_t=750,500,250"), SUFFIX (tag suffix).
# Stock baseline = Phase 1a runs p1a_mara_i2v_s42/43/44 (the hooked no-op path is bit-identical to stock).
set -uo pipefail
B="$HOME/bench.sh"
P=/mnt/c/git/projects/real-time-gen
D="$P/bench"
PY="$HOME/src/rtg-bench/.venv/bin/python"
SEED="${SEED:-42}"
PREFIX="${PREFIX:-p2a}"
SUFFIX="${SUFFIX:-}"
SECONDS_="${SECONDS_:-120}"
SESSION="${SESSION:-session_v1.json}"
COMMON=(--pipeline longlive --width 320 --height 576 --vae lighttae --merge-builtin-lora --character mara
        --seconds "$SECONDS_" --seed "$SEED" --session "$D/$SESSION")
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
TAGS=()
for preset in ${PRESETS:-sink_follow anchor1_abs anchor1_follow anchor4_follow anchor1_dva anchor1_dva_acg anchor1_acg}; do
  tag="${PREFIX}_${preset}${SUFFIX}_s${SEED}"
  echo "=== $tag"
  "$B" "${COMMON[@]}" --id-preset "$preset" "${EXTRA_ARGS[@]}" --tag "$tag" \
    | grep -E "summary|ABORT|Traceback|Error:|identity layer" | cut -c1-400
  [ -f "$D/runs/$tag.mp4" ] && TAGS+=("$tag")
done
echo "=== scoring ${TAGS[*]}"
bash "$P/scripts/wsl/identity_batch.sh" --ref "$P/characters/mara/source.png" "${TAGS[@]}"
"$PY" "$D/motion.py" "${TAGS[@]}" | grep "==="
echo "=== sweep done"
