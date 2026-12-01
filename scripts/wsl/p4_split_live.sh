#!/usr/bin/env bash
# 1. Sweater grain, round 2: scene transitions drop and re-anchor only the background tokens (scene_tokens=background;
#    the body keeps its anchor), clothing transitions as shipped (cache copy) or re-encoded. Clothing timeline, 62 s,
#    3 seeds; then frame sheets and the torso texture numbers.
# 2. The live extras through Scope (scripts/wsl/p4_live_extras.sh): control page + NDI, then LLM free text.
#   tr -d "\r" < scripts/wsl/p4_split_live.sh > ~/p4sl.sh && bash ~/p4sl.sh
# Never run it while the user's Scope server holds the GPU.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
tr -d "\r" < "$P/scripts/wsl/phase4_ab.sh" > ~/p4ab_sl.sh
if [ -z "${SKIP_SPLIT:-}" ]; then
  TIMELINE=$P/bench/timeline_p4_changes.json SECONDS_=62 bash ~/p4ab_sl.sh \
    "p4s_split|--set scene_tokens=background" \
    "p4s_split_re|--set scene_tokens=background --set refresh_mode=reencode"
  tr -d "\r" < "$P/scripts/wsl/p4k_sheets.sh" > ~/sheets_sl.sh
  bash ~/sheets_sl.sh p4s_split_s42 p4s_split_s43 p4s_split_s44 p4s_split_re_s42 p4s_split_re_s43 p4s_split_re_s44 \
    2>&1 | tail -1
  echo "=== texture"
  "$HOME/src/rtg-pose/.venv/bin/python" -I "$P/bench/texture_track.py" p4s_split_s42 p4s_split_s43 p4s_split_s44 \
    p4s_split_re_s42 p4s_split_re_s43 p4s_split_re_s44
fi
if [ -z "${SKIP_LIVE:-}" ]; then
  tr -d "\r" < "$P/scripts/wsl/p4_live_extras.sh" > ~/p4live.sh
  bash ~/p4live.sh
fi
echo "=== p4 split+live done"
