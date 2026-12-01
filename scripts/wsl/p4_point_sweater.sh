#!/usr/bin/env bash
# Phase 4 leftovers, headless (plugin defaults incl. CUDA graphs):
#  1. pointing phrasing sweep: bench/timeline_p4_point.json, 3 seeds, caption overrides (bench/overrides/point_*.json),
#     then the action scorer and bench/point_angle.py (forearm elevation: level vs up);
#  2. sweater grain: re-anchor from a re-encoded decoded frame (refresh_mode=reencode, blur 0 / 1.0) on the clothing
#     timeline at the shipped protocol's length (62 s); baseline = p4n_keepdelay (refresh from the cache's K/V).
#   tr -d "\r" < scripts/wsl/p4_point_sweater.sh > ~/p4ps.sh && bash ~/p4ps.sh
# Never run it while the user's Scope server holds the GPU.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
O=$P/bench/overrides
tr -d "\r" < "$P/scripts/wsl/phase4_ab.sh" > ~/p4ab_ps.sh
if [ -z "${SKIP_POINT:-}" ]; then
  TIMELINE=$P/bench/timeline_p4_point.json SECONDS_=45 bash ~/p4ab_ps.sh \
    "p4q_pt0|" \
    "p4q_pt1|--set library_overrides=$O/point_v1_grammar.json" \
    "p4q_pt2|--set library_overrides=$O/point_v2_level.json" \
    "p4q_pt3|--set library_overrides=$O/point_v3_chest.json"
  for v in pt0 pt1 pt2 pt3; do
    echo "=== point angles p4q_$v"
    "$HOME/src/rtg-pose/.venv/bin/python" -I "$P/bench/point_angle.py" "p4q_${v}_s42" "p4q_${v}_s43" "p4q_${v}_s44" \
      | tail -1
  done
fi
if [ -z "${SKIP_SWEATER:-}" ]; then
  TIMELINE=$P/bench/timeline_p4_changes.json SECONDS_=62 bash ~/p4ab_ps.sh \
    "p4r_reenc0|--set refresh_mode=reencode" \
    "p4r_reenc1|--set refresh_mode=reencode --set refresh_blur=1.0"
fi
echo "=== p4 point+sweater done"
