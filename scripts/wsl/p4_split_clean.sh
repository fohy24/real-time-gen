#!/usr/bin/env bash
# The scene split as shipped, against the shipped Phase 4 runs with nothing else changed (the first p4s round also had
# the LLM rewrite the starting prompt; it no longer does): plugin defaults on the clothing timeline, 3 seeds, plus a
# control with scene_tokens=all on seed 42 that must reproduce p4n_keepdelay_s42 byte for byte.
#   tr -d "\r" < scripts/wsl/p4_split_clean.sh > ~/p4sc.sh && bash ~/p4sc.sh
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
R=$P/bench/runs
tr -d "\r" < "$P/scripts/wsl/phase4_actions.sh" > ~/p4a_sc.sh
PREFIX=p4t_all SEEDS=42 TIMELINE=$P/bench/timeline_p4_changes.json SECONDS_=62 \
  PLUGIN_ARGS="--set scene_tokens=all" bash ~/p4a_sc.sh
if cmp -s "$R/p4t_all_s42.mp4" "$R/p4n_keepdelay_s42.mp4"; then echo "=== control IDENTICAL to p4n_keepdelay_s42"
else echo "=== control DIFFERENT from p4n_keepdelay_s42"; fi
PREFIX=p4t_split SEEDS="42 43 44" TIMELINE=$P/bench/timeline_p4_changes.json SECONDS_=62 bash ~/p4a_sc.sh
tr -d "\r" < "$P/scripts/wsl/p4k_sheets.sh" > ~/sheets_sc.sh
bash ~/sheets_sc.sh p4t_split_s42 p4t_split_s43 p4t_split_s44 2>&1 | tail -1
echo "=== p4 split clean done"
