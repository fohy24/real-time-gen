#!/usr/bin/env bash
# CUDA-graph gate (after Phase 4): the plugin with cuda_graphs=true on the Phase 4 protocols, then a byte compare of
# each run's video with the shipped-defaults eager run of the same seed and timeline (identical video = identical
# identity and action scores), then the usual identity/pose/action scoring.
#   tr -d "\r" < scripts/wsl/p5_graph_gate.sh > /tmp/p5g.sh && bash /tmp/p5g.sh
# Never run it while the user's Scope server holds the GPU.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
R=$P/bench/runs
tr -d "\r" < "$P/scripts/wsl/phase4_actions.sh" > /tmp/p4a_gate.sh
PREFIX=${PREFIX:-p5a_graph}
EXTRA=${EXTRA:---set cuda_graphs=true}
# actions timeline: seed 42 against p4o_shipped_act_s42
PREFIX=${PREFIX}_act SEEDS=42 PLUGIN_ARGS="$EXTRA" bash /tmp/p4a_gate.sh
# clothing/scene timeline (eager fallback during transitions): 3 seeds against p4n_keepdelay (= shipped defaults)
PREFIX=${PREFIX}_chg SEEDS="42 43 44" TIMELINE=$P/bench/timeline_p4_changes.json PLUGIN_ARGS="$EXTRA" bash /tmp/p4a_gate.sh
echo "=== video bytes vs the eager runs"
cmpv() { if cmp -s "$R/$1.mp4" "$R/$2.mp4"; then echo "IDENTICAL $1 = $2"; else echo "DIFFERENT $1 vs $2"; fi; }
cmpv "${PREFIX}_act_s42" p4o_shipped_act_s42
for s in 42 43 44; do cmpv "${PREFIX}_chg_s$s" "p4n_keepdelay_s$s"; done
echo "=== p5 graph gate done"
