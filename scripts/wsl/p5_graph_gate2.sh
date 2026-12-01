#!/usr/bin/env bash
# CUDA-graph gate, part 2: the clothing/scene timeline at the shipped protocol's length (62 s, like p4n_keepdelay;
# the 75 s runs of p5_graph_gate.sh matched frame for frame but their videos' tails encode differently), the identity
# layer's numerical checks, then the end-to-end onset A/B (scripts/wsl/p5_e2e_ab.sh).
#   tr -d "\r" < scripts/wsl/p5_graph_gate2.sh > /tmp/p5g2.sh && bash /tmp/p5g2.sh
# Never run it while the user's Scope server holds the GPU.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
P=/mnt/c/git/projects/real-time-gen
R=$P/bench/runs
tr -d "\r" < "$P/scripts/wsl/phase4_actions.sh" > /tmp/p4a_gate2.sh
PREFIX=p5b_graph_chg SEEDS="42 43 44" SECONDS_=62 TIMELINE=$P/bench/timeline_p4_changes.json \
  PLUGIN_ARGS="--set cuda_graphs=true" bash /tmp/p4a_gate2.sh
echo "=== video bytes vs the eager runs (shipped defaults)"
for s in 42 43 44; do
  if cmp -s "$R/p5b_graph_chg_s$s.mp4" "$R/p4n_keepdelay_s$s.mp4"; then echo "IDENTICAL p5b_graph_chg_s$s = p4n_keepdelay_s$s"
  else echo "DIFFERENT p5b_graph_chg_s$s vs p4n_keepdelay_s$s"; fi
done
echo "=== identity layer checks"
cd "$HOME/src/scope" && uv run --no-sync python "$P/plugins/rtg-character/tests/check_identity.py" 2>&1 \
  | grep -vE "triton|select_algorithm|^E1|Traceback \(most recent call last\):$" | tail -25
echo "=== e2e A/B"
tr -d "\r" < "$P/scripts/wsl/p5_e2e_ab.sh" > /tmp/p5e.sh && bash /tmp/p5e.sh
echo "=== p5 gate 2 done"
