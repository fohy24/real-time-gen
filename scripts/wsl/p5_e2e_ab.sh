#!/usr/bin/env bash
# End-to-end onset A/B (what a viewer sees): the Phase 4 action protocol through Scope's server and a WebRTC client,
# alternating configs (ABAB, a fresh server each) so desktop load drifts hit both. Then pose + action scoring.
#   tr -d "\r" < scripts/wsl/p5_e2e_ab.sh > /tmp/p5e.sh && bash /tmp/p5e.sh
# Env: PREFIX (default e2e_p5), A_ARGS / B_ARGS (client args), ROUNDS (default 2), SECS (default 75).
# Starts and stops its own Scope servers: never run it while the user's server is up.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
PREFIX=${PREFIX:-e2e_p5}
A_ARGS=${A_ARGS:---load cuda_graphs=false}
B_ARGS=${B_ARGS:---load cuda_graphs=true}
tr -d "\r" < "$P/scripts/wsl/phase4_e2e.sh" > /tmp/p4e_ab.sh
for r in $(seq 1 "${ROUNDS:-2}"); do
  P4TAG="${PREFIX}_eager_r$r" P4ARGS="$A_ARGS" bash /tmp/p4e_ab.sh
  P4TAG="${PREFIX}_graphs_r$r" P4ARGS="$B_ARGS" bash /tmp/p4e_ab.sh
done
echo "=== p5 e2e ab done"
