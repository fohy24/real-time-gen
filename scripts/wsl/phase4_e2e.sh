#!/usr/bin/env bash
# Phase 4 end to end: the action protocol through Scope's server and a WebRTC client (what a viewer sees), then
# pose tracking on the received frames with their arrival times and the action scorer (prompt -> visible onset).
#   tr -d "\r" < scripts/wsl/phase4_e2e.sh > /tmp/p4e.sh && P4TAG=e2e_p4_base bash /tmp/p4e.sh
# Env: P4TAG (run tag), P4ARGS (client args, e.g. "--load action_library=true"), SECS (default 75).
# Starts and stops its own Scope server: never run it while the user's server is up.
set -uo pipefail
P=/mnt/c/git/projects/real-time-gen
TAG=${P4TAG:-e2e_p4}
tr -d "\r" < "$P/scripts/wsl/e2e_stream.sh" > /tmp/e2e_stream.sh
SECS=${SECS:-75} SESSIONS=P4 P4TAG="$TAG" P4ARGS="${P4ARGS:-}" bash /tmp/e2e_stream.sh
echo "=== pose (all received frames, arrival times)"
"$HOME/src/rtg-pose/.venv/bin/python" -I "$P/bench/pose_track.py" "$TAG" --times "$P/bench/runs/${TAG}_e2e_frames.json" \
  2>&1 | grep -E "frames in|Error"
echo "=== actions"
"$HOME/src/rtg-pose/.venv/bin/python" -W ignore -I "$P/bench/action_score.py" "$TAG"
echo "=== phase4 e2e done"
