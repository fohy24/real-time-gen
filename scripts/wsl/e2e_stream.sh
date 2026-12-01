#!/usr/bin/env bash
# End-to-end stream checks through Scope's server with a WebRTC client (tests/webrtc_e2e.py), one server process:
#   A  the user's live test: the stream page's stock 4 steps honoured, no pacing (the old plugin behaviour)
#   B  3 steps without pacing: what generating faster than playback does
#   C  the plugin as now shipped: stock 4-step list replaced by the plugin's 3 steps, pacing on
# Each session sends a prompt every 4 s (bench/timeline_4s.json), like the stream page's prompt box.
# Env: SECS (default 60), SESSIONS (default "A B C").
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
SECS="${SECS:-60}"
cd "$HOME/src/scope" || exit 1
LOG=/tmp/scope_e2e_server.log
uv run --no-sync daydream-scope > "$LOG" 2>&1 &
for _ in $(seq 1 180); do
  (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null && break  # the API port is open
  sleep 1
done
sleep 2
echo "=== server up"
client() {  # tag, then client args
  local tag="$1"; shift
  echo "=== $tag"
  uv run --no-sync python "$P/plugins/rtg-character/tests/webrtc_e2e.py" --tag "$tag" --seconds "$SECS" --save "$@" 2>&1 \
    | grep -E "^\[e2e\]|Traceback|Error" | cut -c1-700
  sleep 3
}
for s in ${SESSIONS:-A B C}; do
  case "$s" in
    A) client e2e_A_4steps_nopacing --steps 1000,750,500,250 --set rtg_honor_steps=true --set rtg_pacing=false ;;
    B) client e2e_B_3steps_nopacing --steps 1000,667,333 --set rtg_pacing=false ;;
    C) client e2e_C_shipped --steps 1000,750,500,250 ;;
    R) client e2e_R_rife32 --steps 1000,750,500,250 ;;  # the plugin's defaults incl. RIFE x2 (32 fps display)
    # Phase 4: the action protocol as a viewer gets it (prompt -> visible onset); P4TAG, P4ARGS (e.g. --load k=v)
    # shellcheck disable=SC2086
    P4) client "${P4TAG:-e2e_p4}" --steps 1000,750,500,250 --timeline "$P/bench/timeline_p4_actions.json" ${P4ARGS:-} ;;
  esac
done
pkill -f "daydream-scope" ; sleep 3
echo "=== server log (plugin + frame processor)"
grep -E "rtg-character: |Total frames|HARD CUT: Executing" "$LOG" | cut -c1-300
echo "=== e2e done"
