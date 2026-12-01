#!/usr/bin/env bash
# Phase 4 extras through Scope's server (what a viewer and OBS get), one server process:
#  1. the action protocol sent through the plugin's control page (http://127.0.0.1:8090), with Scope's NDI output on
#     (output_sinks) and tests/ndi_recv.py measuring the NDI feed at the same time; then pose + action scoring;
#  2. free-text commands through the stream page's prompt box (the LLM director), video saved for review.
#   tr -d "\r" < scripts/wsl/p4_live_extras.sh > ~/p4live.sh && bash ~/p4live.sh
# Env: PREFIX (default e2e_p4x), SECS (default 75). Starts and stops its own server: never while the user's is up.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
P=/mnt/c/git/projects/real-time-gen
T=$P/plugins/rtg-character/tests
PREFIX=${PREFIX:-e2e_p4x}
SECS=${SECS:-75}
cd "$HOME/src/scope" || exit 1
LOG=$HOME/p4live_server.log
uv run --no-sync daydream-scope > "$LOG" 2>&1 &
for _ in $(seq 1 180); do
  (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null && break
  sleep 1
done
sleep 2
echo "=== server up"
echo "=== ${PREFIX}_ctl: control page + NDI (an NDI sink node in the graph, as the graph editor makes it)"
uv run --no-sync python "$T/ndi_recv.py" --source rtg-character --seconds "$((SECS - 15))" --wait 240 \
  --tag "${PREFIX}_ctl" > "$HOME/p4live_ndi.log" 2>&1 &
NDI_PID=$!
uv run --no-sync python "$T/webrtc_e2e.py" --tag "${PREFIX}_ctl" --seconds "$SECS" --save \
  --steps 1000,750,500,250 --timeline "$P/bench/timeline_p4_actions.json" \
  --control-url http://127.0.0.1:8090 --ndi-sink rtg-character 2>&1 | grep -E "^\[e2e\]|Traceback|Error" | cut -c1-600
wait "$NDI_PID"
grep -E "^\[ndi-recv\]|Traceback|Error" "$HOME/p4live_ndi.log" | cut -c1-600
sleep 3
if [ -z "${SKIP_LLM:-}" ]; then
  echo "=== ${PREFIX}_llm: free text (LLM director)"
  uv run --no-sync python "$T/webrtc_e2e.py" --tag "${PREFIX}_llm" --seconds 55 --save \
    --steps 1000,750,500,250 --timeline "$P/bench/timeline_p4_freetext.json" 2>&1 \
    | grep -E "^\[e2e\]|Traceback|Error" | cut -c1-600
fi
pkill -f "daydream-scope"; sleep 3
echo "=== server log (plugin, LLM, NDI)"
grep -E "rtg-character: (LLM|control|NDI|CUDA graphs)|LLM director|Output sink|Multi-sink|NDIOutputSink|Traceback" \
  "$LOG" | cut -c1-300 | tail -60
echo "=== pose + actions (control-page session)"
"$HOME/src/rtg-pose/.venv/bin/python" -I "$P/bench/pose_track.py" "${PREFIX}_ctl" \
  --times "$P/bench/runs/${PREFIX}_ctl_e2e_frames.json" 2>&1 | grep -E "frames in|Error"
"$HOME/src/rtg-pose/.venv/bin/python" -W ignore -I "$P/bench/action_score.py" "${PREFIX}_ctl"
echo "=== p4 live extras done"
