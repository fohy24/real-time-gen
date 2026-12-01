#!/usr/bin/env bash
# Pose + face tracking (bench/pose_track.py) for several runs, JOBS at a time on the CPU.
#   tr -d "\r" < scripts/wsl/pose_batch.sh > /tmp/pb.sh && JOBS=3 bash /tmp/pb.sh <tag> [<tag> ...]
# Env: JOBS (default 3), ARGS (extra pose_track.py args, e.g. "--stride 2").
# Don't run it next to a timed GPU benchmark: it loads several CPU cores.
set -uo pipefail
PY=$HOME/src/rtg-pose/.venv/bin/python
SRC=/mnt/c/git/projects/real-time-gen/bench/pose_track.py
JOBS=${JOBS:-3}
for tag in "$@"; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  ( "$PY" -I "$SRC" "$tag" ${ARGS:-} 2>&1 | grep -E "frames in|Error|error" ) &
done
wait
echo "pose_batch done"
