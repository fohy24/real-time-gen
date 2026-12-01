#!/usr/bin/env bash
# Pose-tracking venv for the Phase 4 action scorer (bench/pose_track.py, bench/action_score.py): MediaPipe on
# the CPU, so it never competes with a stream for VRAM. Kept apart from the identity-harness venv
# (~/src/rtg-bench), since mediapipe pins its own numpy / protobuf versions.
#   tr -d "\r" < scripts/wsl/07_pose_env.sh > /tmp/p.sh && bash /tmp/p.sh
# MediaPipe's C library links against OpenGL ES; once, as root: apt-get install -y libgles2
set -euo pipefail
UV=$HOME/.local/bin/uv
VENV=$HOME/src/rtg-pose/.venv
mkdir -p "$(dirname "$VENV")"
[ -x "$VENV/bin/python" ] || "$UV" venv --python 3.12 "$VENV"
"$UV" pip install --python "$VENV/bin/python" mediapipe av
# mediapipe >= 1.0 ships no models: the Tasks API loads .task bundles (official MediaPipe model storage, ~30 MB total)
MODELS=$HOME/src/rtg-pose/models
mkdir -p "$MODELS"
"$VENV/bin/python" - "$MODELS" <<'EOF'
import sys, urllib.request
from pathlib import Path
import mediapipe as mp, numpy, av
base = "https://storage.googleapis.com/mediapipe-models"
for name, url in {
    "pose_landmarker_heavy.task": f"{base}/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "face_landmarker.task": f"{base}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}.items():
    p = Path(sys.argv[1]) / name
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    print(f"{name}: {p.stat().st_size / 1e6:.1f} MB")
print("mediapipe", mp.__version__, "| numpy", numpy.__version__, "| av", av.__version__)
EOF
