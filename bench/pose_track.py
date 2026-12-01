"""Per-frame body and face tracking of a run's video, for the Phase 4 action scorer (bench/action_score.py).

  ~/src/rtg-pose/.venv/bin/python -I bench/pose_track.py <tag> [<tag> ...] [--stride N] [--times file.json]
  -> bench/runs/<tag>_pose.npz

MediaPipe Tasks on the CPU (VIDEO mode, so landmarks are tracked from frame to frame):
  - PoseLandmarker (heavy): 33 body landmarks, x/y normalised to the frame, plus visibility and presence.
  - FaceLandmarker: 52 blendshape scores (jawOpen, mouthSmileLeft, ...) and the head rotation (yaw / pitch / roll,
    degrees, from the facial transformation matrix).
Frame times: frame index / the video's frame rate, or per-frame receive times from --times (end-to-end runs).
--stride 2 keeps every other frame: for RIFE x2 videos, whose generated frames are the odd ones.
Models: scripts/wsl/07_pose_env.sh puts them in ~/src/rtg-pose/models.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import av
import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
MODELS = Path.home() / "src" / "rtg-pose" / "models"


def rotation_deg(m: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from MediaPipe's 4x4 facial transformation matrix (R = Rz Ry Rx)."""
    r = np.asarray(m, dtype=np.float64)[:3, :3]
    sy = math.hypot(r[2, 1], r[2, 2])
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], sy))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


def track(tag: str, stride: int = 1, times: list[float] | None = None, offset: int | None = None) -> Path:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "pose_landmarker_heavy.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5,
    )
    face_opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True,
    )
    src = RUNS / f"{tag}.mp4"
    t_list, pose, pose_ok, bs, rot, face_ok = [], [], [], [], [], []
    names: list[str] = []
    w = h = 0
    t0 = time.perf_counter()
    with av.open(str(src)) as c, vision.PoseLandmarker.create_from_options(pose_opts) as pl, \
            vision.FaceLandmarker.create_from_options(face_opts) as fl:
        stream = c.streams.video[0]
        fps = float(stream.average_rate or 16)
        start = (stride - 1) if offset is None else offset  # RIFE x2: generated frames are the odd ones
        last_ms = -1
        for i, fr in enumerate(c.decode(video=0)):
            if i < start or (i - start) % stride:
                continue
            rgb = fr.to_ndarray(format="rgb24")
            h, w = rgb.shape[:2]
            t = times[i] if times is not None else i / fps
            ms = max(last_ms + 1, int(round(t * 1000)))  # VIDEO mode needs strictly increasing timestamps
            last_ms = ms
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            pr = pl.detect_for_video(img, ms)
            fr_ = fl.detect_for_video(img, ms)
            t_list.append(t)
            if pr.pose_landmarks:
                lm = pr.pose_landmarks[0]
                pose.append([[p.x, p.y, p.z, p.visibility or 0.0, p.presence or 0.0] for p in lm])
                pose_ok.append(True)
            else:
                pose.append([[np.nan] * 5] * 33)
                pose_ok.append(False)
            if fr_.face_landmarks and fr_.face_blendshapes:
                cats = fr_.face_blendshapes[0]
                if not names:
                    names = [cat.category_name for cat in cats]
                bs.append([cat.score for cat in cats])
                rot.append(rotation_deg(fr_.facial_transformation_matrixes[0]))
                face_ok.append(True)
            else:
                bs.append([np.nan] * (len(names) or 52))
                rot.append((np.nan, np.nan, np.nan))
                face_ok.append(False)
    out = RUNS / f"{tag}_pose.npz"
    np.savez_compressed(
        out, t=np.asarray(t_list, np.float64), pose=np.asarray(pose, np.float32), pose_ok=np.asarray(pose_ok),
        face_bs=np.asarray(bs, np.float32), face_names=np.asarray(names), face_rot=np.asarray(rot, np.float32),
        face_ok=np.asarray(face_ok), width=w, height=h, stride=stride, fps=fps,
    )
    dt = time.perf_counter() - t0
    print(f"{tag}: {len(t_list)} frames in {dt:.0f} s ({1000 * dt / max(1, len(t_list)):.0f} ms/frame); "
          f"pose {sum(pose_ok)}/{len(pose_ok)}, face {sum(face_ok)}/{len(face_ok)} -> {out.name}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth frame (2 for RIFE x2 videos)")
    ap.add_argument("--offset", type=int, help="first frame kept (default stride-1: the generated frames of RIFE x2)")
    ap.add_argument("--times", type=Path, help="JSON list of per-frame times in seconds (end-to-end runs)")
    a = ap.parse_args()
    times = json.loads(a.times.read_text()) if a.times else None
    for tag in a.tags:
        track(tag, a.stride, times, a.offset)


if __name__ == "__main__":
    main()
