"""Motion metrics per chunk, to tell "acting" from "frozen" (identity scores alone reward a frozen stream).

For each 12-frame chunk:
  motion   mean |frame_t - frame_t-1| over the chunk (0-255 scale): how much is moving right now
  pose_dev mean |middle frame - frame 0| over the body region (lower 70% of the frame), after
           normalising each frame to zero mean / unit std so global colour or contrast drift does
           not count as "movement": how far the character is from the start pose.
  responsiveness  median motion during action steps / median motion during idle steps.
           ~1.0 = actions requested but nothing extra moves (frozen); stock LongLive is ~1.3.

Writes bench/runs/<tag>_motion.csv and prints per-action medians (joined with <tag>.csv).
  ~/src/rtg-bench/.venv/bin/python bench/motion.py <tag> [<tag> ...]
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import av
import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
CHUNK = 12


def frames(path: Path):
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="gray").astype(np.float32)


def znorm(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-6)


for tag in sys.argv[1:]:
    rows, prev, first, buf = [], None, None, []
    for i, g in enumerate(frames(RUNS / f"{tag}.mp4")):
        if first is None:
            first = g
            body0 = int(g.shape[0] * 0.3)
        buf.append((g, float(np.abs(g - prev).mean()) if prev is not None else 0.0))
        prev = g
        if len(buf) == CHUNK:
            mid = buf[CHUNK // 2][0]
            rows.append({
                "chunk": len(rows),
                "motion": round(statistics.mean(m for _, m in buf), 3),
                "pose_dev": round(float(np.abs(znorm(mid[body0:]) - znorm(first[body0:])).mean()), 4),
            })
            buf = []
    with (RUNS / f"{tag}_motion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chunk", "motion", "pose_dev"])
        w.writeheader()
        w.writerows(rows)

    timing = {int(r["chunk"]): r for r in csv.DictReader((RUNS / f"{tag}.csv").open())}
    by_action = defaultdict(lambda: ([], []))
    for r in rows[1:]:
        a = timing.get(r["chunk"], {}).get("action") or "all"
        by_action[a][0].append(r["motion"])
        by_action[a][1].append(r["pose_dev"])
    idle = by_action.get("idle")
    acts = [v[0] for a, v in by_action.items() if a != "idle"]
    resp = (statistics.median([m for v in acts for m in v]) / statistics.median(idle[0])) if idle and acts else float("nan")
    print(f"=== {tag}: motion median {statistics.median(r['motion'] for r in rows[1:]):.2f}, "
          f"pose_dev median {statistics.median(r['pose_dev'] for r in rows[1:]):.3f}, responsiveness {resp:.2f}")
    print("  pose_dev per action: " + "  ".join(f"{a}={statistics.median(v[1]):.3f}" for a, v in by_action.items()))
    print("  motion   per action: " + "  ".join(f"{a}={statistics.median(v[0]):.2f}" for a, v in by_action.items()))
