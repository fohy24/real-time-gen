"""Where does she point? For each point action of a scored run (`<tag>_actions.csv` + `<tag>_pose.npz`), the median
elevation of the pointing forearm (elbow -> index fingertip) over the frames where a hand is out to the side
(lateral >= 0.6 shoulder widths): ~0 deg = level, 90 = straight up. The live complaint was "points up at the frame's
edge" (Phase 4); the success spec only checks that a hand is out to the side.

  python bench/point_angle.py <tag> [<tag> ...]      (rtg-pose venv)
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"


def angles(tag: str) -> list[dict]:
    z = np.load(RUNS / f"{tag}_pose.npz")
    t = z["t"]
    W, H = float(z["width"]), float(z["height"])
    p = z["pose"].astype(np.float64)
    xy = p[..., :2] * np.array([W, H])
    vis = p[..., 3]
    ls, rs = xy[:, 11], xy[:, 12]
    S = float(np.nanmedian(np.linalg.norm(ls - rs, axis=1)))
    mid = (ls + rs) / 2
    rows = []
    with open(RUNS / f"{tag}_actions.csv") as f:
        for r in csv.DictReader(f):
            if not r["action"].startswith("point"):
                continue
            t0, dur = float(r["t0"]), float(r["dur"])
            m = (t >= t0) & (t < t0 + dur + 1.0)
            el = []
            for i in np.nonzero(m)[0]:
                best = None
                for e, idx in ((13, 19), (14, 20)):  # left / right elbow -> index fingertip
                    if vis[i, idx] < 0.5 or vis[i, e] < 0.5:
                        continue
                    lat = abs(xy[i, idx, 0] - mid[i, 0]) / S
                    if lat >= 0.6 and (best is None or lat > best[0]):
                        dx, dy = xy[i, idx, 0] - xy[i, e, 0], xy[i, e, 1] - xy[i, idx, 1]  # dy > 0: hand above elbow
                        best = (lat, math.degrees(math.atan2(dy, abs(dx) + 1e-6)))
                if best is not None:
                    el.append(best[1])
            rows.append({"t0": t0, "sent": r["sent"], "ok": r["success"], "frames": len(el),
                         "elev_deg": round(float(np.median(el)), 1) if el else None})
    return rows


def main() -> int:
    allv = []
    for tag in sys.argv[1:]:
        for r in angles(tag):
            print(f"{tag:32s} {r['t0']:5.1f}s  ok={r['ok']}  elev {r['elev_deg']}  ({r['frames']} frames)  {r['sent']}")
            if r["elev_deg"] is not None and "camera" not in r["sent"]:
                allv.append(r["elev_deg"])
    if allv:
        print(f"=== sideways points: median elevation {np.median(allv):.1f} deg over {len(allv)} "
              f"(level < 30: {sum(v < 30 for v in allv)}, up > 60: {sum(v > 60 for v in allv)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
