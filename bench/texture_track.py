"""Clothing grain as a number: high-frequency energy of the torso, per window between re-anchors.

For each frame that has a pose (`<tag>_pose.npz`), a torso box below the shoulders (from the shoulder landmarks) is cut
from the run's video, and the mean absolute Laplacian of its grey values, divided by their standard deviation, is the
"grain" (finer texture -> higher). Windows come from the run's director trace: each transition's re-anchor
("refresh") starts a new window. The texture after the later re-anchors (the sweater under the jacket) is what the
Phase 4 grain complaint is about. Judge frame sheets too: an open jacket or a new garment changes the number as well.

  ~/src/rtg-pose/.venv/bin/python -I bench/texture_track.py <tag> [<tag> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
CHUNK_S = 0.75


def grain(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.mean() / (g.std() + 1e-3))


def track(tag: str) -> list[tuple[float, float]]:
    z = np.load(RUNS / f"{tag}_pose.npz")
    t, pose = z["t"], z["pose"].astype(np.float64)
    W, H = float(z["width"]), float(z["height"])
    stride = int(z["stride"]) if "stride" in z.files else 1
    start = stride - 1
    out = []
    k = 0
    with av.open(str(RUNS / f"{tag}.mp4")) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i < start or (i - start) % stride:
                continue
            if k >= len(t):
                break
            p = pose[k]
            ti = float(t[k])
            k += 1
            if np.isnan(p[11, 0]) or p[11, 3] < 0.5 or p[12, 3] < 0.5:
                continue
            ls, rs = p[11, :2] * (W, H), p[12, :2] * (W, H)
            S = float(np.linalg.norm(ls - rs))
            x0, x1 = int(max(0, min(ls[0], rs[0]) + 0.1 * S)), int(min(W, max(ls[0], rs[0]) - 0.1 * S))
            y0 = int(max(ls[1], rs[1]) + 0.2 * S)
            y1 = int(min(H - 1, y0 + 1.1 * S))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            rgb = fr.to_ndarray(format="rgb24")[y0:y1, x0:x1]
            out.append((ti, grain(rgb.mean(axis=2))))
    return out


def windows(tag: str) -> list[tuple[str, float, float]]:
    """(label, start s, end s): before the first re-anchor, then one window per re-anchor."""
    tr = json.loads((RUNS / f"{tag}_director.json").read_text())
    trace = tr["trace"] if isinstance(tr, dict) and "trace" in tr else tr
    refresh = [r["chunk"] * CHUNK_S for r in trace if isinstance(r, dict) and r.get("transition") == "refresh"]
    edges = [0.0] + refresh + [1e9]
    labels = ["start"] + [f"after re-anchor {n + 1}" for n in range(len(refresh))]
    return [(lab, a, b) for lab, a, b in zip(labels, edges, edges[1:])]


def main() -> int:
    for tag in sys.argv[1:]:
        g = track(tag)
        row = []
        for lab, a, b in windows(tag):
            v = [x for ti, x in g if a + 1.0 <= ti < b]  # skip the first second after a re-anchor
            row.append(f"{lab} ({a:.0f}s): {np.median(v):.3f}" if v else f"{lab} ({a:.0f}s): -")
        print(f"{tag:28s} " + " | ".join(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
