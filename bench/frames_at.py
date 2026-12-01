"""Frames of a run at given times, tiled into one labelled sheet, optionally with the tracked pose drawn on.

  python bench/frames_at.py <tag> <t1> <t2> ... [--pose] [--out name] [--scale 0.5]
  -> bench/runs/frames/<out or tag_at>.png

Times in seconds of the video (16 fps runs: frame = t * 16). --pose draws <tag>_pose.npz landmarks (hands
green when visible, red when MediaPipe marks them invisible). Needs PyAV + Pillow (pose or identity venv).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

RUNS = Path(__file__).resolve().parent / "runs"
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (15, 19), (16, 20)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("times", nargs="+", type=float)
    ap.add_argument("--pose", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--scale", type=float, default=0.75)
    a = ap.parse_args()
    with av.open(str(RUNS / f"{a.tag}.mp4")) as c:
        fps = float(c.streams.video[0].average_rate or 16)
        want = {int(round(t * fps)): t for t in a.times}
        got = {}
        for i, fr in enumerate(c.decode(video=0)):
            if i in want:
                got[i] = fr.to_image()
            if i > max(want):
                break
    pose = None
    if a.pose:
        z = np.load(RUNS / f"{a.tag}_pose.npz")
        pose = (z["t"], z["pose"])
    tiles = []
    for i in sorted(got):
        im = got[i].convert("RGB")
        if pose is not None:
            k = int(np.argmin(np.abs(pose[0] - i / fps)))
            p = pose[1][k]
            d = ImageDraw.Draw(im)
            W, H = im.size
            for u, v in EDGES:
                if p[u, 3] > 0.5 and p[v, 3] > 0.5:
                    d.line([(p[u, 0] * W, p[u, 1] * H), (p[v, 0] * W, p[v, 1] * H)], fill=(0, 200, 255), width=2)
            for j in (15, 16):
                col = (0, 255, 0) if p[j, 3] > 0.5 else (255, 0, 0)
                x, y = p[j, 0] * W, p[j, 1] * H
                d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=col, width=2)
        if a.scale != 1:
            im = im.resize((int(im.width * a.scale), int(im.height * a.scale)))
        tiles.append((f"{want[i]:.2f}s", im))
    w, h = tiles[0][1].size
    sheet = Image.new("RGB", (w * len(tiles), h + 16), "white")
    d = ImageDraw.Draw(sheet)
    for k, (lab, im) in enumerate(tiles):
        sheet.paste(im, (k * w, 16))
        d.text((k * w + 3, 2), lab, fill="black")
    (RUNS / "frames").mkdir(exist_ok=True)
    out = RUNS / "frames" / f"{a.out or a.tag + '_at'}.png"
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main()
