"""Mid-point frame of each action in a session run, tiled into one labelled strip per run.

  python bench/action_strips.py <tag> [<tag> ...] [--actions wave,laugh,arms_crossed,clap,drink] [--loops 2]
  -> bench/runs/frames/<tag>_actions.png

Uses <tag>.csv (bench: per-chunk frame count + action) to find each action's chunks, takes the middle
frame of the middle chunk, and labels it "<action> @<seconds>s". Runs in the identity-harness venv
(PyAV + Pillow), or anywhere with those installed.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
DEFAULT = "wave,laugh,look_left,arms_crossed,clap,shrug,drink"


def segments(tag: str):
    """[(action, first_chunk, last_chunk)] in order, plus the start frame index of every chunk."""
    rows = list(csv.DictReader((RUNS / f"{tag}.csv").open()))
    starts, pos = [], 0
    for r in rows:
        starts.append(pos)
        pos += int(r["frames"])
    segs = []
    for i, r in enumerate(rows):
        a = r.get("action") or ""
        if segs and segs[-1][0] == a and segs[-1][2] == i - 1:
            segs[-1][2] = i
        else:
            segs.append([a, i, i])
    return segs, starts, rows


def main() -> None:
    args = sys.argv[1:]
    actions = DEFAULT.split(",")
    loops = 2
    if "--actions" in args:
        i = args.index("--actions")
        actions = args[i + 1].split(",")
        del args[i : i + 2]
    if "--loops" in args:
        i = args.index("--loops")
        loops = int(args[i + 1])
        del args[i : i + 2]
    last = "--last" in args  # the last occurrence of each action instead of the first `loops`
    if last:
        args.remove("--last")

    import av
    from PIL import Image, ImageDraw

    (RUNS / "frames").mkdir(exist_ok=True)
    for tag in args:
        segs, starts, rows = segments(tag)
        picks = []  # (label, frame index)
        seen = {}
        lastseg = {}
        for a, c0, c1 in segs:
            if a not in actions:
                continue
            lastseg[a] = (c0, c1)
            seen[a] = seen.get(a, 0) + 1
            if last or seen[a] > loops:
                continue
            mid = (c0 + c1) // 2
            idx = starts[mid] + int(rows[mid]["frames"]) // 2
            picks.append((f"{a} @{idx / 16:.0f}s", idx))
        if last:
            for a in actions:
                if a in lastseg and lastseg[a][1] - lastseg[a][0] >= 2:  # skip a cut-off final segment
                    c0, c1 = lastseg[a]
                    mid = (c0 + c1) // 2
                    idx = starts[mid] + int(rows[mid]["frames"]) // 2
                    picks.append((f"{a} @{idx / 16:.0f}s", idx))
        want = {idx for _, idx in picks}
        frames = {}
        with av.open(str(RUNS / f"{tag}.mp4")) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in want:
                    frames[i] = fr.to_image()
                if i > max(want, default=-1):
                    break
        tiles = [(lab, frames[idx]) for lab, idx in picks if idx in frames]
        if not tiles:
            continue
        w, h = tiles[0][1].size
        sheet = Image.new("RGB", (w * len(tiles), h + 18), "white")
        d = ImageDraw.Draw(sheet)
        for k, (lab, im) in enumerate(tiles):
            sheet.paste(im, (k * w, 18))
            d.text((k * w + 4, 3), lab, fill="black")
        out = RUNS / "frames" / f"{tag}_actions.png"
        sheet.save(out)
        print(out)


if __name__ == "__main__":
    main()
