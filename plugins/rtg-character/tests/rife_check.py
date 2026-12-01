"""RIFE x2 (rtg_character/rife.py) on real stream frames: cost per 12-frame chunk, VRAM, and a strip of
generated / interpolated / generated frames (including a chunk border) for a visual check.

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/rife_check.py \
      [--video bench/runs/p3i_shipped_quiet_s42.mp4]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(PROJECT / "bench" / "runs" / "p3i_shipped_quiet_s42.mp4"))
    ap.add_argument("--start", type=int, default=160, help="first frame (pick a stretch with motion)")
    a = ap.parse_args()

    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    from rtg_character.rife import load_interpolator

    reader = imageio.get_reader(a.video)
    frames = [reader.get_data(i) for i in range(a.start, a.start + 36)]  # three 12-frame "chunks"
    x = torch.from_numpy(np.stack(frames)).cuda().float() / 255.0  # [36, H, W, C]
    interp = load_interpolator("cuda")
    assert interp is not None, "RIFE weights missing"

    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    outs = [interp(x[i : i + 12]) for i in (0, 12, 24)]  # stream order: borders interpolated from the previous chunk
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - base) / 2**20
    times = []
    for _ in range(20):
        torch.cuda.synchronize()
        t = time.perf_counter()
        interp(x[12:24])
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    print(f"[rife] 12 -> 24 frames per chunk: median {1000 * statistics.median(times):.1f} ms "
          f"(p95 {1000 * sorted(times)[18]:.1f}); extra VRAM peak {peak_mib:.0f} MiB", flush=True)
    # output of chunk 2 = [mid(f11 of chunk 1, f0), f0, mid(f0, f1), f1, ...]: show the border and a few pairs
    o = outs[1]
    picks = [("chunk1 last", x[11]), ("RIFE border", o[0]), ("chunk2 f0", o[1]), ("RIFE", o[2]), ("chunk2 f1", o[3]),
             ("RIFE", o[4]), ("chunk2 f2", o[5])]
    tiles = [(lab, Image.fromarray((t.clamp(0, 1) * 255).byte().cpu().numpy())) for lab, t in picks]
    w, h = tiles[0][1].size
    sheet = Image.new("RGB", (w * len(tiles), h + 18), "white")
    d = ImageDraw.Draw(sheet)
    for k, (lab, im) in enumerate(tiles):
        sheet.paste(im, (k * w, 18))
        d.text((k * w + 4, 3), lab, fill="black")
    out = PROJECT / "bench" / "runs" / "frames" / "rife_border_check.png"
    sheet.save(out)
    # how far is each RIFE frame from the average of its neighbours, vs the neighbours from each other
    mids, lefts, rights = o[0::2], torch.cat([x[11:12], o[1::2][:-1]]), o[1::2]
    d_mid = (mids - (lefts + rights) / 2).abs().mean().item()
    d_pair = (rights - lefts).abs().mean().item()
    print(f"[rife] mean |mid - avg(neighbours)| {d_mid:.4f} vs |neighbour difference| {d_pair:.4f}; strip {out}",
          flush=True)


if __name__ == "__main__":
    main()
