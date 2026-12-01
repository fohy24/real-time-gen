"""Clothing and scene changes: does the new look take, how fast, and does it hold (or drift)?

  ~/src/rtg-pose/.venv/bin/python -I bench/look_track.py <tag> [<tag> ...] [--plot]
  -> prints the torso and background colour around every clothing / scene send; with --plot
     bench/runs/frames/<tag>_look.png

Per frame (needs <tag>_pose.npz for the shoulders):
  torso       median colour of the chest: between the shoulders (inset 15%), from the shoulder line down 1.1 S,
              as hue (degrees), saturation and value. Hands in front of the chest shift it a little.
  background  mean colour of the two upper corners (outside the head and shoulders)
Per change: the colour just before the send, then 3, 6, 10 s after and at the next send; `took` = the colour moved
by more than 25 (RGB distance, 0-441) by 6 s; `drift` = RGB distance between +6 s and the next send.
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import av
import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"


def track(tag: str):
    z = np.load(RUNS / f"{tag}_pose.npz")
    pose, pt = z["pose"], z["t"]
    torso, sides, bg, ts = [], [], [], []
    with av.open(str(RUNS / f"{tag}.mp4")) as c:
        fps = float(c.streams.video[0].average_rate or 16)
        stride = int(z["stride"]) if "stride" in z else 1
        times = None
        tf = RUNS / f"{tag}_e2e_frames.json"
        if tf.exists():
            times = json.loads(tf.read_text())
        for i, fr in enumerate(c.decode(video=0)):
            t = times[i] if times is not None and i < len(times) else i / fps
            if stride > 1 and (i % stride) != stride - 1:
                continue
            k = int(np.argmin(np.abs(pt - t)))
            img = fr.to_ndarray(format="rgb24").astype(np.float32)
            H, W = img.shape[:2]
            p = pose[k]
            ls, rs = p[11, :2] * [W, H], p[12, :2] * [W, H]
            S = float(np.linalg.norm(ls - rs)) or W / 3
            x0, x1 = sorted((ls[0], rs[0]))
            inset = 0.15 * (x1 - x0)
            y0 = int(max(0, min(ls[1], rs[1]) + 0.1 * S))
            y1 = int(min(H, y0 + 1.1 * S))
            xa, xb = int(max(0, x0 + inset)), int(min(W, x1 - inset))
            patch = img[y0:y1, xa:xb].reshape(-1, 3) if (y1 > y0 and xb > xa) else img[H // 2:, W // 4: 3 * W // 4].reshape(-1, 3)
            torso.append(np.median(patch, axis=0))
            # the outer quarters of the torso: an open jacket shows there while the centre keeps the sweater
            q = 0.25 * (x1 - x0)
            l_ = img[y0:y1, int(max(0, x0)):int(max(1, x0 + q))].reshape(-1, 3)
            r_ = img[y0:y1, int(min(W - 1, x1 - q)):int(min(W, x1))].reshape(-1, 3)
            sides.append((np.median(l_, axis=0) + np.median(r_, axis=0)) / 2 if len(l_) and len(r_) else torso[-1])
            cw, ch = int(0.15 * W), int(0.30 * H)
            corners = np.concatenate([img[:ch, :cw].reshape(-1, 3), img[:ch, W - cw:].reshape(-1, 3)])
            bg.append(corners.mean(axis=0))
            ts.append(t)
    return np.asarray(ts), np.asarray(torso), np.asarray(sides), np.asarray(bg)


def hsv(rgb) -> tuple[float, float, float]:
    h, s, v = colorsys.rgb_to_hsv(*(float(x) / 255.0 for x in rgb))
    return round(h * 360), round(s, 2), round(v, 2)


def sends(tag: str) -> list[tuple[float, str, str]]:
    """(time, text, kind) of clothing/scene sends, from the director log (headless runs)."""
    dj = RUNS / f"{tag}_director.json"
    rows = [r for r in __import__("csv").DictReader((RUNS / f"{tag}.csv").open())]
    starts, pos = [], 0
    for r in rows:
        starts.append(pos / 16)
        pos += int(r["frames"])
    log = json.loads(dj.read_text())["log"]
    out = []
    for e in log:
        out.append((starts[e["chunk"]] if e["chunk"] < len(starts) else pos / 16, e["sent"], e["kind"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    for tag in a.tags:
        t, torso, sides, bg = track(tag)
        ev = sends(tag)

        def at(arr, when):
            m = (t >= when - 0.25) & (t < when + 0.25)
            return arr[m].mean(axis=0) if m.any() else arr[np.argmin(np.abs(t - when))]

        print(f"=== {tag}")
        for k, (t0, text, kind) in enumerate(ev):
            if kind not in ("outfit", "scene"):
                continue
            t_next = ev[k + 1][0] if k + 1 < len(ev) else t[-1]
            regions = {"centre": torso, "sides": sides} if kind == "outfit" else {"background": bg}
            for name, arr in regions.items():
                before = at(arr, t0 - 0.5)
                pts = {f"+{d}s": at(arr, t0 + d) for d in (3, 6, 10) if t0 + d < t_next}
                end = at(arr, t_next - 0.5)
                settled = at(arr, min(t0 + 6, t_next - 0.5))
                took = float(np.linalg.norm(settled - before))
                drift = float(np.linalg.norm(end - settled))
                desc = "  ".join(f"{k2} {hsv(v)}" for k2, v in pts.items())
                print(f"  {t0:6.2f}s {kind:6s} {name:10s} {text[:28]!r}: before {hsv(before)}  {desc}  end {hsv(end)}  "
                      f"moved {took:.0f} ({'took' if took > 25 else 'no change'}), drift after +6 s {drift:.0f}")
        if a.plot:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(2, 1, figsize=(12, 4), sharex=True)
            ax[0].imshow(np.clip(torso[None] / 255, 0, 1), aspect="auto", extent=[t[0], t[-1], 0, 1])
            ax[0].set_ylabel("torso")
            ax[1].imshow(np.clip(bg[None] / 255, 0, 1), aspect="auto", extent=[t[0], t[-1], 0, 1])
            ax[1].set_ylabel("background")
            for t0, text, kind in ev:
                for x in ax:
                    x.axvline(t0, color="k", lw=0.8)
                ax[0].text(t0, 1.02, text[:22], fontsize=7, transform=ax[0].get_xaxis_transform())
            fig.tight_layout()
            fig.savefig(RUNS / "frames" / f"{tag}_look.png", dpi=80)
            plt.close(fig)


if __name__ == "__main__":
    main()
