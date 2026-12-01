"""In-process speed A/B for the Phase 3 VRAM changes that could touch steady speed: the RoPE table cap (16 vs
the earlier 128) and an allocator flush (`empty_cache`) before the round. Rounds are interleaved, so both arms
see the same desktop GPU load (a playing video or an animated wallpaper moves single runs by 15-35%).

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/regress_ab.py
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=10)
    ap.add_argument("--flush", action="store_true",
                    help="empty_cache before each round of the current arm (the plugin does it once, at load)")
    a = ap.parse_args()

    from rtg_character import identity as idm
    from rtg_character.pipeline import RTGCharacterConfig, RTGCharacterPipeline

    params = {n: f.default for n, f in RTGCharacterConfig.model_fields.items() if f.default is not None}
    params.update({"height": 576, "width": 320, "warmup": False})
    pipe = RTGCharacterPipeline(**params)
    prompts = [{"text": "stands relaxed and looks at the camera", "weight": 100.0}]

    def chunk() -> float:
        torch.cuda.synchronize()
        t = time.perf_counter()
        pipe(prompts=prompts, input_mode="text", manage_cache=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t

    for _ in range(8):  # cold start, director's first action and return to neutral
        chunk()
    arms = {"current (cap 16)" + (" + flush" if a.flush else ""): (16, a.flush), "earlier (cap 128)": (128, False)}
    times: dict[str, list[float]] = {k: [] for k in arms}
    for r in range(a.rounds):
        for name, (cap, flush) in arms.items():
            idm.ROPE_TABLE_CAP = cap
            if flush:
                torch.cuda.empty_cache()
            ts = [chunk() for _ in range(a.chunks)][2:]
            times[name] += ts
            print(f"[ab-round {r}] {name:30s} {1000 * statistics.median(ts):5.0f} ms/chunk", flush=True)
    for name, ts in times.items():
        m = statistics.median(ts)
        print(f"[ab] {name:30s} median {1000 * m:5.0f} ms ({12 / m:.1f} fps) over {len(ts)} chunks", flush=True)


if __name__ == "__main__":
    main()
