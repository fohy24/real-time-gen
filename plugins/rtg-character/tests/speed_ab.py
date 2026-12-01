"""Back-to-back speed A/B of identity presets in ONE process, interleaved in rounds, so every preset sees the
same desktop GPU load (Wallpaper Engine, video playback etc. move single runs by ~±1 fps).

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/speed_ab.py
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "bench"))
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

import scope_bench as sb  # noqa: E402
from rtg_character import identity as idm  # noqa: E402
from rtg_character.embedding_bank import install_embedding_bank, merge_builtin_lora  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", default="stock,sink_follow,sink_acg,sink_acg_cache")
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()

    prompts, ref = sb.character_prompts("mara", ["stands relaxed and looks at the camera, breathing gently"])
    args = argparse.Namespace(height=576, width=320, vae="lighttae", seed=42, first_frame=str(ref), vace=True,
                              quant="none", lora=None, lora_scale=1.0, pipeline="longlive")
    pipe, _, _ = sb.build_pipeline(args)
    merge_builtin_lora(pipe)
    bank = install_embedding_bank(pipe, prompts)
    root = PROJECT / "characters" / "mara"
    emb = bank.embeds(prompts[0])
    times: dict[str, list[float]] = {p: [] for p in a.presets.split(",")}
    last_out: dict[str, torch.Tensor] = {}

    def build(spec: str):
        # "preset:key=value:key=value" -> IdentityConfig
        name, *over = spec.split(":")
        return idm.IdentityConfig.build(name, over)

    for r in range(a.rounds):
        for preset in times:
            layer = idm.IdentityLayer(pipe, build(preset), root, emb, 320, 576)
            for i in range(a.chunks):
                kw = {"prompts": [{"text": prompts[0], "weight": 100}], "init_cache": i == 0}
                if i == 0:
                    kw.update(sb.first_frame_kwargs(ref))
                    layer.on_reset()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = pipe(**kw)["video"]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                layer.after_chunk(out)
                if i >= 4:  # steady state; ACG/anchors are active from chunk 3 on
                    times[preset].append(dt)
                if r == 0 and i == a.chunks - 1:
                    last_out[preset] = out.float().cpu()
            print(f"[round {r}] {preset:16s} {1000 * statistics.median(times[preset][-(a.chunks - 4):]):6.0f} ms/chunk",
                  flush=True)
    first = next(iter(times))
    base = statistics.median(times[first])
    print("| preset | median ms/chunk | fps (12 frames) | vs first | last-chunk diff vs first (mean / max) |")
    print("|---|---|---|---|---|")
    for p, ts in times.items():
        m = statistics.median(ts)
        d = (last_out[p] - last_out[first]).abs()
        print(f"| {p} | {1000 * m:.0f} | {12 / m:.1f} | {m / base:.2f}x | {d.mean().item():.4f} / {d.max().item():.3f} |")


if __name__ == "__main__":
    main()
