"""Layer-streamed encode (rtg_character.streaming_encoder): speed, VRAM and agreement with the full-GPU encode.

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/stream_encode_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import psutil
import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))


def main() -> None:
    from rtg_character.streaming_encoder import StreamingT5
    from scope.core.pipelines.wan2_1.components import WanTextEncoderWrapper
    from scope.server.models_config import get_model_file_path, get_models_dir

    te = WanTextEncoderWrapper(
        model_name="Wan2.1-T2V-1.3B",
        model_dir=str(get_models_dir()),
        text_encoder_path=str(get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")),
        tokenizer_path=str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")),
    )
    texts = [f"A realistic video of a woman with copper-auburn hair, wearing a red jacket, holds up {i} fingers, "
             f"standing in a sunny park, waist-up shot, static camera." for i in range(2, 6)]
    t0 = time.perf_counter()
    st = StreamingT5(te)
    print(f"[stream] pin + setup {time.perf_counter() - t0:.1f}s; rss {psutil.Process().memory_info().rss / 2**30:.2f} GiB", flush=True)
    outs = []
    for t in texts:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = st([t])["prompt_embeds"].float().cpu()
        outs.append(out)
        print(f"[stream] encode {st.last_s:.3f}s  extra VRAM peak {(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB  "
              f"rss {psutil.Process().memory_info().rss / 2**30:.2f} GiB", flush=True)
    # reference: whole encoder on the GPU (the old path)
    for blk_params in st._pinned.values():
        for p, cpu in blk_params:
            p.data = cpu
    te.to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = te(text_prompts=[texts[-1]])["prompt_embeds"].float().cpu()
    n = int((ref[0].abs().sum(-1) > 0).sum())
    cos = torch.nn.functional.cosine_similarity(outs[-1][0, :n], ref[0, :n], dim=-1)
    print(f"[cmp] {n} tokens: per-token cosine min {cos.min().item():.5f} mean {cos.mean().item():.5f}; "
          f"max abs diff {(outs[-1] - ref).abs().max().item():.4f}", flush=True)


if __name__ == "__main__":
    main()
