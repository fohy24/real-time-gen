"""Can the UMT5-XXL text encoder run on the CPU fast enough for asynchronous prompt changes?
Times a CPU encode (autocast bf16) and compares it with the GPU embedding.

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/cpu_encode_check.py
"""

from __future__ import annotations

import time

import torch


def main() -> None:
    from scope.core.pipelines.wan2_1.components import WanTextEncoderWrapper
    from scope.server.models_config import get_model_file_path, get_models_dir

    te = WanTextEncoderWrapper(
        model_name="Wan2.1-T2V-1.3B",
        model_dir=str(get_models_dir()),
        text_encoder_path=str(get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")),
        tokenizer_path=str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")),
    )
    text = ("A realistic video of a woman in her late 20s with shoulder-length wavy copper-auburn hair, prominent "
            "freckles, bright green eyes, wearing a red leather jacket, waves at the camera with her right hand and "
            "smiles, standing in front of a plain light-grey studio backdrop, soft even light, waist-up shot, static camera.")
    print("threads", torch.get_num_threads(), flush=True)
    for threads in (8, 12):
        torch.set_num_threads(threads)
        for i in range(2):
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                cpu = te(text_prompts=[text])["prompt_embeds"].float()
            print(f"[cpu] threads={threads} run {i}: {time.perf_counter() - t0:.2f} s, shape {tuple(cpu.shape)}", flush=True)
    te.to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        gpu = te(text_prompts=[text])["prompt_embeds"].float().cpu()
    cos = torch.nn.functional.cosine_similarity(cpu.flatten(1), gpu.flatten(1)).item()
    tok = torch.nn.functional.cosine_similarity(cpu[0], gpu[0], dim=-1)
    print(f"[cmp] whole-embedding cosine {cos:.5f}; per-token min {tok.min().item():.4f} median {tok.median().item():.5f}; "
          f"max abs diff {(cpu - gpu).abs().max().item():.4f}", flush=True)


if __name__ == "__main__":
    main()
