"""Check that attention kernels actually execute on this GPU (not just import).

Run inside Scope's env:  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/bench/kernel_check.py
"""

import time

import torch

B, H, L, D = 1, 12, 4096, 128  # roughly one Wan-1.3B attention call at ~360p
q, k, v = (torch.randn(B, L, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))


def bench(name, fn, iters=20):
    try:
        out = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1000
        print(f"{name:14s} ok   {ms:7.3f} ms   out={tuple(out.shape)}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:14s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:160]}")


def sdpa():
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


def flash():
    from flash_attn import flash_attn_func

    return flash_attn_func(q, k, v)


def sage():
    from sageattention import sageattn

    return sageattn(q, k, v, tensor_layout="NHD")


print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
bench("torch sdpa", sdpa)
bench("flash-attn 2", flash)
bench("sageattention", sage)
