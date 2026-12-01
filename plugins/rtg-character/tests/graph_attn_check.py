"""CUDA-graph safety and speed of the attention kernels at the DiT's shapes (Phase 5 latency, step 1).

SageAttention #392 reports that its sm_120 kernel gives silently wrong output when captured in a CUDA graph and
replayed with new inputs. This captures each candidate kernel once, replays it after copying NEW inputs into the
static buffers, and compares with eager on those inputs. It also times eager vs replay, and how far each kernel's
output and log-sum-exp are from flash-attn 2 (the numerics a kernel switch would change).

Shapes (320x576, 3 latent frames per chunk, default identity preset sink_acg_cache):
  q 2160 tokens; ACG anchor set = the sink, 2160 keys; context = the local window, 6480 keys; 8640 without ACG.
  Cross-attention: 512 text keys (already flash-attn 2 in Scope).

  cd ~/src/scope && uv run --no-sync python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/graph_attn_check.py
"""

from __future__ import annotations

import json
import statistics
import sys

import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
DT = torch.bfloat16
H, D, LQ = 12, 128, 2160


def rand(lk: int, seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)
    # RMS-normed q/k in Wan have per-channel gains; a few large channels make quantisation errors visible
    gain = 1.0 + 2.0 * torch.rand(D, device=DEV, generator=g)
    q = torch.randn(1, LQ, H, D, device=DEV, generator=g) * gain
    k = torch.randn(1, lk, H, D, device=DEV, generator=g) * gain
    v = torch.randn(1, lk, H, D, device=DEV, generator=g)
    return q.to(DT), k.to(DT), v.to(DT)


# --------------------------------------------------------------------------- kernels: (q, k, v) [B, L, H, D] -> out or (out, lse)


def k_sage_dispatch(q, k, v):
    from scope.core.pipelines.wan2_1.modules.attention import attention

    return attention(q, k, v)


def k_sage_lse(q, k, v):
    from sageattention import sageattn

    out, lse = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, return_lse=True)
    return out, lse.float()


def k_fa2(q, k, v):
    from flash_attn import flash_attn_func

    return flash_attn_func(q, k, v)


def k_fa2_lse(q, k, v):
    from flash_attn import flash_attn_func

    out, lse, _ = flash_attn_func(q, k, v, return_attn_probs=True)
    return out, lse.float()


def k_sdpa(q, k, v):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def k_sdpa_flash_lse(q, k, v):
    r = torch.ops.aten._scaled_dot_product_flash_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return r[0].transpose(1, 2), r[1].float()


KERNELS = {
    "sage_dispatch": k_sage_dispatch,
    "sage_lse": k_sage_lse,
    "fa2": k_fa2,
    "fa2_lse": k_fa2_lse,
    "sdpa": k_sdpa,
    "sdpa_flash_lse": k_sdpa_flash_lse,
}


def as_tuple(r):
    return r if isinstance(r, tuple) else (r,)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def time_ms(fn, n=40) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def check(name: str, fn, lk: int) -> dict:
    res: dict = {"kernel": name, "lk": lk}
    try:
        qa, ka, va = rand(lk, 1)
        qb, kb, vb = rand(lk, 2)
        eager_a = [t.clone() for t in as_tuple(fn(qa, ka, va))]
        eager_b = [t.clone() for t in as_tuple(fn(qb, kb, vb))]
        res["deterministic"] = all(torch.equal(x, y) for x, y in zip(eager_b, as_tuple(fn(qb, kb, vb))))
        sq, sk, sv = qa.clone(), ka.clone(), va.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn(sq, sk, sv)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = as_tuple(fn(sq, sk, sv))
        # replay on the capture inputs, then on new inputs copied into the static buffers
        g.replay()
        torch.cuda.synchronize()
        res["replay_same_exact"] = all(torch.equal(o, e) for o, e in zip(static_out, eager_a))
        sq.copy_(qb), sk.copy_(kb), sv.copy_(vb)
        g.replay()
        torch.cuda.synchronize()
        res["replay_new_exact"] = all(torch.equal(o, e) for o, e in zip(static_out, eager_b))
        res["replay_new_rel_err"] = [round(rel(o, e), 6) for o, e in zip(static_out, eager_b)]
        res["replay_new_has_nan"] = any(bool(torch.isnan(o.float()).any()) for o in static_out)
        res["eager_ms"] = round(time_ms(lambda: fn(qb, kb, vb)), 3)
        res["replay_ms"] = round(time_ms(g.replay), 3)
        res["_out_b"] = eager_b
        del g
    except Exception as e:  # report and go on
        res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return res


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    results = []
    for lk in (2160, 6480, 8640):
        ref = None
        for name, fn in KERNELS.items():
            r = check(name, fn, lk)
            outs = r.pop("_out_b", None)
            if name == "fa2_lse" and outs is not None:
                ref = outs
            r["_outs"] = outs
            results.append(r)
        # numerics vs flash-attn 2 (output, and LSE where the kernel returns one)
        for r in results:
            if r["lk"] != lk:
                continue
            outs = r.pop("_outs", None)
            if ref is None or outs is None:
                continue
            r["vs_fa2_out_rel"] = round(rel(outs[0], ref[0]), 5)
            if len(outs) > 1:
                r["vs_fa2_lse_maxabs"] = round(float((outs[1] - ref[1]).abs().max()), 5)
    for r in results:
        r.pop("_outs", None)
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
