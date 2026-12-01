"""Numerical checks for the identity layer. Run in Scope's environment (WSL):

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/check_identity.py

1. rope_shift_frames == Wan's causal RoPE applied at the shifted start frame
2. attention split into two key sets + LSE recombination == attention over all keys (validates SageAttention's LSE)
3. pipeline equivalence: stock vs stock (determinism) and stock vs hooked no-op, same seed
4. anchors (prefill + follow positions), ACG and DVA exercised on a few chunks, with chunk timings
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "bench"))
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

import scope_bench as sb  # noqa: E402
from rtg_character import identity as idm  # noqa: E402
from rtg_character.drift import ArcFaceDriftMonitor  # noqa: E402
from rtg_character.embedding_bank import install_embedding_bank, merge_builtin_lora  # noqa: E402


def check_rope() -> None:
    from scope.core.pipelines.longlive.modules.causal_model import causal_rope_apply
    from scope.core.pipelines.longlive.modules.model import rope_params

    d, n, f, h, w = 128, 12, 3, 36, 20
    L = h * w
    freqs = torch.cat(
        [rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))], dim=1
    ).cuda()
    grid = torch.tensor([[f, h, w]])
    k = torch.randn(1, f * L, n, d, device="cuda") * 3
    a0 = causal_rope_apply(k, grid, freqs, start_frame=0).bfloat16()
    for p in (5, 123, 700):
        ref = causal_rope_apply(k, grid, freqs, start_frame=p).bfloat16()
        err = (idm.rope_shift_frames(a0, p, L).float() - ref.float()).abs().max().item()
        print(f"[rope] shift {p:4d}: max abs err {err:.4f}  (|k| max {ref.abs().max().item():.1f})")
    ref = causal_rope_apply(k, grid, freqs, start_frame=10).bfloat16()
    err = (idm.rope_shift_frames(a0, [10, 10, 10], L).float() - ref.float()).abs().max().item()
    print(f"[rope] per-frame shifts: max abs err {err:.4f}")
    a50 = causal_rope_apply(k, grid, freqs, start_frame=50).bfloat16()
    err = (idm.rope_shift_frames(a50, -50, L).float() - a0.float()).abs().max().item()
    print(f"[rope] negative shift: max abs err {err:.4f}")


def check_lse() -> None:
    from scope.core.pipelines.wan2_1.modules.attention import attention

    torch.manual_seed(0)
    B, Lq, H, D = 1, 2160, 12, 128
    mk = lambda n, s=1.0: (torch.randn(B, n, H, D, device="cuda") * s).bfloat16()  # noqa: E731
    q, kA, vA, kG, vG = mk(Lq, 1.5), mk(720, 1.5), mk(720), mk(8640, 1.5), mk(8640)
    K, V = torch.cat([kA, kG], 1), torch.cat([vA, vG], 1)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2).float(), K.transpose(1, 2).float(), V.transpose(1, 2).float()
    ).transpose(1, 2)
    full = attention(q, K, V).float()
    zA, lA = idm._attn_lse(q, kA, vA)
    zG, lG = idm._attn_lse(q, kG, vG)
    m = torch.sigmoid(lA - lG).transpose(1, 2).unsqueeze(-1)
    zP = zG.float() + m * (zA.float() - zG.float())
    s = (q.float().transpose(1, 2) @ kA.float().transpose(1, 2).transpose(-1, -2)) / math.sqrt(D)
    lse_ref = torch.logsumexp(s, dim=-1)
    scale = ref.abs().mean().item()
    print(f"[lse] stock sage vs fp32 ref: max {(full - ref).abs().max().item():.4f}  mean-rel "
          f"{(full - ref).abs().mean().item() / scale:.4f}")
    print(f"[lse] split+LSE vs fp32 ref:  max {(zP - ref).abs().max().item():.4f}  mean-rel "
          f"{(zP - ref).abs().mean().item() / scale:.4f}")
    print(f"[lse] lse vs logsumexp: max abs err {(lA - lse_ref).abs().max().item():.4f}; "
          f"anchor share m mean {m.mean().item():.4f} (expect ~720/9360={720 / 9360:.4f})")


def run_chunks(pipe, prompt, ff, n, ident=None):
    outs, times = [], []
    for i in range(n):
        kw = {"prompts": [{"text": prompt, "weight": 100}], "init_cache": i == 0}
        if i == 0:
            kw.update(sb.first_frame_kwargs(ff))
            if ident is not None:
                ident.on_reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = pipe(**kw)["video"]
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        if ident is not None:
            row = ident.after_chunk(out)
            if ident.cfg.dva or ident.cfg.acg:
                print(f"    chunk {i}: {row}")
        outs.append(out.float().cpu())
    return outs, times


def diff(a, b) -> str:
    m = max((x - y).abs().max().item() for x, y in zip(a, b))
    mean = sum((x - y).abs().mean().item() for x, y in zip(a, b)) / len(a)
    return f"max {m:.4f} mean {mean:.5f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--skip-pipeline", action="store_true")
    ap.add_argument("--equiv-only", action="store_true", help="stop after the stock-vs-hooked equivalence checks")
    a = ap.parse_args()
    check_rope()
    check_lse()
    if a.skip_pipeline:
        return

    prompts, ref = sb.character_prompts("mara", ["stands relaxed and looks at the camera, breathing gently"])
    args = argparse.Namespace(height=576, width=320, vae="lighttae", seed=42, first_frame=str(ref), vace=True,
                              quant="none", lora=None, lora_scale=1.0, pipeline="longlive")
    pipe, load_s, _ = sb.build_pipeline(args)
    merge_builtin_lora(pipe)
    bank = install_embedding_bank(pipe, prompts)
    print(f"[pipe] loaded in {load_s:.1f}s")
    n = a.chunks
    A, tA = run_chunks(pipe, prompts[0], ref, n)
    B, tB = run_chunks(pipe, prompts[0], ref, n)
    print(f"[equiv] stock vs stock:        {diff(A, B)}")
    root = PROJECT / "characters" / "mara"
    emb = bank.embeds(prompts[0])

    def layer(preset, monitor=None, **over):
        cfg = idm.IdentityConfig.build(preset, over)
        return idm.IdentityLayer(pipe, cfg, root, emb, 320, 576, monitor)

    C, tC = run_chunks(pipe, prompts[0], ref, n, layer("hooked_noop"))
    print(f"[equiv] stock vs hooked no-op: {diff(A, C)}  (fast_rope rounds differently: expected small)")
    # every other hooked-path speed-up must be exact: index mirror, lean K/V, the per-layer cache write
    C2, _ = run_chunks(pipe, prompts[0], ref, n, layer("hooked_noop", fast_rope=False))
    print(f"[equiv] stock vs hooked no-op, fast_rope off: {diff(A, C2)}  (must be 0)")
    D, tD = run_chunks(pipe, prompts[0], ref, n, layer("stock"))
    print(f"[equiv] stock vs disabled:     {diff(A, D)}")
    if a.equiv_only:
        return

    def ms(t):
        return f"{1000 * sum(t[2:]) / max(1, len(t) - 2):.0f} ms/chunk (steady)"

    print(f"[time] stock {ms(tA)} | hooked no-op {ms(tC)}")
    for preset in ("sink_follow", "anchor1_abs", "anchor1_follow", "anchor4_follow", "anchor1_acg"):
        t0 = time.time()
        L = layer(preset)
        setup = time.time() - t0
        E, tE = run_chunks(pipe, prompts[0], ref, n, L)
        print(f"[run] {preset:15s} setup {setup:4.1f}s  {ms(tE)}  vs stock {diff(A, E)}  anchors={L.summary()['anchor_mib']} MiB")
    mon = ArcFaceDriftMonitor(root / "ref_face.npy")
    print(f"[drift] monitor ready={mon.wait_ready()}")
    L = layer("anchor1_dva_acg", mon, dva_tbase=2, dva_alpha=10.0)
    E, tE = run_chunks(pipe, prompts[0], ref, max(n, 10), L)
    time.sleep(1.0)
    print(f"[run] anchor1_dva_acg {ms(tE)}  monitor {mon.stats()}")
    mon.close()


if __name__ == "__main__":
    main()
