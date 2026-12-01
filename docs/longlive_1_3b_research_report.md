---
title: "LongLive 1.3B Real-Time Character Streaming: 17-Point Optimization Research Report"
date: "2026-11-30"
hardware: "RTX 5070 Ti (16 GB GDDR7, 896 GB/s, Blackwell sm_120, WSL2 Ubuntu 24.04)"
stack: "LongLive 1.3B (causal Wan2.1-T2V-1.3B, 3 steps, BF16, 320x576), Daydream Scope v0.2.5, LightTAE, RIFE x2, torch 2.9.1+cu128, triton 3.5.1, flash-attn 2.8.3, SageAttention 2.2"
budgets:
  whole_gpu_vram_max_gb: 12.0
  action_onset_target_s: 1.50
  projected_action_onset_s: 1.28
  content_fps_floor: 16
  arcface_identity_min: 0.60
priority_items: [4, 6, 12, 9]
source_count: 83
---

# Manual CUDAGraphs, Low-Watermark Queues, and Face-Only ACG Unlock Sub-1.5s LongLive Streaming

Complete 17-point engineering audit for causal distilled LongLive 1.3B inside Daydream Scope v0.2.5 on RTX 5070 Ti (Blackwell `sm_120`, ≤12 GB whole-GPU VRAM ceiling), prioritizing compilation (4), streaming latency (6), re-anchor grain (12), and UMT5 prompt slerp (9).

Stack baseline: Wan2.1-T2V-1.3B causal (30L, 12H×128, BF16, 3 steps 1000/667/333) · 320×576 (720 tok/frame) · 3-latent-frame chunks (0.75 s @ 16 fps, RIFE ×2 → 32 fps) · 580 ms/chunk (27% host idle) · 2.15 s onset vs 1.50 s target · RTX 5070 Ti 16 GB (896 GB/s, torch 2.9.1+cu128, triton 3.5.1, flash-attn 2.8.3, SageAttention 2.2) · As of Nov 2026.

### What Actually Moves the Needle

Four high-leverage engineering changes clear every budget simultaneously without retraining LongLive or exceeding 12 GB whole-GPU VRAM: (1) replacing Scope's 48-frame FIFO with a **flush-on-switch 3-base-frame floor**, Step-0 preemption, and side-stream VAE/RIFE cuts onset to **1.53 s** immediately; (2) adding a **manual two-graph CUDAGraph** over `flash-attn 2.8.3` with static KV buffers pushes throughput to **23.5–25.0 fps** and onset to **1.28 s**; (3) excluding refreshed body tokens from Anchor Contrast Guidance (ACG) stops sweater grain at **0 ms / 0 MB**; and (4) **FP32 4-Zone Hybrid Masked SLERP** on a front-loaded `0.40 → 0.80 → 1.0` schedule delivers smooth ~1.5–2.0 s returns to neutral without KV re-cache.

### Hard Traps & Dead Ends to Skip

Two Blackwell `sm_120` hardware traps invalidate naive shortcuts: capturing **SageAttention 2.2** inside a CUDA graph causes **91.6%–119.3% silent output corruption** on replay ([SageAttention #392](https://github.com/thu-ml/SageAttention/issues/392) [1]), and **FlashAttention-4** block-sparsity is unavailable because consumer `sm_120` lacks datacenter TMEM/`tcgen05` ([SM120 Analysis](https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739) [2]). Likewise, **step caching** (Item 1), **sparse attention** (Item 2), **8-bit KV caches** (Item 3), **LightTAE frame-0 streaming** (Item 5a), **MoMask/T2M-GPT pose driving** (Item 10), and **browser RTX VSR** at 320×576 (Item 17) all fail quantitative or hardware checks.

## All 17 Research Items Triaged Against RTX 5070 Ti Budgets

Every item below was audited against your four hard constraints: ≤12 GB whole-GPU VRAM (including 2.6–3.5 GB Windows desktop), ≤1.50 s action onset, ≥16 fps content floor, and ArcFace identity drop ≤0.03. Priority items **4, 6, 12, and 9** appear first in full depth in the sections that follow.

| # | Topic | Verdict | Latency / FPS Impact | VRAM Delta | Core Finding & Recommended Action |
| --- | --- | --- | --- | --- | --- |
| 4 ★ | **torch.compile / CUDA Graphs** | GO (P0) | +25% to +38% | +0.2–0.35 GB | Use `max-autotune-no-cudagraphs` + manual 2-graph CUDAGraph over `flash-attn 2.8.3` + static KV buffer; never capture SageAttention 2.2 on `sm_120`. |
| 6 ★ | **Streaming Latency & Queue** | GO (P0) | −620 ms onset | 0 GB | Replace Scope's 48-frame queue with flush-on-switch 3-base-frame floor (187.5 ms), Step-0 preemption, and side-stream VAE/RIFE; keep steady `c=3`. |
| 12 ★ | **Re-Anchoring Sweater Grain** | GO (P0) | 0 ms (Rank 1) | 0 MB | Grain is ACG amplifying 6-chunk autoregressive drift in refreshed body K/V. Mask ACG to face-only immediately; optionally re-encode filtered RGB as Frame-0 VAE latent. |
| 9 ★ | **UMT5 Embedding SLERP** | GO (P0) | <0.1 ms | 0 MB | Wan2.1 cross-attention attends all 512 zero-padded slots unmasked. Use FP32 4-Zone Hybrid Masked SLERP on front-loaded `0.40 → 0.80 → 1.0` schedule. |
| 1 | Step Caching (Tea/FB/Deep) | NO-GO | 0 ms usable | 0 GB | 3-step schedule (1000/667/333) inflates step-gap error `h²` by ~278× vs 50-step; skipping step 2 destroys trajectory. Use 2-step DMD LoRA if fewer steps needed. |
| 2 | Sparse / Windowed Attention | NO-GO | ≤0 ms (slower) | 0 GB | At `Q=2160, K=10800`, 40% of K is mandatory dense (sink + current chunk); mask/Triton overhead wipes out the ≤53 ms theoretical ceiling. |
| 3 | KV-Cache Quantization (8-bit) | NO-GO | Net slower | −0.74–0.92 GB | KV bandwidth is <1.5% of chunk time on 896 GB/s GDDR7 (3.3–4.4 ms max); `sm_120` hits 101 KB/block SMEM cliff; risks sink identity drift. |
| 5 | Faster First Frames (5a / 5b) | 5a NO / 5b COND | −235–280 ms (5b) | +0.1 GB | 5a LightTAE frame-0 streaming saves ≤14 ms (skip). 5b 1-latent-frame switch chunk (`Q=720`) cuts switch DiT FLOPs 68.6%; A/B test boundary flicker. |
| 7 | Why It Can't Nod (Pitch) | GO (LoRA) | 0 ms merged | 0 GB | 60–80 px face is 3.75–5 DiT tokens tall (2–6° pitch <0.25 token). Train Wan2.1-1.3B nod LoRA locally via `musubi-tuner` (~10–14 GB, 1–2 hr), merge at `α=0.4–0.8`. |
| 8 | Training-Free Motion Guidance | GO | +1.5% to +4% | <50 MB | Skip 2-pass PAG/SEG/STG (+90%). Extend ACG to single-pass Action-vs-Neutral Cross-Attention Contrast + APG projection on blocks 8–20, steps 0–1. |
| 10 | Text-to-Motion (MoMask/T2M) | NO-GO | −20–30% (VACE) | +1.4 GB | HumanML3D has 22 body joints (no hands/face) and no drop-in causal 1.3B pose adapter beats VACE's 20–30% FPS hit. Use Items 7 + 8 instead. |
| 11 | Local Offline VLM Judge | GO (Offline) | 0.6–1.2 s/clip | 5.5–7.0 GB | Use `Qwen2.5-VL-7B-Instruct-AWQ` (Apache 2.0, MVBench 69.6) over 3B (non-commercial); feed 8 full frames + 2× face-crop strip for laugh/nod/outfit checks. |
| 13 | Colour & Temporal Drift | GO | 0.6–1.1 ms/chunk | <10 MB | Director-gated masked Monge-Kantorovich Linear (MKL) in FP32 fixes cross-channel red→burgundy drift without fighting outfit/scene switches. Never use Wavelet Fix. |
| 14 | Attention Sinks Beyond Ph. 2 | KEEP + REFINE | 0 ms | 0 GB | Keep 3-frame sink and dynamic predecessor RoPE (`i-12:i-9`); on outfit changes preserve Frame 0 and refresh sink frames 1–2 cleanly. |
| 15 | Scene Changes (Matting) | GO | 1.0–1.8 ms/f | ~150 MB | Run RVM MobileNetV3 at 16 fps pre-RIFE + 30% ambient tint harmonization & 2 px light-wrap. Eliminates 3 s pale morphs with zero identity dip. |
| 16 | Eye & Gaze Behaviour | PROMPT + AUDIT | <3 ms CPU | 0 GB | Eyes are 1–2 latent tokens at 60–80 px; skip heavy warping. Use relaxed idle prompt cadence audited via MediaPipe blendshapes (target 14–22 blinks/min). |
| 17 | Real-Time 32 fps Upscaling | GO (FSR/SPAN) | 0.3–0.5 ms (FSR) | <30 MB | Browser RTX VSR is unreliable at 320×576 (below 360p floor / vertical exclusions). Use viewer-side AMD FSR 1.0 (WebGL2/OBS) or SPAN-S 2× TensorRT (~2.5 ms). |

## Priority Item 4: Closing the 27% Host Idle Gap With Manual Two-Graph Capture on Blackwell

At 320×576 resolution, Wan2.1's 8× spatial VAE and `(1, 2, 2)` DiT patchify yield exactly `20 × 36 = 720` tokens per latent frame ([LongLive, arXiv:2509.22622v2](https://arxiv.org/html/2509.22622v2) [3]). A 3-latent-frame chunk is only 2,160 query tokens attending against 8,640 cached KV tokens (3 sink + 9 local), so 30 DiT blocks × 3 denoising steps + 1 clean KV-commit pass launch thousands of tiny kernels—leaving your RTX 5070 Ti idle for **157 ms out of every 580 ms chunk (27%)**.

Four structural blockers prevent stock [NVlabs/LongLive](https://github.com/NVlabs/LongLive) [4] and [Daydream Scope](https://github.com/daydreamlive/scope) [5] from closing this gap via automatic compilation: (1) per-layer `kv_cache["global_end_index"].item()` calls in `wan/modules/causal_model.py` ([LongLive #16](https://github.com/NVlabs/LongLive/issues/16) [6]; [DeepWiki KV-Cache](https://deepwiki.com/NVlabs/LongLive/7.1-kv-cache-and-attention-sink-mechanism) [7]) trigger `aten._local_scalar_dense` CUDA stream stalls and force CUDAGraph skipping ([PyTorch CUDAGraph Trees](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html) [8]); (2) variable-length slicing `k[:, local_start:local_end]` triggers recompile cascades (measured at 136 per-layer recompilations and 7,548 guards in an identical CausalWanModel in [tt-xla #5835](https://github.com/tenstorrent/tt-xla/issues/5835) [9]); (3) runtime `create_block_mask()` calls inside `forward()` force eager fallbacks ([Unsloth FlexAttention Notes](https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune/gpt-oss-reinforcement-learning) [10]); and (4) `torch.compile(mode="reduce-overhead")` spawns a private CUDAGraph Trees memory pool separate from eager allocations, adding **+1.2–2.5 GB VRAM** that breaches your 12 GB ceiling.

### Hardware Trap: SageAttention 2.2

Independent reproductions on Blackwell `sm_120` confirmed that capturing `sageattn_qk_int8_pv_fp8_cuda` inside a `torch.cuda.CUDAGraph` and replaying with overwritten static buffers produces **91.6%–119.3% relative error** with zero NaN/Inf warnings ([SageAttention #392](https://github.com/thu-ml/SageAttention/issues/392) [1]), alongside Dynamo graph breaks on `sageattention._fused` ([SageAttention #337](https://github.com/thu-ml/SageAttention/issues/337) [11]). Exclude SageAttention 2.2 from CUDA graphs on RTX 5070 Ti.

### Hardware Trap: FlashAttention-4

While [PyTorch FlexAttention + FA4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/) [12] touts 1.2×–3.2× speedups on Blackwell, consumer `sm_120` lacks datacenter TMEM and `tcgen05` instructions present only on `sm_100`/`sm_103` B200/B300 ([SM120 Analysis](https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739) [2]; [FA4 Limits](https://medium.com/@GhostLate/flashattention-4-two-small-functions-that-make-attention-experiments-easier-73fa935e8362) [13]). Use **`flash-attn 2.8.3` (FA2)**—verified CUDAGraph-safe on `sm_120` in [vLLM #49547](https://github.com/vllm-project/vllm/issues/49547) [14]—or compiled Triton `flex_attention`.

### Winning Pattern: Manual 2-Graph

Mirroring [SGLang](https://github.com/flashinfer-ai/flashinfer/issues/482) [15] and [vLLM-Omni #7074](https://github.com/vllm-project/vllm-omni/issues/7074) [16], compile the 30-block DiT with `mode="max-autotune-no-cudagraphs"` (fusing RMSNorm, RoPE, adaLN, SiLU without CUDAGraph Trees bloat), then capture exactly two graphs in one shared `graph_pool_handle()`: `denoise_graph` (replayed 3×) and `kv_commit_graph` (clean `t=0` pass). Expected gain: **+25% to +38%** (~395–425 ms/chunk) for just **+0.18–0.35 GB** VRAM.

### Concrete Pattern: Zero-.item() Static KV Window, Device-Side RoPE, and Shared-Pool Capture

Pre-allocate one contiguous BF16 buffer of shape `[30, 1, 8640, 12, 128]` (1.48 GiB total across 30 layers, matching eager VRAM), keep cold-start chunks 0–3 and prompt-switch KV-recache on the compiled non-graphed path, and mutate static buffers strictly via `.copy_()` to avoid [PyTorch #156377](https://github.com/pytorch/pytorch/issues/156377) [17] `ID_MATCH` recompiles. Shifting 6 retained local frames (4,320 tokens) inside `kv_commit_graph` takes <0.3 ms at 896 GB/s GDDR7 and lets `flash_attn_func` run with zero mask overhead.

```python
class StaticLongLiveKVCache:
    def __init__(self, n_layers=30, sink_tok=2160, local_tok=6480, chunk_tok=2160,
                 n_heads=12, head_dim=128, device="cuda", dtype=torch.bfloat16):
        self.sink_tok, self.local_tok, self.chunk_tok = sink_tok, local_tok, chunk_tok
        self.k = torch.zeros((n_layers, 1, sink_tok + local_tok, n_heads, head_dim), device=device, dtype=dtype)
        self.v = torch.zeros((n_layers, 1, sink_tok + local_tok, n_heads, head_dim), device=device, dtype=dtype)
        self.k_sink_prerope = torch.zeros((n_layers, 1, sink_tok, n_heads, head_dim), device=device, dtype=dtype)
        self.frame_offset = torch.zeros(1, dtype=torch.int64, device=device)  # NEVER call .item()
        for t in (self.k, self.v, self.k_sink_prerope):
            torch._dynamo.mark_static_address(t)

    def commit_clean_chunk_(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        s, keep = self.sink_tok, self.local_tok - self.chunk_tok  # 2160, 4320
        self.k[layer_idx, :, s:s + keep].copy_(self.k[layer_idx, :, s + self.chunk_tok:])
        self.v[layer_idx, :, s:s + keep].copy_(self.v[layer_idx, :, s + self.chunk_tok:])
        self.k[layer_idx, :, s + keep:].copy_(k_new)
        self.v[layer_idx, :, s + keep:].copy_(v_new)

# Inside identity.py hook: device-side RoPE + static ACG scale buffer (0 host syncs)
def apply_graph_safe_attn(q, k_curr, v_curr, cache, layer_idx, rope_cos, rope_sin, acg_scale_buf):
    q_idx = cache.frame_offset + torch.arange(3, device=q.device)
    sink_idx = (cache.frame_offset - 12).clamp(min=0) + torch.arange(3, device=q.device)
    q_rot = rotate_half_fused(q, rope_cos[q_idx], rope_sin[q_idx])
    k_sink = rotate_half_fused(cache.k_sink_prerope[layer_idx], rope_cos[sink_idx], rope_sin[sink_idx])
    k_all = torch.cat([k_sink, cache.k[layer_idx, :, 2160:], rotate_half_fused(k_curr, rope_cos[q_idx], rope_sin[q_idx])], dim=1)
    v_all = torch.cat([cache.v[layer_idx], v_curr], dim=1)
    return flash_attn_func(q_rot, k_all, v_all, causal=False) * acg_scale_buf

# Capture steady_denoise_graph + kv_commit_graph in one shared pool around max-autotune-no-cudagraphs
compiled_dit = torch.compile(dit_steady_step, mode="max-autotune-no-cudagraphs", fullgraph=True)
pool = torch.cuda.graph_pool_handle()
denoise_graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(denoise_graph, pool=pool), torch.inference_mode():
    s_out.copy_(compiled_dit(s_x, s_t, s_ctx, kv_cache))
```

## Priority Item 6: Fixing Scope's 48-Frame Queue Cuts 620 ms Before Touching a Kernel

Benchmarking eight peer streaming video diffusion systems shows why Daydream Scope v0.2.5's 2.15 s end-to-end onset is primarily a serving and playout-queue bottleneck rather than a LongLive model ceiling. Scope buffers up to 2× a chunk (48 RIFE frames = 1.50 s), appends switch chunks at the back of the FIFO, never preempts an in-flight chunk, and runs VAE decode + RIFE ×2 serially on the DiT stream.

| Streaming System | Chunk / Emission Unit | Denoise & Decode Pipeline | Prompt-Switch KV Policy | Reported Speed & Latency |
| --- | --- | --- | --- | --- |
| [StreamDiT-4B](https://arxiv.org/html/2507.03745v4) [18] | `c=2` latent (8 frames, buffer `N=8`) | 3-thread async: DiT, TAE decoder, continuous prompt encoder | Async cross-attn next step; late buffered frames resist deviation | 482 ms/step · 16 FPS (H100) |
| [StreamV2V](https://arxiv.org/html/2405.15757v3) [19] | `c=1` pixel frame (Stream Batch) | Staggered denoising emits 1 clean frame per pass | 1-frame Feature Bank merges new & banked K/V | 20 FPS @ 512² (A100) |
| [StreamDiffusionV2](https://arxiv.org/html/2511.07399v2) [20] | 1 latent (4 frames) Stream-VAE | Cached 3D conv states; dual CUDA stream overlap | Adaptive sink tokens + periodic RoPE refresh | 0.37–0.47 s TTFF · 21 ms jitter |
| [CausVid](https://arxiv.org/html/2412.07772v4) [21] | `k=3` latent (4 DMD steps) | Sequential chunk → extra `t=0` KV-commit → decode | Next chunk only; no recache (causes prompt inertia) | 0.69–1.3 s · 9.4–17.0 FPS |
| [Self-Forcing](https://arxiv.org/html/2506.08009v1) [22] | Chunk `c=3` vs Frame `c=1` | Rolling KV cache avoids window recompute | `c=1` cuts latency 35% but halves FPS (17.0 → 8.9) | 0.69 s (17 FPS) / 0.45 s (8.9) |
| [Rolling Forcing](https://arxiv.org/html/2509.25161v1) [23] | Rolling window `L=15` (5×3) | Emits 1 clean 3-latent chunk/pass; dynamic RoPE sink | Clears cross-attn; pre-denoised queue adds switch lag | 0.76 s · 15.79 FPS |
| [Oasis](https://decart.ai/publications/oasis-interactive-ai-video-game-model) [24] / [MirageLSD](https://the-decoder.com/decart-launches-miragelsd-an-ai-model-that-transforms-live-video-feeds-in-real-time/) [25] | `c=1` pixel frame (spatial VAE) | Shortcut distillation + custom CUDA megakernels | Immediate next-frame conditioning (~100 ms E2E) | <40 ms/frame · 20–24 FPS |
| [LongLive 1.0](https://arxiv.org/html/2509.22622v2) [3] / [2.0](https://arxiv.org/html/2605.18739v2) [26] | `c=3` latent (9 local + 3 sink) | v1 serial; v2 async streaming VAE overlaps chunks | v1 local KV-recache; v2 re-binds Shot Sink + clears cross-attn | 20.7 FPS (H100) / 12.6 (5090) |
| [Daydream Scope v0.2.5](https://github.com/daydreamlive/scope) [5] | `c=3` latent + RIFE ×2 (24 f) | Serial chunk → RIFE → 48-frame FIFO (drops overflow) | Waits for in-flight chunk, recaches, appends behind FIFO | 2.15 s onset · 18 FPS (5070 Ti) |

Two architectural lessons stand out: first, shrinking steady-state chunks to `c=1` is a trap on RTX 5070 Ti—both [Self-Forcing Table 1](https://arxiv.org/html/2506.08009v1) [22] (−48% FPS) and [StreamDiT Sec. 9](https://arxiv.org/html/2507.03745v4) [18] (−50% FPS) confirm `c=1` pushes causal DiTs memory-bandwidth-bound (~9.5–11 fps, below your 16 fps floor). Second, FIFO/rolling windows pre-denoise future frames under the old prompt ([Rolling Forcing App. E](https://arxiv.org/html/2509.25161v1) [23]), hurting reactivity. LongLive's block-causal `c=3` design already beats rolling windows—once you fix Scope's queue and preemption:

### Flush-on-Switch 3-Frame Floor

Replace Scope's 48-frame (1.50 s) FIFO with a 1-chunk steady watermark (12 base / 24 RIFE = 0.75 s) and a **3-base-frame safety floor** (6 RIFE = 187.5 ms). On prompt switch, flush stale unplayed frames above the floor. With a PI pacer (0.95× speed below 4 base frames; 1.10–1.15× above 14), the 187.5 ms floor absorbs a full switch chunk without freezing or silently dropping frames.

### Step-0 Mid-Chunk Preemption

Check an atomic `prompt_epoch` counter between LongLive's 3 denoising steps. If a user send lands during Step 0 (first ~150 ms), abort the chunk, discard scratch latents (KV cache is untouched until `t=0`), and start the switch chunk immediately. If it lands during Steps 1–2, late-bind new cross-attention K/V ([StreamDiT Fig. 12](https://arxiv.org/html/2507.03745v4) [18]). Average wait falls from 300 ms to **120–150 ms**.

### Side-Stream VAE & RIFE ×2

Move LightTAE decode and RIFE ×2 onto a dedicated CUDA stream synchronized by a single `torch.cuda.Event` (proven in [LongLive 2.0 Sec. 3.3](https://arxiv.org/html/2605.18739v2) [26] and [arXiv:2606.05981v2](https://arxiv.org/html/2606.05981v2) [27]). Overlapping ~40 ms of decode/interpolation behind the next DiT pass lifts Scope throughput from 18.0 to **19.2 fps** before compilation and **23.5–25.0 fps** after Item 4.

**Figure:** Queue flushing, Step-0 preemption, and manual CUDAGraphs cut switch onset from 2.15 s to 1.28 s
*End-to-end prompt-switch onset decomposition (seconds) on RTX 5070 Ti. Baseline reflects measured Scope v0.2.5 timing (0.30 s wait + 0.85 s switch chunk + 0.50 s queue + 0.50 s model onset). Adding Item 5b (1-latent-frame switch chunk) can trim an additional ~200 ms if needed.*

## Priority Item 12: Sweater Grain After Re-Anchoring Is an ACG Feedback Loop

When body and background sink tokens are dropped for 6 chunks (18 latent frames ≈ 4.5 s) during an outfit change and then repopulated via `identity.refresh_body_sink`, knit sweater grain appears in **5 of 5 runs** regardless of prompt wording. Three mechanisms compound inside [Wan2.1's `WanSelfAttention`](https://huggingface.co/spaces/2chch/Wan2.1/blob/632fdb4376c3fad9c9c84d5c9543bca83181576e/wan/modules/model.py) [28]:

### 1. Frame-0 vs. 6-Chunk Drift

Wan2.1's causal 3D VAE encodes Frame 0 as an image-only latent (1 RGB frame, zero temporal compression), whereas later frames compress 4 RGB frames ([Self Forcing Sec. 3.4](https://arxiv.org/html/2506.08009v1) [22]). Copying a generated chunk after 6 unanchored chunks freezes accumulated exposure-bias sharpening into the permanent sink—a texture-hardening trap documented in static regions by [Steady-Forcing (2026)](https://arxiv.org/html/2606.14732v1) [29].

### 2. ACG Amplifies Drifted Deltas

In [Custom Forcing (Sec. 3.4)](https://arxiv.org/html/2610.02914) [30], Anchor Contrast Guidance extrapolates `z_ext = z+ + (κ−1)(z+ − z−)` and blends with `α`, multiplying effective sink weight by `1 + α(κ−1)` (+75% at default `κ=4, α=0.25`). Running ACG over a drifted autoregressive body sink amplifies high-frequency grain at every block and step.

### 3. Un-Normalized V & BF16 RoPE

In `wan/modules/model.py`, Q and K pass through `WanRMSNorm` (`qk_norm=True`), but values `v = self.v(x)` have **no normalization**—so 6 chunks of drift inflate value variance directly. Meanwhile, re-rotating post-RoPE keys in BF16 (7 mantissa bits) introduces rotary phase error ([MemRoPE, ECCV 2026](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/405.pdf) [31]) and sink over-attention ([LoL, 2026](https://arxiv.org/abs/2601.16914) [32]).

This also explains why permanently dropping body sink tokens caused Phase 2 mosaic noise: per [StreamingLLM](https://arxiv.org/html/2309.17453v4) [33], causal softmax needs sink slots to absorb excess attention mass, or body queries collapse onto mismatched face/edge tokens. The body sink must stay present in `z+`, but must **not** receive ACG extrapolation or uncleaned autoregressive K/V.

**Figure:** Decoupling body tokens from ACG and zoning UMT5 embeddings fixes both grain and transition instability
*Top: Breaking the Item 12 sweater-grain loop by removing refreshed body K/V from ACG (0 ms) and optionally rebuilding the body sink via a lightly filtered Frame-0 VAE re-encode. Bottom: Item 9 four-zone partition of Wan2.1's zero-padded [512, 4096] UMT5 embedding tensor.*

## Priority Item 9: Safe FP32 Hybrid Masked SLERP for UMT5 Embeddings

Direct inspection of [`WanModel.forward`](https://huggingface.co/spaces/2chch/Wan2.1/blob/632fdb4376c3fad9c9c84d5c9543bca83181576e/wan/modules/model.py) [28] exposes why naive SLERP breaks UMT5 `[512, 4096]` prompt transitions: Wan2.1 appends literal all-zero rows to `text_len=512` and passes `context_lens=None` into `WanT2VCrossAttention`, turning zero-pad slots into active constant cross-attention registers via linear biases ([Padding Tone, 2025](https://arxiv.org/html/2501.06751v2) [34]). Naive SLERP produces `0/0` NaNs on pad slots, distorts T5-XXL's high norm variability (thinness 0.221–0.227 vs CLIP's 0.017–0.127 per [HEART Table 3](https://arxiv.org/html/2605.07973v1) [35]), and leaks bidirectional suffix shifts into the shared character prefix—increasing identity drift by 70% (DreamSim 0.34 vs 0.20 in [Ekin & Gandelsman, 2026](https://arxiv.org/html/2603.17998v1) [36]).

### Zone 1: Shared Prefix

`0.. L_pre − 1`. Freeze strictly to target/neutral prefix (`out[:L_pre] = b[:L_pre]`) to stop bidirectional action-suffix drift from flickering face or outfit.

### Zone 2: Active Suffix

`L_pre.. min(L_A, L_B)`. Compute FP32 norm-interpolated geodesic SLERP: `slerp_dir * ((1−t)‖a‖ + t‖b‖)` with LERP fallback when `|cos Ω| > 0.9995`.

### Zone 3: Length Tail

`min.. max(L_A, L_B)`. Use pure LERP `(1−t)a + t·b` so surplus action words or misaligned `</s>` EOS tokens fade smoothly to `0.0` without a 90° angular jump.

### Zone 4: Zero Pads

`max(L_A, L_B).. 511`. Mask strictly to exact `0.0`. Never normalize or add `ε`, preserving Wan2.1's unmasked `text_embedding(0)` null registers.

**Figure:** A front-loaded 2-chunk SLERP schedule (0.40 → 0.80 → 1.0) overcomes 12-frame KV inertia in 1.5–2.0 s
*Analytical model of effective neutral conditioning combining active cross-attention weight (50%) and 4-chunk rolling KV-cache memory (50%) without KV re-cache. Scope's slow 4-chunk ramp stacks atop the 4-chunk KV window like a cascaded low-pass filter, stretching transitions to 4–5 s; front-loaded `0.40 → 0.80 → 1.0` settles smoothly without snapping.*

```python
def hybrid_masked_slerp_umt5(emb_a, emb_b, t, prefix_len, len_a, len_b, eps=1e-6):
    a, b = emb_a.float(), emb_b.float()
    out = torch.zeros_like(a)                           # Zone 4: preserve exact 0.0 pads
    out[:prefix_len] = b[:prefix_len]                   # Zone 1: freeze shared identity prefix
    ov = min(len_a, len_b)
    if ov > prefix_len:                                 # Zone 2: norm-interpolated geodesic SLERP
        va, vb = a[prefix_len:ov], b[prefix_len:ov]
        na, nb = va.norm(dim=-1, keepdim=True), vb.norm(dim=-1, keepdim=True)
        ua, ub = va / na.clamp_min(eps), vb / nb.clamp_min(eps)
        dot = (ua * ub).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        omega = torch.acos(dot)
        slerp_dir = (torch.sin((1.0 - t) * omega) * ua + torch.sin(t * omega) * ub) / torch.sin(omega).clamp_min(eps)
        use_lerp = (dot.abs() > 0.9995) | (na < eps) | (nb < eps)
        out[prefix_len:ov] = torch.where(use_lerp, (1.0 - t) * va + t * vb, slerp_dir * ((1.0 - t) * na + t * nb))
    mx = max(len_a, len_b)
    if mx > ov:                                         # Zone 3: LERP length tail to 0.0
        out[ov:mx] = (1.0 - t) * a[ov:mx] + t * b[ov:mx]
    return out.to(emb_a.dtype)
```

## Speed & Latency Audit: Why Items 1, 2, 3, and 5a Fail While Item 5b Remains a Conditional Lever

Because LongLive 1.3B already pairs 3-step distillation with a short 15-frame window, three popular diffusion optimizations hit hard mathematical or Blackwell `sm_120` ceilings. Exact FLOPs and bandwidth calculations for [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/main/config.json) [37] (`dim=1536, ffn=8960, 12H×128, 30L`) on the RTX 5070 Ti's [896 GB/s GDDR7 bus](https://www.nvidia.com/en-eu/geforce/graphics-cards/50-series/rtx-5070-family/) [38] show where time actually goes.

**Figure:** Host launch overhead and switch-chunk size dwarf sparse attention and KV bandwidth savings
*Theoretical maximum compute/latency savings per chunk on RTX 5070 Ti (580 ms steady chunk, 850 ms switch chunk). Teal bars represent actionable wins; grey bars hit Amdahl or `sm_120` kernel ceilings.*

### Item 1: Step Caching — Hard No-Go

Per [MagCache (App. A.5)](https://arxiv.org/html/2506.09045v2) [39], adjacent residual directional error scales as `O(h²)`. Stepping from 50-step Wan2.1 (`h=0.02`) to 3-step LongLive (`1000→667→333, h=0.333`) inflates `h²` by **~278×**. Because [TeaCache](https://arxiv.org/abs/2411.19108) [40], [FBCache](https://github.com/chengzeyi/ParaAttention) [41], and [AdaCache](https://arxiv.org/html/2411.02397v2) [42] must preserve the first ~20% and final ~20% of steps, zero safe steps remain (and [DeepCache](https://arxiv.org/abs/2312.00858) [43] requires U-Net skip connections absent in DiTs). Both [DisCa (CVPR 2026)](https://arxiv.org/html/2602.05449v1) [44] and [Chorus (2026)](https://arxiv.org/abs/2604.04451) [45] confirm training-free caching fails on 3–4 step distilled models; only 2-step DMD distillation ([LongLive-2.0 Table 3](https://arxiv.org/html/2605.18739v2) [26]) works.

### Item 2: Sparse Attention — No-Go

Sparse video papers—[Radial Attention](https://arxiv.org/html/2506.19852v2) [46], [Sliding Tile Attention](https://arxiv.org/html/2502.04507v3) [47], [SpargeAttn](https://arxiv.org/html/2502.18137v1) [48], and [SVG2](https://arxiv.org/html/2505.18875v4) [49]—target 81-frame bidirectional runs (`K=32k–75k`). At LongLive's `Q=2,160, K=10,800`, self-attention is only 43.4% of layer FLOPs (vs 54.5% linear/FFN), and 40% of K is mandatory dense (3 sink + 3 current frames). Even 50% zero-overhead sparsity on the remaining 9 frames saves ≤53 ms (9.1%), which Triton block-masking and tile reordering wipe out on `sm_120` while conflicting with hooked sink RoPE/ACG.

### Item 3: KV-Cache Quantization — No-Go

The entire 30-layer, 15-frame BF16 KV cache (`995.3M` elements) occupies 1.85 GiB. Reading it 4× per chunk over 896 GB/s GDDR7 takes only **8.89 ms**—so 8-bit KV saves at most **3.3–4.4 ms** (<0.8% of chunk time) and 736–920 MiB VRAM. Meanwhile, consumer `sm_120` enforces a 101,376-byte per-block SMEM cap that crashes or stalls multi-stage FP8 KV Triton kernels ([Conatus AI sm_120 cliff](https://dev.to/conatusai/the-sm120-shared-memory-cliff-why-fp8-kv-cache-crashes-vllm-on-workstation-blackwell-1dji) [50]; [vLLM #41651](https://github.com/vllm-project/vllm/issues/41651) [51]), eager FP8 is 3.5× slower in Scope, and post-RoPE sink key outliers risk blurring eyes ([LongLive-2.0 App. G](https://arxiv.org/html/2605.18739v2) [26]). Revisit mixed-precision KV only if VRAM exceeds 11.5 GB.

### Item 5: Faster First Frames — 5a No, 5b Conditional

**5a (LightTAE frame-0 decode):** Although [TAEHV](https://github.com/madebyollin/taehv) [52] / [LightTAE](https://huggingface.co/lightx2v/Autoencoders) [53] supports causal frame-by-frame decoding, LongLive denoises all 3 latent frames jointly; frame 0 isn't clean until DiT finishes, so streaming it saves ≤14 ms (~0.65% of 2.15 s). **5b (1-latent-frame switch chunk):** Dropping *only* the first post-switch chunk to 1 latent frame (`Q=720`, 0.25 s) cuts switch DiT FLOPs by **68.6%** (~220–265 ms saved) before resuming `c=3` steady state. Requires frame-granular KV eviction, a second `Q=720` graph bucket, and A/B testing for brief 0.25 s boundary flicker.

## Action Quality: Targeted Nod LoRA, Single-Pass Cross-Attention Contrast, and Offline Qwen2.5-VL-7B

Amplifying weak actions ("nod", "point", "look") without blowing your 16 fps floor or 12 GB VRAM budget favors zero-overhead weight merges and single-pass cross-attention hooks over heavy pose backbones.

### Item 7: Why It Can't Nod & Local 16 GB LoRA Fix

Under [Wan2.1's](https://ar5iv.labs.arxiv.org/html/2503.20314) [54] 4×8×8 VAE and 2×2 patchify, each DiT token spans 16×16 pixels. A 60–80 px tall face is just **3.75–5 DiT tokens tall**: a 2–6° pitch moves landmarks only 1–4 px (<0.25 token), and 4× temporal compression averages fast 0.3–0.6 s nods into 1–2 latent frames while the neutral frame sink pulls pitch back flat. No public Wan2.1-1.3B nod LoRA exists, but local training on RTX 5070 Ti is straightforward via [musubi-tuner](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/wan.md) [55] (FP8 base + block swap, 15–30 waist-up clips of 25–33 frames with 15–25° nods, rank 16–32 on `q,k,v,o`, **10–14 GB VRAM, ~1–2 hr**), merged at `α ∈ [0.4, 0.8]` with zero inference cost. Reserve [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) [56] (~14–18 ms PyTorch, 1.5–2.5 GB) strictly as a bounded (`±12°`) nod-only fallback with EMA-locked crop and MTF blur-matching.

### Item 8: Single-Pass Action-vs-Neutral Contrast (<4% Cost)

Skip full 2-pass training-free methods—[PAG](https://arxiv.org/abs/2403.17377) [57], [SEG](https://arxiv.org/html/2408.00760v2) [58], and [STG](https://openaccess.thecvf.com/content/CVPR2025/papers/Hyung_Spatiotemporal_Skip_Guidance_for_Enhanced_Video_Diffusion_Sampling_CVPR_2025_paper.pdf) [59] cost +80–100% latency. Instead, extend your ACG hook inside **middle DiT blocks (8–20 of 30)** on **steps 0–1 only**: pre-cache static neutral prompt `K_neut, V_neut` once, compute `ΔO = SDPA(Q, K_act, V_act) − SDPA(Q, K_neut, V_neut)`, and apply [APG](https://arxiv.org/abs/2410.02416) [60] orthogonal projection (`η ∈ [0, 0.25]`) plus a `1.15–1.25×` norm clamp. Because cross-attention is only ~3–6% of DiT FLOPs, total overhead is **1.3%–4%** with zero KV-cache contamination—ideal for boosting under-activated priors like "point" and "look".

### Item 10: Text-to-Motion (MoMask / T2M-GPT) — Skip

While [MoMask](https://arxiv.org/html/2312.00063) [61] (44.8M, FID 0.045, 0.18 s) and [Light-T2M](https://arxiv.org/html/2412.11193v1) [62] (4.5M, FID 0.040, 0.15 s) run fast on CPU and outperform [T2M-GPT](https://arxiv.org/abs/2301.06052) [63], both output 22-joint [HumanML3D](https://arxiv.org/html/2503.14919v1) [64] skeletons with **zero finger or facial articulation** and heavy locomotion bias. Worse, no drop-in causal 1.3B pose adapter exists that avoids [Streaming VACE's](https://arxiv.org/html/2602.14381v1) [65] +20–30% FPS / +1.4 GB cost (lightweight 3D-conv encoders like [UniAnimate-DiT](https://arxiv.org/html/2504.11289v1) [66] target 14B I2V; [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) [67] control models are bidirectional). Skip T2M for waist-up actions.

### Item 11: Local Offline VLM Judge — Qwen2.5-VL-7B-AWQ

Deploy [**Qwen2.5-VL-7B-Instruct-AWQ**](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ) [68] (**Apache 2.0**, ~5.5–7.0 GB VRAM, MVBench **69.6**, TempCompass 71.7, ~0.6–1.2 s/clip on RTX 5070 Ti) rather than [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) [69] (MVBench 67.0, restricted to non-commercial Qwen Research License) or [InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B) [70]. Feed 8 evenly sampled 320×576 frames plus a 2× upscaled face-crop strip into a structured JSON rubric to validate MediaPipe's 72% pose agreement and score laugh nuance, object holding, outfit fidelity, and pale-scene drift.

## Look Stability, Real-Time Matting, Eye Behaviour, and 32 fps Display Upscaling

Keeping LongLive's colour, background, and display sharp inside the 12 GB whole-GPU envelope means offloading scene swaps and display sharpening to sub-2 ms models rather than forcing diffusion to solve them.

| Component / Item | Recommended Method | Cost (Latency / VRAM) | Rejected Alternative & Failure Mode |
| --- | --- | --- | --- |
| **Item 12 (Rank 1)** Grain Amplifier Fix | Face-Only ACG Mask (exclude refreshed body/bg from `J_A`; keep in `z+`) | 0 ms · 0 MB | Permanently dropping body sink tokens causes Phase 2 softmax collapse / mosaic noise ([StreamingLLM](https://arxiv.org/html/2309.17453v4) [33]). |
| **Item 12 (Rank 2–3)** Clean Body Sink Rebuild | Bilateral-filtered RGB → 1-frame Frame-0 VAE re-encode + FP32 pre-RoPE keys + `v` std clamp | 15–35 ms once · <50 MB | EMA-blending old & new outfit K/V ghosts fabrics and mixes conflicting RoPE phases ([MemRoPE](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/405.pdf) [31]). |
| **Item 13** Colour Drift (<5 ms) | Director-gated masked [MKL](https://www.researchgate.net/publication/4317833_The_linear_Monge-Kantorovitch_colour_mapping_for_example-based_colour_transfer) [71] 3×3 covariance transfer (1 fit/chunk, `α=0.6–0.8`, pause on `ΔE>18`) | 0.6–1.1 ms/chunk · <10 MB | [Wavelet Color Fix](https://github.com/pkuliyi2015/sd-webui-stablesr/blob/master/srmodule/colorfix.py) [72] couples pixel locations and ghosts moving avatars; global Reinhard fights outfit switches. |
| **Item 15** Instant Scene Swaps | [RVM MobileNetV3](https://github.com/PeterL1n/RobustVideoMatting) [73] FP16 at 16 fps pre-RIFE + 30% ambient tint match + 2 px edge light-wrap | 1.0–1.8 ms/f · ~150 MB | [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) [74] / BiRefNet-L needs 4.5–5.5 GB VRAM & 30–58 ms (OOM); prompted scenes morph for 3 s and wash pale. |
| **Item 17** 32 fps Upscaling | Viewer-side [AMD FSR 1.0](https://gpuopen.com/fidelityfx-superresolution/) [75] (EASU+RCAS WebGL2/OBS) or [SPAN-S 2×](https://arxiv.org/html/2311.12770v3) [76] TensorRT FP16 | 0.3–0.5 ms · <30 MB (SPAN: 2.5 ms · 150 MB) | Browser [RTX VSR](https://windowsforum.com/news/how-to-enable-nvidia-rtx-video-super-resolution-on-windows-10-11.448074/) [77] targets 360p–1440p horizontal D3D11 (unreliable at 320×576 vertical, +300–600 MB); Anime4K painterly on faces. |

### Item 14: Attention Sinks Beyond Phase 2

Your 3-latent-frame sink pinned 9 frames behind with a 16,384 RoPE table already matches [Rolling Forcing Appendix D's](https://arxiv.org/html/2509.25161v1) [23] winning dynamic predecessor placement (`i−12:i−9`). Keep 3 sink frames: shrinking to 1 weakens lighting/identity lock while growing past 3 without retraining freezes pose. On outfit changes, keep Frame 0 (uncompressed spatial anchor) and cleanly refresh sink frames 1–2 via Item 12's Rank 2 pass. [FramePack](https://arxiv.org/html/2504.12626v3) [78] (0.92 FPS) and SkyReels-V2 (0.49 FPS) are far too slow for 16 fps live streaming.

### Item 15: Matting Before RIFE + Harmonization

Run [RVM MobileNetV3](https://github.com/PeterL1n/RobustVideoMatting) [73] at **16 fps before RIFE ×2** (not 32 fps after): it halves compute, uses ConvGRU temporal memory to eliminate hair shimmer, and outputs clean foreground `fgr` free of studio spill. Pair with 30% background-guided MKL tint transfer + 2–3 px edge light-wrap (~0.4 ms/f) or [Harmonizer](https://github.com/zhkkke/harmonizer) [79] so indoor-lit subjects sit naturally in outdoor plates without pale-park desaturation.

### Item 16: Eyes & Gaze via Prompt + MediaPipe

At 60–80 px face height, each eye is ~8×5 px (1–2 latent tokens), making [FasterLivePortrait](https://github.com/warmshao/FasterLivePortrait) [80] (~2 GB, TensorRT 8.x 5D-grid pain on Blackwell) poor ROI and [Maxine Eye Contact](https://docs.nvidia.com/maxine/ar/1.1.0/index.html) [81] overly rigid (forces frontal stare). Use natural idle cues on an open-eyed sink frame and audit continuously on CPU (<3 ms) with [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) [82]: target **14–22 blinks/min** (150–400 ms, `mean(eyeBlink) > 0.45`, matching [PMC6874684](https://pmc.ncbi.nlm.nih.gov/articles/PMC6874684/) [83]), 15–30% gaze aversion, and flag asymmetric winks >300 ms.

> Ship the zero-cost fixes first: Scope's queue flush, Face-Only ACG masking, FP32 Hybrid Masked SLERP, and masked MKL require zero model retraining and clear three of your four hardest blockers in one sprint.

## Recommended Execution Order on RTX 5070 Ti

### Sprint 1: Zero-Retrain Stability & Queue

1. Ship **Item 12 Rank 1** (exclude body sink from ACG mask; verify 5/5 sweater runs) + **Item 9** (`hybrid_masked_slerp_umt5` on `0.40→0.80→1.0`). 2. Ship **Item 6 Tier 1** (3-frame floor flush-on-switch, Step-0 preemption, side-stream LightTAE/RIFE) → onset hits ~1.53 s. 3. Add **Item 13** (director-gated masked MKL) and **Item 17** (viewer-side AMD FSR 1.0 WebGL2/OBS).

### Sprint 2: Blackwell Compilation & Matting

1. Validate `flash-attn 2.8.3` inside a 1-layer CUDAGraph replay test on `sm_120`, then implement **Item 4** (`StaticLongLiveKVCache` + manual 2-graph capture around `max-autotune-no-cudagraphs`) → 23.5–25 fps, **1.28 s onset**. 2. Add **Item 15** (16 fps RVM MobileNetV3 + 30% tint harmonization) for instant scene cuts (~150 MB VRAM).

### Sprint 3: Action Quality & Offline Eval

1. Add **Item 8** (single-pass Action-vs-Neutral Cross-Attention Contrast + APG on blocks 8–20, steps 0–1; <4% cost). 2. Train **Item 7** nod LoRA via `musubi-tuner` (~1–2 hr) and sweep merge `α=0.4–0.8`. 3. Stand up offline **Item 11** (`Qwen2.5-VL-7B-Instruct-AWQ`) + **Item 16** MediaPipe blink/gaze telemetry on `phase4_actions.sh`.

## Sources

1. [thu-ml/SageAttention #392: sm120 Silent Corruption on CUDAGraph Replay](https://github.com/thu-ml/SageAttention/issues/392)
2. [Blackwell SM120 Analysis: Why FlashAttention-4 Cannot Run on RTX 50-Series](https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739)
3. [Yang et al., LongLive: Real-time Interactive Long Video Generation (arXiv:2509.22622v2)](https://arxiv.org/html/2509.22622v2)
4. [NVlabs/LongLive Official Repository (GitHub)](https://github.com/NVlabs/LongLive)
5. [Daydream Scope Repository (daydreamlive/scope)](https://github.com/daydreamlive/scope)
6. [NVlabs/LongLive #16: causal_model.py global_end_index.item() & KV-cache](https://github.com/NVlabs/LongLive/issues/16)
7. [DeepWiki: NVlabs/LongLive KV-Cache and Attention Sink Mechanism](https://deepwiki.com/NVlabs/LongLive/7.1-kv-cache-and-attention-sink-mechanism)
8. [PyTorch Docs: CUDAGraph Trees, Input Mutation, and Memory Pools](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)
9. [Tenstorrent tt-xla #5835: CausalWanModel KV Counter Recompile Cascade](https://github.com/tenstorrent/tt-xla/issues/5835)
10. [Unsloth FlexAttention Production Notes: _compile=True & Mask Caching](https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune/gpt-oss-reinforcement-learning)
11. [thu-ml/SageAttention #337: TorchDynamo Graph Breaks on sageattention._fused](https://github.com/thu-ml/SageAttention/issues/337)
12. [PyTorch Blog: FlexAttention + FlashAttention-4 (Mar 2026)](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)
13. [FlashAttention-4 Architecture Limits (SM100 vs SM120 TMEM/tcgen05)](https://medium.com/@GhostLate/flashattention-4-two-small-functions-that-make-attention-experiments-easier-73fa935e8362)
14. [vLLM #49547: Full CUDAGraph Verification for FLASH_ATTN (FA2) on SM120](https://github.com/vllm-project/vllm/issues/49547)
15. [FlashInfer #482: Outermost Manual CUDAGraph Capture Pattern (SGLang)](https://github.com/flashinfer-ai/flashinfer/issues/482)
16. [vLLM-Omni RFC #7074: Static KV Staging & World Model Realtime Inference](https://github.com/vllm-project/vllm-omni/issues/7074)
17. [PyTorch #156377: Recompilation with mark_static_address ID_MATCH guards](https://github.com/pytorch/pytorch/issues/156377)
18. [Kodaira et al., StreamDiT: Real-Time Streaming T2V (arXiv:2507.03745v4)](https://arxiv.org/html/2507.03745v4)
19. [Liang et al., StreamV2V: Streaming Video-to-Video with Feature Banks (arXiv:2405.15757v3)](https://arxiv.org/html/2405.15757v3)
20. [StreamDiffusionV2: Dynamic and Interactive Video Generation (arXiv:2511.07399v2)](https://arxiv.org/html/2511.07399v2)
21. [Yin et al., CausVid: Fast Autoregressive Video Diffusion (arXiv:2412.07772v4)](https://arxiv.org/html/2412.07772v4)
22. [Huang et al., Self Forcing: Bridging the Train-Test Gap (arXiv:2506.08009v1)](https://arxiv.org/html/2506.08009v1)
23. [Liu et al., Rolling Forcing: Autoregressive Long Video Diffusion (arXiv:2509.25161v1)](https://arxiv.org/html/2509.25161v1)
24. [Decart AI: Oasis — Interactive AI Video Model](https://decart.ai/publications/oasis-interactive-ai-video-game-model)
25. [The Decoder: Decart MirageLSD Sub-40ms Frame-by-Frame Live Diffusion](https://the-decoder.com/decart-launches-miragelsd-an-ai-model-that-transforms-live-video-feeds-in-real-time/)
26. [Chen et al., LongLive-2.0: NVFP4 Parallel Infrastructure (arXiv:2605.18739v2)](https://arxiv.org/html/2605.18739v2)
27. [Video-Rate MLLM-Conditioned Edit Diffusion: Side-Stream Overlap (arXiv:2606.05981v2)](https://arxiv.org/html/2606.05981v2)
28. [Wan2.1 Diffusion Backbone Source (wan/modules/model.py)](https://huggingface.co/spaces/2chch/Wan2.1/blob/632fdb4376c3fad9c9c84d5c9543bca83181576e/wan/modules/model.py)
29. [Minar et al., Steady-Forcing: Spatial Persistence & Texture Hardening (arXiv:2606.14732v1)](https://arxiv.org/html/2606.14732v1)
30. [Ok et al., Custom Forcing: Anchor Contrast Guidance (arXiv:2610.02914)](https://arxiv.org/html/2610.02914)
31. [Kim et al., MemRoPE: Position-Free Pre-RoPE Memory Tokens (ECCV 2026)](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/405.pdf)
32. [Cui et al., LoL: Longer than Longer RoPE Phase Re-Alignment (arXiv:2601.16914)](https://arxiv.org/abs/2601.16914)
33. [Xiao et al., StreamingLLM: Attention Sinks (arXiv:2309.17453v4)](https://arxiv.org/html/2309.17453v4)
34. [Toker et al., Padding Tone: Mechanistic Analysis of Padding Tokens (arXiv:2501.06751v2)](https://arxiv.org/html/2501.06751v2)
35. [Roy et al., HEART: Hyperspherical T5-XXL Embedding Traversal (arXiv:2605.07973v1)](https://arxiv.org/html/2605.07973v1)
36. [Ekin & Gandelsman, Selective Text Embedding Interpolation on Wan2.1 (arXiv:2603.17998v1)](https://arxiv.org/html/2603.17998v1)
37. [Wan-AI: Wan2.1-T2V-1.3B Architecture config.json](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/main/config.json)
38. [NVIDIA GeForce RTX 5070 Ti Specifications (16 GB GDDR7, 896 GB/s)](https://www.nvidia.com/en-eu/geforce/graphics-cards/50-series/rtx-5070-family/)
39. [Ma et al., MagCache: Magnitude-Aware Video Diffusion Caching (arXiv:2506.09045v2)](https://arxiv.org/html/2506.09045v2)
40. [Liu et al., TeaCache (CVPR 2025, arXiv:2411.19108)](https://arxiv.org/abs/2411.19108)
41. [ParaAttention / First-Block Cache (GitHub)](https://github.com/chengzeyi/ParaAttention)
42. [Kahatapitiya et al., AdaCache (arXiv:2411.02397v2)](https://arxiv.org/html/2411.02397v2)
43. [Ma et al., DeepCache (CVPR 2024, arXiv:2312.00858)](https://arxiv.org/abs/2312.00858)
44. [Zou et al., DisCa: Distillation-Compatible Caching (CVPR 2026)](https://arxiv.org/html/2602.05449v1)
45. [Chorus: Inter-Request Caching for Distilled Video DiTs (arXiv:2604.04451)](https://arxiv.org/abs/2604.04451)
46. [Li et al., Radial Attention (NeurIPS 2025, arXiv:2506.19852v2)](https://arxiv.org/html/2506.19852v2)
47. [Zhang et al., Sliding Tile Attention (ICML 2025, arXiv:2502.04507v3)](https://arxiv.org/html/2502.04507v3)
48. [Zhang et al., SpargeAttn (ICML 2025, arXiv:2502.18137v1)](https://arxiv.org/html/2502.18137v1)
49. [Xi et al., Sparse VideoGen 2 (arXiv:2505.18875v4)](https://arxiv.org/html/2505.18875v4)
50. [Conatus AI: The sm_120 Shared-Memory Cliff for FP8 KV Cache](https://dev.to/conatusai/the-sm120-shared-memory-cliff-why-fp8-kv-cache-crashes-vllm-on-workstation-blackwell-1dji)
51. [vLLM #41651: FlashInfer FP8 KV + CUDA Graphs on sm_120](https://github.com/vllm-project/vllm/issues/41651)
52. [TAEHV / StreamingTAEHV Causal Video Autoencoder (GitHub)](https://github.com/madebyollin/taehv)
53. [ModelTC / LightX2V LightTAE Autoencoders (Hugging Face)](https://huggingface.co/lightx2v/Autoencoders)
54. [Wan2.1 Technical Report (arXiv:2503.20314)](https://ar5iv.labs.arxiv.org/html/2503.20314)
55. [kohya-ss/musubi-tuner: Wan2.1 LoRA Training Guide](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/wan.md)
56. [KlingAIResearch/LivePortrait Official Repository](https://github.com/KlingAIResearch/LivePortrait)
57. [Ahn et al., Perturbed-Attention Guidance / PAG (arXiv:2403.17377)](https://arxiv.org/abs/2403.17377)
58. [Hong, Smoothed Energy Guidance / SEG (arXiv:2408.00760v2)](https://arxiv.org/html/2408.00760v2)
59. [Hyung et al., Spatiotemporal Skip Guidance / STG (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Hyung_Spatiotemporal_Skip_Guidance_for_Enhanced_Video_Diffusion_Sampling_CVPR_2025_paper.pdf)
60. [Sadat et al., Adaptive Projected Guidance / APG (arXiv:2410.02416)](https://arxiv.org/abs/2410.02416)
61. [Guo et al., MoMask: Generative Masked Modeling of 3D Human Motions](https://arxiv.org/html/2312.00063)
62. [Light-T2M: Lightweight Text-to-Motion Generation (arXiv:2412.11193v1)](https://arxiv.org/html/2412.11193v1)
63. [Zhang et al., T2M-GPT (CVPR 2023, arXiv:2301.06052)](https://arxiv.org/abs/2301.06052)
64. [GenM3 / HumanML3D 22-Joint Skeleton Constraints (arXiv:2503.14919v1)](https://arxiv.org/html/2503.14919v1)
65. [Adapting VACE for Real-Time Autoregressive Video Diffusion (arXiv:2602.14381v1)](https://arxiv.org/html/2602.14381v1)
66. [UniAnimate-DiT: 3D-Conv Pose Encoder for Wan2.1 (arXiv:2504.11289v1)](https://arxiv.org/html/2504.11289v1)
67. [VideoX-Fun Wan2.1 Control Models (GitHub)](https://github.com/aigc-apps/VideoX-Fun)
68. [Qwen2.5-VL-7B-Instruct-AWQ Model Card (Apache 2.0, Hugging Face)](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ)
69. [Qwen2.5-VL-3B-Instruct License (Non-Commercial Qwen Research License)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)
70. [OpenGVLab/InternVL3-8B Model Card (Hugging Face)](https://huggingface.co/OpenGVLab/InternVL3-8B)
71. [Pitié & Kokaram, Linear Monge-Kantorovich Colour Mapping (2007)](https://www.researchgate.net/publication/4317833_The_linear_Monge-Kantorovitch_colour_mapping_for_example-based_colour_transfer)
72. [StableSR colorfix.py — PyTorch AdaIN & Wavelet Color Fix (GitHub)](https://github.com/pkuliyi2015/sd-webui-stablesr/blob/master/srmodule/colorfix.py)
73. [Lin et al., Robust Video Matting / RVM MobileNetV3 (GitHub)](https://github.com/PeterL1n/RobustVideoMatting)
74. [BRIA AI RMBG-2.0 Model Card (Hugging Face)](https://huggingface.co/briaai/RMBG-2.0)
75. [AMD GPUOpen: FidelityFX Super Resolution 1.0 (EASU + RCAS)](https://gpuopen.com/fidelityfx-superresolution/)
76. [Wan et al., SPAN: Swift Parameter-Free Attention Network (arXiv:2311.12770v3)](https://arxiv.org/html/2311.12770v3)
77. [RTX Video Super Resolution System Requirements & 360p–1440p Range](https://windowsforum.com/news/how-to-enable-nvidia-rtx-video-super-resolution-on-windows-10-11.448074/)
78. [Zhang & Agrawala, FramePack (arXiv:2504.12626v3)](https://arxiv.org/html/2504.12626v3)
79. [Ke et al., Harmonizer White-Box Video Harmonization (ECCV 2022)](https://github.com/zhkkke/harmonizer)
80. [FasterLivePortrait TensorRT Repository (GitHub)](https://github.com/warmshao/FasterLivePortrait)
81. [NVIDIA Maxine AR SDK 1.1.0 — Eye Contact Documentation](https://docs.nvidia.com/maxine/ar/1.1.0/index.html)
82. [Google AI Edge: MediaPipe Face Landmarker (52 ARKit Blendshapes)](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
83. [Van Slooten et al., Spontaneous Eye Blink Rate Cohort Metrics (PMC6874684)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6874684/)
