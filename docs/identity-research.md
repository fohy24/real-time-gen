# Identity preservation: how others do it, and what fits our pipeline

Research snapshot 2026-11-29. Our constraints: a **causal (autoregressive) Wan2.1-1.3B** stream (LongLive in Scope), **real time** at 320×576 on a **16 GB RTX 5070 Ti**, **one input image** of the character, everything **local**.

The problem it answers (Phase 1, [results](../bench/results.md#phase-1-results-2026-11-29-test-character-mara-one-start-image)):
- Starting from Mara's image, ArcFace similarity to her falls from ~0.45 to ~0.15 within two minutes, with or without actions.
- Re-sending her image as VACE reference conditioning stops the decay but freezes her pose.

## 1. How "classic" video models keep identity, and why we can't just copy them

| Model | How identity gets in | Size / cost | Real time on our card? |
|---|---|---|---|
| **MiniMax H3** (Aug 2026, open weights) | Reference images are encoded by the VAE **and** by a full **Qwen3-VL-32B** encoder, then packed into **one multimodal token sequence** with 3-D RoPE, under **full attention** over the whole clip. **No face module, no identity loss** in the model card. | **33B dense DiT** (13B of it in cacheable AdaLN branches) plus a 32B VLM; CFG-distilled; 4-GPU serving recommended; 4–15 s clips at 768p/24 fps | ✘. On an RTX 5090 it takes several minutes per clip. |
| **Phantom** (ByteDance; **Wan 1.3B** and 14B) | Reference VAE latents concatenated as extra (trailing) frames; plain 3-D self-attention | Full fine-tune of Wan; bidirectional | ✘ as-is (bidirectional, whole clip). Same architecture as LongLive's base, see §4. |
| **RefAlign** (**Wan 1.3B** and 14B) | Reference-to-video fine-tune with representation alignment | 1.3B FaceSim 53.1% on OpenS2V-Eval | ✘ as-is (bidirectional) |
| **Concat-ID** (CogVideoX-5B) | Reference VAE latents concatenated along the sequence, with a RoPE offset. **No extra modules**; ArcFace only for data pairing | ~5,500 H800-hours over 3 stages | ✘ |
| **Stand-In** (WeChat; Wan 14B) | A reference branch with *restricted* self-attention + conditional position mapping; LoRA rank 128 on QKV (153M params) | 14B only | ✘ (14B) |
| **Lynx** (ByteDance; Wan 14B; Apache-2.0) | **ID-adapter**: ArcFace embedding → Perceiver Resampler → identity tokens via cross-attention. **Ref-adapter**: dense VAE features from a frozen reference pathway, cross-attended in *every* layer. `lynx_lite` = ID-adapter only. | 14B only; trained adapters | ✘ (14B). The ID-adapter *idea* is cheap at inference, see §3. |
| **VACE R2V** (Wan 1.3B/14B; in Scope) | Reference as VACE context hints | Daydream's streaming port: "severely degraded" R2V in causal mode | Runs here, but freezes pose (Phase 1b) |

**Why they hold identity:**
1. **Every video token attends to the reference at every layer and every step, for the whole clip.** That's in-context reference tokens plus *bidirectional* attention, so errors can't accumulate inside a clip the way they do in a causal rollout.
2. **Clips are short (≤ 15 s), and each new clip or shot is re-conditioned on the reference.** Identity never has to survive minutes.
3. **Scale and training:** big backbones, VLM encoders that *see* the reference, and thousands of GPU-hours on identity-paired data (OpenS2V-5M, Phantom-Data).

**Why it's slow, and what's actually transferable:**
- The slowness is not an identity trick. It's joint denoising of the whole clip (no streaming, attention quadratic in clip length), 14–33B parameters, and multi-GPU serving.
- **The identity mechanism itself is cheap in a causal model:** "reference tokens inside the same attention" becomes **reference frames held in the KV cache**, about one frame of tokens per reference.
- The catch: a causal student was never trained to *copy identity* from such frames, and LongLive's fade (below) erodes them. Closing that gap is either training (Knot Forcing, StreamAvatar, StreamingSwap) or training-free steering (Custom Forcing). See §2.
- Big models fail too: one user's H3 test (HF discussion #91, 1344×768, 5 s) measured ArcFace **0.89** via first-frame image-to-video, but **0.07–0.09** via Ref2VA with audio. Unverified, but the first-frame path being the robust one matches our experience.

## 2. Identity in streaming / autoregressive models (directly relevant)

| Work | Training? | Mechanism | Results | Code |
|---|---|---|---|---|
| **Custom Forcing** (arXiv 2610.02914, Oct 2026) | **Training-free** | **Reference KV anchors:** N subject images VAE-encoded, written once into the KV cache as clean frames, never evicted. **DVA** (drift-adaptive value amplification): after each chunk, measure subject drift (DINOv2, SAM masks) and amplify the *values* of the anchors' subject tokens at read time. **ACG** (anchor contrast guidance): extrapolate between self-attention with and without anchors (no extra forward pass). In effect it scales each query's existing anchor share by 1 + α(κ−1) = 1.75, steering away from the generic "class prior" the prompt alone would produce. | On **Wan2.1-1.3B** AR (Rolling Forcing; also Deep Forcing), 832×480/16 fps. Fixed anchors decay **0.58 → 0.42 DINO-I** over 2 min; Custom Forcing holds **0.58–0.62 without reducing motion**. Cost **1.11–1.13×** (1.26–1.30× on Deep Forcing), H100. Matches a 14B R2V model. | **Not released**, but well specified |
| Knot Forcing (HumanAIGC) | Trained | Reference KV as global anchor + sliding window; reference RoPE index "runs ahead" and is re-cached | Wan2.1-1.3B, 4 steps, 17.5 fps | Not found |
| StreamAvatar (CVPR 2026) | Trained | Reference sink + RAPR (caps reference-relative RoPE distance). Found that **a plain sink drifts because of RoPE distance decay** | Wan2.2-5B, audio-driven | Not found |
| StreamingSwap (arXiv 2610.26681) | Trained (4×H100) | Face swap with an **ArcFace identity loss** + self-rollout (Self-Forcing style), face-region-only generation, LightTAE | **20–21 fps on an RTX 4090**, stable to 10 min, ID sim 0.58 | Not found |
| FreqForcing | Training-free | Spectral self-anchoring; shifts sink RoPE positions next to the window | +16.5% latency | Not found |
| Deep Forcing / Focused Forcing | Training-free | Long-video KV management for Self-Forcing-family models | — | — |
| LongLive (ours) | — | 3-frame permanent sink + 9-frame window; prompt re-cache keeps the sink | **Decays** (Phase 1) | in Scope |

**Root cause, confirmed in LongLive's code** (`longlive/modules/causal_model.py`):
- Self-attention runs over `[sink ‖ local window]`.
- Sink keys are stored *already rotated* (RoPE) at their original frame indices 0–2, while queries move forward ~3 latent frames per chunk.
- After 2 minutes the query is ~480 frames away from the sink, and RoPE attention decays with distance. So the anchor fades. That is StreamAvatar's diagnosis, and Custom Forcing's "fixed anchors" decay curve is the same shape as ours.

## 3. Your leads: fit, local, real time

| Lead | Fits our case? | Local on 16 GB? | Real-time cost | Decision |
|---|---|---|---|---|
| **ArcFace** (buffalo_l / antelopev2) on an aligned crop | ✔ as the metric and drift signal. As *injection*, only via a trained adapter. | ✔ | ~5 ms per face | **Use now:** metric (done), drift signal for DVA / the drift guard, multi-reference fusion. Already in `bench/identity.py`. |
| **PuLID / InstantID / IP-Adapter FaceID-Plus v2** | ✘ inside the stream: they're Flux/SDXL/SD1.5 image adapters, not Wan video. ✔ **offline**, to synthesize the gallery from a single *real* photo. | ✔ (ComfyUI nodes) | — | **Optional offline:** only if Qwen-Image edit loses a real person's identity (it scored 0.64–0.94 on Mara). |
| **Decoupled cross-attention ID tokens** (IP-Adapter style; Lynx ID-adapter) | ✔ conceptually ideal: ~16 identity tokens, a cheap extra cross-attention | Inference ✔. **No such adapter exists for Wan 1.3B** (Lynx = 14B); training our own needs identity-paired video data plus days of GPU time. | negligible | **Phase 5**, only if training-free methods plateau |
| **Landmark ControlNet / IdentityNet** | ✘ for text-driven actions: there's no landmark sequence to give. ✔ in a pose-driven variant. | ✔ | −20–30% fps (VACE control) | **Phase 5** pose-driven path only |
| **Strict reference pipeline** (detect, align, tight crop, reject bad refs) | ✔ directly | ✔ | offline | **Do:** onboarding QC (pose, occlusion, face size, lighting) + aligned face crops for anchors and the face-crop R2V test |
| **Multi-reference fusion** (2–4 images) | ✔. Our gallery *is* multi-view references synthesized from the one image. Literature: 2 views ≫ 1, diminishing after that. | ✔ | ~8% attention per extra anchor frame | **Do:** 1–4 KV anchors (source + best gallery views); mean ArcFace over frontal views as the reference embedding |
| Face restoration of the reference | ✔ for poor phone photos | ✔ (CodeFormer/GFPGAN via ReActor) | offline | Optional at onboarding, with an identity check before/after |
| Training objectives (ArcFace ID loss, contrastive alignment, curriculum) | Only if we train | LoRA-scale maybe; distillation ✘ | — | **Defer.** StreamingSwap shows an ArcFace loss works for streaming, at 4×H100 |
| Raise identity scale | ✔: VACE context scale, and DVA (an adaptive scale) | ✔ | none | **Do** (DVA). A *fixed* high scale grew the subject and killed motion in Custom Forcing's ablation. |
| **Dual CFG / identity guidance** | LongLive is CFG-distilled; real CFG doubles compute | ✔ | ✘ 2× | **Replace with ACG** (attention-level contrast, ~4% cost) |
| **Inject identity only at mid/late timesteps** | ✔. A direct fix for the frozen pose we measured: early steps set layout/pose, late steps set detail. We have 4 steps (1000/750/500/250). | ✔ | *saves* compute | **Do:** gate anchors / R2V to the later steps and compare |
| Same identity embedding every frame + reference-frame conditioning | ✔: that's KV anchors | ✔ | small | Core of the plan |
| Negative prompt ("generic face") | ✘: no CFG | — | — | Drop |
| Diagnostics (ArcFace every frame, landmark/pose error, attention maps, ablations) | ✔ | ✔ | offline | ArcFace + yaw + motion done; add pitch/roll; anchor attention mass per layer when implementing; ablation grid in Phase 2 |
| Thresholds ">0.65–0.75 good, >0.80 strong" | Those are high-res *image* numbers | — | — | **Keep our calibration:** the same face at 320×576 scores 0.64–0.86 across expressions, so the target is ≥ 0.60 median *while acting* |

## 4. Open-source infrastructure we can use locally

| Tool | Use |
|---|---|
| InsightFace (buffalo_l, antelopev2), facexlib | ArcFace metric and drift signal (in use) |
| DINOv2 (transformers) | Subject drift signal for stylised characters (Custom Forcing's choice) |
| SAM 3.1 (`sam3.1_multiplex_fp16` already in ComfyUI models) | **One-time** subject masks of the reference anchors at onboarding (anchors are static, so no per-chunk segmentation) |
| Qwen-Image 2.1 edit (in use), PuLID/InfiniteYou (optional) | Multi-view anchors synthesized from the one image |
| kijai ComfyUI-WanVideoWrapper (v1.4.8) | **Offline** A/B tests: Phantom 1.3B, Lynx, Stand-In, MAGREF, HuMo, VACE. 14B ones need offloading on 16 GB. |
| Daydream Scope (runtime) | KV cache, sink, recache, attention: all the hooks Custom Forcing needs |
| ai-toolkit (local) | Character LoRA (Phase 2 option) |

## 5. Decision: Phase 2 identity plan

> **Outcome (2026-11-30, [results](../bench/results.md#phase-2-results-2026-11-29-identity-layer-pluginsrtg-character)):**
> - Re-positioning the sink fixes most of the decay on its own (ID 0.277 → 0.461), confirming the RoPE root cause.
> - ACG computed on LongLive's own sink, also in the cache-writing passes, is the best configuration: 0.567 median / 0.437 p5 over 3 seeds, and 0.579 / 0.448 with no trend over 10 minutes, at +9% per chunk.
> - An extra reference anchor adds nothing on top of the sink, so the single start image is enough.
> - Not kept:
>   - multi-view anchors (worse identity, framing drift);
>   - DVA at this strength (oversaturated colours);
>   - face-crop R2V (halo, flicker).

The plan as written before the experiments:

All training-free, all single-image compatible, in order:
1. **Plugin baseline** (embedding bank, merged LoRA, LightTAE), so the experiments run in the live UI too.
2. **Custom Forcing on LongLive** (`plugins/rtg-character`), ablated one piece at a time:
   - a. **KV anchors:** prefill 1–4 reference latents (the source + best gallery views, all derived from the one image) as clean frames into an enlarged sink. Uses the same generator call LongLive's re-cache already makes.
   - b. **Sink re-positioning:** rotate the anchor keys' temporal RoPE so they stay just behind the window, instead of 480 frames back. A one-liner thanks to RoPE composition; this attacks the root cause.
   - c. **DVA:** amplify anchor-subject values when the ArcFace EMA of recent chunks drops. Masks are precomputed at onboarding.
   - d. **ACG:** a second attention call without anchors, extrapolated (κ ≈ 4 in the paper).
   - e. **Timestep gating:** anchors / DVA only at the later denoising steps.
   - Each step is measured on identity (ArcFace vs source), **pose deviation and responsiveness** (to catch freezing), and fps.
   - Expected cost: +10–30% per chunk (anchors' attention, ACG, drift measurement), i.e. ~13–15 fps steady before the Phase 3 speed work.
3. **Face-crop R2V** as a cheap comparison and fallback.
4. **Experimental:** a "task-vector" merge of Phantom-1.3B or RefAlign-1.3B (their weights minus Wan-1.3B's) into LongLive, so the causal model learns to read in-context reference frames. Cheap to try, uncertain.
5. **Later (Phase 5), only if the above plateaus:** a character LoRA from the gallery; a Lynx-style ArcFace ID-adapter trained for Wan 1.3B; a StreamingSwap-style real-time face-lock.

## Sources

- MiniMax H3: [model card](https://huggingface.co/MiniMaxAI/MiniMax-H3), [GitHub](https://github.com/MiniMax-AI/MiniMax-H3), [discussion #91](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/91), [Runware guide](https://runware.ai/docs/models/minimax-h3/guides/reference-driven-consistency), [Atlas Cloud](https://www.atlascloud.ai/blog/tips/minimax-h3-reference-to-video)
- Custom Forcing: [arXiv 2610.02914](https://arxiv.org/abs/2610.02914), [HTML](https://arxiv.org/html/2610.02914), [project page](https://gustn9609.github.io/custom-forcing/)
- Lynx: [arXiv 2509.15496](https://arxiv.org/abs/2509.15496), [GitHub](https://github.com/bytedance/lynx), [HF](https://huggingface.co/ByteDance/lynx), [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Sang_Lynx_Towards_High-Fidelity_Personalized_Video_Generation_CVPR_2026_paper.pdf), [project](https://byteaigc.github.io/Lynx/)
- Stand-In: [arXiv 2508.07901](https://arxiv.org/abs/2508.07901), [HF](https://huggingface.co/BowenXue/Stand-In)
- Phantom: [arXiv 2502.11079](https://arxiv.org/abs/2502.11079), [Phantom-Wan-1.3B (MLX port)](https://huggingface.co/mlx-community/Phantom-Wan-1.3B), [ComfyUI node](https://docs.comfy.org/built-in-nodes/WanPhantomSubjectToVideo)
- Concat-ID: [arXiv 2503.14151](https://arxiv.org/abs/2503.14151); RefAlign: [arXiv 2603.25743](https://arxiv.org/pdf/2603.25743), [RefAlign-1.3B](https://huggingface.co/gudaochangsheng/RefAlign-1.3B)
- Chronos: [arXiv 2611.05893](https://arxiv.org/html/2611.05893); large facial-angle identity: [arXiv 2603.21299](https://arxiv.org/pdf/2603.21299)
- Streaming: [StreamingSwap arXiv 2610.26681](https://arxiv.org/abs/2610.26681), [StreamAvatar](https://arxiv.org/html/2512.22065v1), [Knot Forcing](https://arxiv.org/html/2512.21734v2), [FreqForcing](https://arxiv.org/html/2607.27110v1), [Deep Forcing](https://arxiv.org/html/2512.05081v1), [Focused Forcing](https://neurips.cc/virtual/2026/poster/148676), [Self-Forcing](https://github.com/guandeh17/Self-Forcing)
- Infra: [ComfyUI-WanVideoWrapper](https://comfy.org/cloud/supported-nodes/ComfyUI-WanVideoWrapper), [Wan ecosystem KB](https://nathanshipley.github.io/banodoco-kb/kb/wan/index.html)
