# Landscape: open real-time video generation (snapshot 2026-11-29)

What exists, what it needs, and whether it fits a 16 GB RTX 5070 Ti. Published numbers are the authors' own and were measured on the GPU named. The "5070 Ti estimate" column is ours, scaled from those numbers, and is unverified until Phase 0 measures it.

**Scaling rule used:** the 5070 Ti has ~0.42× the tensor throughput of an RTX 5090 (1406 vs 3352 AI TOPS) and 0.5× the memory bandwidth (896 vs 1792 GB/s). It sits roughly at 0.6–0.7× of an RTX 4090 for diffusion workloads.

## 1. The two families

- **Causal / autoregressive (AR) streaming models.** A bidirectional teacher (usually Wan2.1) is distilled into a causal student that emits short chunks (typically 3 latent frames = 12 video frames) in 2–4 steps, reusing a KV cache of past frames. The first frame arrives after one chunk (~0.5–1 s) and the video can run indefinitely. Self-Forcing → Causal-Forcing, LongLive, RewardForcing, MemFlow, Rolling Forcing, Krea Realtime, StreamDiffusionV2. **This is our family.**
- **Bidirectional clip models.** LTX-2.5, MiniMax H3, Wan 2.2 and similar generate a whole clip at once. Nothing plays until the clip is done, and they are too slow on this card (see [comfyui.md](comfyui.md)).
- **World models** (Waypoint, Matrix-Game, LingBot-World) are AR models driven by keyboard and mouse actions instead of text. They are real-time on consumer GPUs today, but they are not text-steerable I2V.

## 2. Candidates

| Project | What it is | Base / size | Starts from an image? | Published speed (GPU) | VRAM | 5070 Ti estimate | License | Role here |
|---|---|---|---|---|---|---|---|---|
| **[Daydream Scope](https://github.com/daydreamlive/scope)** | Real-time video app/server. WebRTC UI, REST API, plugin system (pluggy). Outputs NDI/Spout/Syphon/OSC, plus MIDI, DMX and MCP. | Hosts LongLive, StreamDiffusionV2, Krea Realtime, RewardForcing, MemFlow. Plugins: Causal-Forcing, Waypoint, LTX-2, Maxine SR | Yes, via VACE "extension (I2V)" | Press release: 15–25 fps | 24 GB recommended | Runs; speed depends on pipeline | README: CC BY-NC-SA 4.0 (pyproject says MIT, which conflicts) | **Phase 0–1 host** |
| **[LongLive](https://github.com/NVlabs/LongLive)** (NVIDIA) | Frame-level AR model with frame sink, short window and KV re-cache for prompt switching | Wan2.1-T2V-1.3B | Yes, via Scope VACE extension | 20.7 fps (H100). In Scope + VACE at 368×640, 4 steps, SageAttention: **22.3 fps, 539 ms/chunk, 13.2 GB** (RTX 5090); I2V extension **22.5 fps, 14.6 GB** ([paper](https://arxiv.org/html/2602.14381)) | 13–15 GB at 368×640 | ~9–11 fps at 368×640 BF16. Needs ~1.6× more for 16 fps | Apache-2.0 code | **Primary model** |
| **[Self-Forcing](https://huggingface.co/gdhe17/self-forcing)** | The original chunk-wise AR distillation | Wan2.1-T2V-1.3B | Via KV prefill (community ComfyUI workflows) | 17 fps (H100), ~10 fps (RTX 4090) at 832×480 | 24 GB official; less with quantization | ~6–7 fps at 480p, ~12–15 fps at 320p | check | Alternate |
| **[LightX2V Self-Forcing FP8/NVFP4](https://huggingface.co/lightx2v/Self-Forcing-NVFP4)** | Quantized Self-Forcing, 4 steps, LightTAE decoder | Wan2.1-1.3B | — | "Approaching real-time" on RTX 5090; targets RTX 50-series | CPU offload available | Source of FP8/NVFP4 kernels and configs | Apache-2.0 | **Speed toolkit** (Phase 2) |
| **[Causal-Forcing](https://github.com/daydreamlive/scope-causal-forcing)** | Successor to Self-Forcing | Wan2.1-T2V-1.3B | T2V only per README | 17 fps (H100), ~10 fps (RTX 4090) | "20+ GB" | Similar to Self-Forcing | Apache-2.0 | Alternate |
| RewardForcing, MemFlow | Wan 1.3B AR variants, built into Scope | Wan2.1-1.3B | Via VACE | — | — | Similar to LongLive | check | Phase 4 comparison |
| **[StreamDiffusionV2](https://github.com/chenfengxu714/StreamDiffusionV2)** | Streaming system with rolling KV, sink and StreamVAE. MLSys 2026 best paper | Wan2.1 1.3B / 14B | Video-to-video focus | 64.5 fps (1.3B, 4×H100) | — | Single-GPU numbers not published | Apache-2.0 | Reference for system tricks |
| Krea Realtime | Self-Forcing distillation of Wan 14B | 14B | Via VACE | 11 fps (B200); 16.2 fps at 320×576 (H100) | 32 GB+ | Does not fit | — | ✘ |
| **[LongLive-2.0](https://github.com/NVlabs/LongLive/blob/main/LongLive2.0/README.md)** | NVFP4 AR long video | Wan2.2-TI2V-5B | I2V only in training configs so far | GB200, diffusion only: 24.8 fps BF16, 29.7 fps NVFP4 4-step, 45.7 fps NVFP4 2-step at 720p; 19.4 GB | NVFP4 build documented for sm_100. `CUDA_ARCHS=120` mentioned but unvalidated | Unknown. Possible at 480p with NVFP4 | Apache-2.0 code; NVIDIA Open Model License weights | **Stretch** (Phase 4) |
| **[Overworld Waypoint 1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B)** | Image-started world model driven by keyboard/mouse; no text prompt | 1B, TAEHV decoder | Yes (starter image) | 720p: 56 fps (RTX 5090), 72 fps with fp8; ~30 fps (RTX 3090, int8). 360p tier: 60 fps on laptop GPUs | small | Very likely real-time at 360p and maybe 720p | Apache-2.0 weights; GPL-3.0 Scope plugin | ✘ for the character goal (no text-driven actions) |
| Matrix-Game 3.0 | World model | 5B / 28B | Yes | 40 fps at 720p with a multi-GPU setup | large | ✘ | Apache-2.0 / MIT (conflicting) | ✘ |
| MotionStream | I2V with motion-track control | Wan-based | Yes | 29 fps (H100) | — | — | CC BY-NC-SA | Later idea (motion control) |
| [FlashDreams](https://github.com/NVIDIA/flashdreams) (NVIDIA) | Serving library for AR video: KV cache, CUDA graphs, ring attention | Self-Forcing, Causal-Forcing, Causal Wan2.2 and others | — | 2.12× Self-Forcing speedup (GB300) | 80 GB tested | ✘ as-is | Apache-2.0 | Read for optimization ideas |
| [ComfyStream](https://docs.livepeer.org/v2/developers/build/ai-and-agents/realtime-ai/comfystream/overview) | ComfyUI as a live frame processor | per-frame workflows | — | 15–30 fps | — | — | — | ✘ (see comfyui.md) |
| LTX-2.5 / MiniMax H3 | Bidirectional A/V clip models (already in ComfyUI) | 22B / large | Yes | LTX-2.5: 6.8 s for 10 s of 720p (2×GB200); ~17–22 s for 121 frames at 960×544 (RTX 5090) | > 16 GB | ✘ far below real time | Revenue-conditional / territorial | Offline quality reference |

## 3. Supporting pieces

- **Tiny VAE decoders.** [TAEHV](https://github.com/madebyollin/taehv) (`taew2_1` for Wan 2.1, `taehv1_5` used by Waypoint) and LightX2V's LightTAE decode far faster than the full Wan VAE at a small quality cost. Mandatory: the full VAE decode would eat a large share of the frame budget.
- **Attention.** SageAttention (used in the 22.3 fps LongLive measurement) and FlashAttention 2.
- **Quantization on Blackwell consumer (sm_120).** FP8 W8A8 (TorchAO) is well supported. NVFP4 is the big lever but immature on sm_120: LightX2V's NVFP4 card targets RTX 50, LongLive-2.0's `fouroversix` build is documented for sm_100, and Waypoint's NVFP4 path needs flashinfer, which is Linux-only. This is one reason we run on WSL2.
- **Frame interpolation.** RIFE (Practical-RIFE) turns 16 generated fps into 24/32 displayed fps.
- **Display upscaling (optional).** NVIDIA RTX Video Super Resolution / Maxine SR. Scope has a Maxine plugin (Windows-only).

## 4. Characters and identity in streaming models (added for goal rev. 2)

Real-time *character* work splits into **audio-driven avatars** (talking and listening) and **pose- or text-driven animation**. No open project found does text-driven character actions with locked identity in real time on a consumer GPU.

| Project | Base | Driven by | Identity mechanism | Speed (GPU) | Weights | Use for us |
|---|---|---|---|---|---|---|
| **[Knot Forcing](https://arxiv.org/html/2512.21734v2)** (HumanAIGC) | Wan2.1-T2V-1.3B, 4 steps, chunk 3, window 6 | Streaming control signals (pose/audio); text control unclear | Reference image VAE-encoded, **KV cached as a global anchor** + sliding window; "temporal knot" overlap averaging; reference RoPE index "runs ahead" and is re-cached at inference | 17.5 fps throughput, reported in the paper's table next to LongLive 20.7 and Self-Forcing 15.4 (GPU not stated) | Not found ([project page](https://humanaigc.github.io/knot_forcing_demo_page)) | **Closest recipe** to ours. Reported VBench subject consistency 94.05 vs LongLive 91.80 vs Self-Forcing 84.97 on portraits (from a summary; unverified) |
| **[StreamAvatar](https://arxiv.org/html/2512.22065v1)** | Wan2.2-TI2V-5B, 3 steps | **Audio only** (text control disabled) | **Reference sink** (4-frame sink + 6-frame rolling KV); **RAPR** positional cap. Found that a sink alone drifts because of RoPE decay. RAPR is trained, not training-free | Real time with 1.2 s latency on 2× H800 | Not found | The insight about RoPE decay drives our sink re-index experiment |
| [StreamChar](https://arxiv.org/html/2605.25659) | joint audio-video DiT + LLM orchestrator | Transcript (speech) | Identity across chunks as a stated objective | Real time on 1× H100 | Not found | Idea: LLM "director" above the generator |
| [LiveAnimate](https://huggingface.co/papers/2608.11745) | 14B | Pose | Long-form stability | Real time (datacenter) | "Coming soon" | ✘ size |
| [Live Avatar](https://arxiv.org/pdf/2512.04677) (Alibaba Quark) | Wan 14B | Audio | Long-horizon (> 10,000 s claimed) | 20 fps on 5× H800 | Yes, Apache-2.0 | ✘ size; reference for audio later |
| [JoyStreamer-Flash](https://arxiv.org/pdf/2512.11423) | block-wise AR | Audio | Minute-scale identity stability | 16 fps, single GPU | check | Out of scope (audio) |
| [FreqForcing](https://arxiv.org/html/2607.27110v1) | Self-Forcing (Wan2.1-1.3B) | Text | **Training-free** spectral self-anchoring; shifts sink/anchor RoPE indices next to the window | +16.5 % latency | Code not found | Training-free sink re-index is the part we borrow. Its own table shows LongLive at 60 s with the best subject consistency (97.78 vs 97.27 FreqForcing vs 96.53 Self-Forcing) |
| [DySink](https://arxiv.org/html/2605.21028) | Wan2.1-1.3B (DMD + LoRA tuning) | Text | Dynamic sinks with a gate against **"sink collapse"** (content snapping back to the sink frames) | — | [code](https://github.com/yebo0216best/DySink) | Names our main identity-vs-motion risk. The gate is trained |
| MemFlow (in Scope) | Wan2.1-1.3B | Text | Adaptive memory for long-range consistency | — | in Scope | Compare against LongLive in Phase 1 |
| [StreamingSwap](https://arxiv.org/pdf/2610.26681) | — | — | Real-time streaming face swap | — | check | Candidate for the optional face-lock |

**LoRA status.** Scope's `docs/lora.md` lists `longlive`, `reward-forcing`, `memflow` and `streamdiffusionv2` as compatible with **Wan2.1-T2V-1.3B LoRAs**, loaded from `~/.daydream-scope/models/lora`. Each adapter takes a `scale` and a `merge_mode` such as `permanent_merge`, and incompatible-shape LoRAs are rejected at load time (PR #1028). Only *style* LoRAs are documented. Nothing was found showing an *identity* LoRA trained on base Wan 1.3B transferring to a distilled causal model. That is our experiment.

**LongLive internals that matter here:**
- The first chunk is a **permanent sink** ("these tokens are permanently retained in the KV cache"). The paper's ablation uses window 9 + sink 3 latent frames.
- Prompt switching uses **KV re-cache** from the most recent window of generated frames under the new prompt.
- FP8 gives 24.8 fps on an H100.
- The weights license is unclear: the HF card says CC BY-NC-SA 4.0; the GitHub README says Apache 2.0 since 2025-11-01.

## 5. Takeaways

1. No project runs text-steerable, identity-locked character streaming on a 16 GB card out of the box. The closest base is **LongLive in Scope**: a permanent first-chunk sink, KV re-cache for prompt switching, and 1.3B LoRA support.
2. The published recipe for identity in streaming is a **reference KV anchor + short window + positional fix**, usually with training (Knot Forcing, StreamAvatar). We rebuild the inference-time parts: prefilled reference sink, sink RoPE re-index, drift guard and re-anchor. A **character LoRA** stands in for the training step.
3. On a 5070 Ti, LongLive should do ~9–11 fps at 368×640 in BF16. Reaching ≥16 fps needs ~1.6× more, from resolution, FP8/NVFP4, 3 steps, CUDA graphs and a tiny VAE. Speed changes must be gated on identity, since 3 steps and FP4 cost face detail first.
4. VRAM is as tight as speed: 13–15 GB peak on the 5090 versus ~12 GB free here. Offloading the text encoder is required, and the embedding bank makes that free for vocabulary actions.
5. Face size limits identity at ~360p. Use medium shots or a vertical 320×576 frame for a single character.

## Sources

- Scope: [GitHub](https://github.com/daydreamlive/scope), [HF README](https://huggingface.co/daydreamlive/scope/blob/main/README.md), [launch PR](https://www.businesswire.com/news/home/20251106860538/en/Daydream-Launches-Scope-and-Expands-StreamDiffusion-with-SDXL-Support-Advancing-the-Open-Source-Real-Time-AI-Video-Ecosystem), plugins: [causal-forcing](https://github.com/daydreamlive/scope-causal-forcing), [overworld](https://github.com/daydreamlive/scope-overworld), [ltx-2](https://github.com/daydreamlive/scope-ltx-2), [maxine-sr](https://github.com/daydreamlive/scope-maxine-sr)
- VACE for AR streaming, including the RTX 5090 LongLive numbers: [arXiv 2602.14381](https://arxiv.org/html/2602.14381)
- LongLive: [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/91a1610c6ed9e02d33f826b46f472b92-Abstract-Conference.html); LongLive-2.0: [README](https://github.com/NVlabs/LongLive/blob/main/LongLive2.0/README.md), [project page](https://research.nvidia.com/labs/eai/publication/longlive-2.0/), [arXiv 2605.18739](https://arxiv.org/abs/2605.18739), [NVFP4 checkpoint](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B-NVFP4-S2)
- Self-Forcing: [HF](https://huggingface.co/gdhe17/self-forcing), [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html); LightX2V: [GitHub](https://github.com/ModelTC/LightX2V), [Self-Forcing-NVFP4](https://huggingface.co/lightx2v/Self-Forcing-NVFP4), [FP8](https://huggingface.co/lightx2v/self-forcing-fp8)
- StreamDiffusionV2: [GitHub](https://github.com/chenfengxu714/StreamDiffusionV2), [arXiv 2511.07399](https://arxiv.org/html/2511.07399v2)
- Rolling Forcing: [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/935151cc6cb5d8b6816133b75233775a-Paper-Conference.pdf); MotionStream: [arXiv 2511.01266](https://arxiv.org/pdf/2511.01266)
- FlashDreams: [docs](https://nvidia.github.io/flashdreams/main/), [project](https://research.nvidia.com/labs/sil/projects/flashdreams/main.html)
- Waypoint: [HF blog](https://huggingface.co/blog/waypoint-1), [1.5-1B](https://huggingface.co/Overworld/Waypoint-1.5-1B), [1.5-1B-360P](https://huggingface.co/Overworld/Waypoint-1.5-1B-360P)
- Matrix-Game 3.0: [HF](https://huggingface.co/Skywork/Matrix-Game-3.0); LingBot-World: [arXiv 2601.20540](https://arxiv.org/html/2601.20540)
- ComfyStream: [Livepeer docs](https://docs.livepeer.org/v2/developers/build/ai-and-agents/realtime-ai/comfystream/overview)
- LTX-2.5: [HF](https://huggingface.co/Lightricks/LTX-2.5), [VentureBeat](https://venturebeat.com/technology/ltx-2-5-can-generate-a-10-second-ai-video-from-an-image-in-just-6-8-seconds-on-nvidia-superchips-and-its-open-weights), [SGLang cookbook (RTX 5090 timing)](https://lmsysorg.mintlify.app/cookbook/diffusion/LTX/LTX2.5.md); MiniMax H3: [Comfy docs](https://docs.comfy.org/tutorials/video/minimax/minimax-h3), [license notes](https://rits.shanghai.nyu.edu/ai/minimax-ships-h3-weights-with-the-us-and-eu-excluded/), [RTX 5090 comparison](https://ai-muninn.com/en/blog/ltx25-vs-minimax-h3-rtx5090)
- Tiny VAE: [TAEHV](https://github.com/madebyollin/taehv)
- Character / identity streaming: [Knot Forcing](https://arxiv.org/html/2512.21734v2) ([demo](https://humanaigc.github.io/knot_forcing_demo_page)), [StreamAvatar](https://arxiv.org/html/2512.22065v1), [StreamChar](https://arxiv.org/html/2605.25659), [LiveAnimate](https://huggingface.co/papers/2608.11745), [Live Avatar](https://arxiv.org/pdf/2512.04677), [JoyStreamer-Flash](https://arxiv.org/pdf/2512.11423), [FreqForcing](https://arxiv.org/html/2607.27110v1), [DySink](https://arxiv.org/html/2605.21028), [Disen-Forcing](https://arxiv.org/pdf/2611.02822), [identity-aware streaming supervision](https://arxiv.org/pdf/2610.26681), [memory for AR video (survey)](https://arxiv.org/pdf/2609.28466)
- LoRA in Scope: [docs/lora.md](https://raw.githubusercontent.com/daydreamlive/scope/main/docs/lora.md), [issue #922](https://github.com/daydreamlive/scope/issues/922); LongLive weights: [HF card](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B)
