# Does ComfyUI help? — Decision

**Verdict: ComfyUI is not the real-time runtime. It is the character-prep lab**, used for reference images, the character-LoRA dataset, offline quality references and quick visual experiments. The streaming pipeline runs in its own process (Daydream Scope in WSL2, with our `rtg-character` plugin).

## What is installed (checked 2026-11-29)

- Comfy Desktop 1.1.10 → ComfyUI v0.46.3, Python 3.13.12, torch 2.12.1+cu130, native Windows.
- Venv: `C:\Users\fohy2\AppData\Local\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\.venv`
- Acceleration libs in that venv: `comfy_kitchen` ✔, `onnxruntime` ✔. Triton ✘, SageAttention ✘, flash-attn ✘, xformers ✘, TensorRT ✘.
- Models (`...\Comfy-Desktop\ComfyUI-Shared\models`): LTX-2.5 22B distilled int8 (20 GB) + Gemma-4 12B text encoder int8 (14 GB); MiniMax H3 FL2V/Ref2V int8 (19.5 GB each) + Qwen3-VL 32B encoders (~14.5 GB); Qwen-Image 2.1 int8 (6.8 GB); SAM 3.1.
- Custom nodes worth knowing: `comfyui-frame-interpolation` (RIFE etc.), `comfyui_nvidia_rtx_nodes` (RTX Video Super Resolution), `comfyui-videohelpersuite`, `comfyui-kjnodes`.

## Why it is not the runtime

1. **Wrong execution model.** ComfyUI runs a whole graph per queued prompt and hands back results when nodes finish. Streaming AR generation needs a *persistent loop* that keeps the model, the KV cache and the text embeddings resident between ~0.5–1 s chunks, emits frames as soon as each chunk is decoded, and accepts prompt changes mid-stream. Custom nodes holding global state can fake this, but we would be fighting the framework on every feature (pacing, cancellation, prompt switching).
2. **No frame transport.** ComfyUI has no paced frame output (WebRTC/NDI/Spout). Livepeer's [ComfyStream](https://docs.livepeer.org/v2/developers/build/ai-and-agents/realtime-ai/comfystream/overview) adds one, but it is Linux-only and built around per-frame image workflows (StreamDiffusion-style), not a causal video model with a KV cache.
3. **The models it has are the wrong class.** LTX-2.5 and MiniMax H3 are bidirectional *clip* models. Even on an RTX 5090, LTX-2.5 takes ~17–22 s for 121 frames at 960×544 ([source](https://lmsysorg.mintlify.app/cookbook/diffusion/LTX/LTX2.5.md)), i.e. ~0.25–0.3× real time; MiniMax H3 is several times slower ([source](https://ai-muninn.com/en/blog/ltx25-vs-minimax-h3-rtx5090)). Here they also don't fit: 20 GB + 14 GB of int8 weights against 16 GB VRAM and 31 GB system RAM means streaming weights over PCIe every step. LTX-2.5 is marketed with "better support for autoregressive models", but no streaming entry point was published at the time of this research.
4. **Stack mismatch.** We chose WSL2 for the runtime (Triton, flash-attn/flashinfer, NVFP4 kernel builds). ComfyUI here is native Windows without those libs.
5. **VRAM contention.** Both processes on one 16 GB card do not fit. Never run ComfyUI and the real-time pipeline at the same time.

## Where it does help

| Use | How |
|---|---|
| **Character references** | Qwen-Image 2.1 (already installed) makes each character's neutral-pose, medium-shot reference at the stream's aspect ratio (576×320 and 320×576). |
| **Character-LoRA dataset** | Qwen-Image 2.1 edit gives 30–60 consistent stills of the character (angles, expressions, poses, same outfit). LTX-2.5 I2V gives 10–20 short clips of the character doing the action vocabulary. MiniMax H3 Ref2V is also installed and reference-driven, but check its territorial license first. Training happens in ai-toolkit, not ComfyUI. |
| **Quality ceiling** | Render offline LTX-2.5 I2V clips of each character doing each action. This shows how far the real-time output is from a "slow but good" result, on both identity and action following. |
| **Face tools** | ReActor (installed) is useful for offline face-lock experiments before deciding whether a real-time face-lock is worth its cost. |
| **Fast eyeballing** | Optional: kijai's ComfyUI-WanVideoWrapper ships Self-Forcing keyframe-to-video workflows ([example](https://www.runcomfy.com/comfyui-workflows/self-forcing-autoregressive-keyframe-to-video-generation)), useful to sanity-check "start from an image" quality before coding it. Not installed. |
| **Post-processing reference** | The RIFE and RTX VSR nodes are the same building blocks the runtime will call directly (RIFE for 16→24/32 fps, RTX VSR as an optional display upscaler). |
| **Kernel source** | `comfy_kitchen` (ComfyUI's kernel package) provides the FP8/NVFP4 kernels ComfyUI uses on RTX 50 cards on Windows. Fallback source for sm_120 FP4 GEMMs if the LightX2V / fouroversix builds fail. |

## How it is driven (since Phase 1)

- `scripts/comfy_headless.ps1` starts the Desktop install's ComfyUI **headless on 127.0.0.1:8189**. It uses the shared model folders, a scratch user dir and database (`%LOCALAPPDATA%\rtg-comfy-headless`, so the Desktop app's settings are untouched), and writes output to `characters/`. Stop it before any real-time run.
- `tools/comfy_client.py` (stdlib only) builds API graphs equivalent to the bundled `image_qwen_image_2_1_t2i` / `_image_edit` templates, minus the optional prompt-enhancer branch. It uploads images, queues, waits, and returns output paths. It runs from WSL, since mirrored networking reaches Windows `localhost`.
- Measured on the 5070 Ti, Qwen-Image 2.1 int8:
  - text-to-image at 960×1728, 30 steps: **~20 s** (33 s with cold model load)
  - single-image edit at 960×1728, 25 steps: **~30 s**
- ComfyUI on Windows reports output subfolders with backslashes; the client normalises them.

## Revisit if

- ComfyUI ships a native streaming/AR execution mode, or
- LTX publishes a causal/streaming LTX-2.5 variant that is small enough for 16 GB.
