# real-time-gen

Real-time, prompt-controlled **character video** on a single consumer GPU (RTX 5070 Ti, 16 GB), with open models.

You type a command ("wave", "cross your arms", "drink some coffee", "wearing a red leather jacket", "in a sunny park"). The character acts it out within about a second, in an endless stream at 32 displayed fps. The character stays recognisably the same person throughout. Stock streaming video models lose the face within a minute.

It is a plugin for [Daydream Scope](https://github.com/daydreamlive/scope) built on [LongLive 1.3B](https://github.com/NVlabs/LongLive) (causal Wan2.1). The plugin adds three things:
- a training-free **identity layer**;
- an **action layer** that turns short commands into captions the model follows;
- a set of **speed fixes** that keep everything above real time on a 16 GB card.

This release ships one test character, **Mara**. She is synthetic: generated with Qwen-Image 2.1, not a real person. Every number below was measured on her.

> Status: research code, working end to end on the author's machine. Expect hardcoded paths and rough edges (see [Known limitations](#known-limitations)). Issues and PRs are welcome.

Demo:

https://github.com/user-attachments/assets/1c445b1f-259a-4d4e-b859-370cf8ffd441



## What it does, measured

All on an RTX 5070 Ti with a normal desktop running, at 320×576 (vertical). Full protocols and every run: [bench/results.md](bench/results.md).

| | Target | Measured |
|---|---|---|
| Generated frames/s, sustained | ≥ 16 (Wan's content rate) | **~22 fps** headless, **18.4 fps** inside Scope |
| Displayed frames/s | 24 | **31 fps** received in the browser (RIFE x2 in the plugin), 0 stalls |
| Time to first frame | < 1.5 s | **0.9 s** after the WebRTC offer |
| Actions performed (10 typed commands, pose-scored) | ≥ 70% | **90%** (27/30). The miss is "nod": the model can't nod at this framing |
| Identity: ArcFace vs the reference image, median | ≥ 0.60 | **0.60–0.66**, flat over 10 minutes. Stock LongLive: ~0.28, falling to 0.15 by minute 2 |
| Identity: worst 5% of chunks | ≥ 0.45 | 0.46–0.51 |
| Command → visible movement, end to end | ≤ 1.5 s | 1.8 s median (the model's part is ~0.5 s; the rest is already-queued playback) |
| Peak VRAM, this process | ≤ 12 GB with the desktop | ~8.4 GiB |

## How it works

```
 typed command ──► director (action library, release, LLM rewrite for free text)
                     │  "{CHAR}, waves at the camera …, {SCENE}"
                     ▼
 embedding bank (UMT5 streamed block by block from pinned RAM, cached per prompt)
                     ▼
 LongLive 1.3B (12-frame chunks, KV cache, 3 denoising steps, LightTAE, CUDA graphs)
   + identity layer: start image kept as a sink, RoPE re-positioned so it never fades,
     anchor-contrast guidance on that sink (also when the cache is written)
                     ▼
 RIFE x2 in the plugin ──► Scope (WebRTC to the browser, NDI to OBS)
```

- **Identity layer** ([docs/identity-research.md](docs/identity-research.md), `identity.py`):
  - **The problem:** LongLive keeps its first chunk as a permanent "sink", but its rotary position stays at frame 0, so attention to it fades as the stream moves on.
  - **The fix:** the plugin re-rotates the sink so it always sits just behind the attention window, and boosts each query's attention share on it (anchor contrast guidance).
  - **Result:** no training, about +9% per chunk, and identity flat over 10 minutes.
- **Action layer** (`director.py`):
  - **Captions:** plain commands map to captions measured to work; typed as-is, commands got 40%, through the library 90%.
  - **Release:** hand poses are let go of explicitly before a lively neutral stance.
  - **Clothing changes** are acted out ("puts on a red leather jacket") and kept.
  - **Scene changes** re-anchor only the background.
  - **Free-text commands** the library doesn't know get a caption from a small local LLM on the CPU (Qwen2.5-1.5B via llama.cpp).
- **Speed:**
  - **CUDA graphs** run piecewise around SageAttention (bit-identical output, +9% fps).
  - **The text encoder** never sits on the GPU: it's streamed block by block, ~0.18 s per new prompt.
  - **Fewer steps:** 3 denoising steps, LightTAE decoding, merged LoRA.
  - **Pacing** against Scope's playback queue, so no frames are silently dropped.
  - **Frames are handed over in pinned host memory**, so the WebRTC sender never waits on the GPU.

Design notes and the reasoning behind each choice: [docs/architecture.md](docs/architecture.md), [docs/roadmap.md](docs/roadmap.md) and [docs/status.md](docs/status.md) (status, phase by phase).

## Requirements

- **NVIDIA GPU with ≥ 16 GB.** Developed on an RTX 5070 Ti (Blackwell, sm_120). Other cards should work but aren't tested; speed will differ.
- **Windows 11 + WSL2** (Ubuntu 24.04) is the tested setup. Plain Linux should work with path changes.
- ~22 GB RAM for WSL, ~40 GB disk for models and environments.
- Node 24 (for Scope's UI), [uv](https://github.com/astral-sh/uv).

## Setup

The runtime lives in WSL at `~/src`: Scope, venvs and model weights on ext4. This repo can sit on the Windows side. The scripts assume `/mnt/c/git/projects/real-time-gen`, so adjust `P=` at their top if your clone is elsewhere.

```bash
# inside WSL, from the repo
sudo bash scripts/wsl/01_base_packages.sh   # build tools, git-lfs, ffmpeg
bash scripts/wsl/02_user_tools.sh           # uv, ~/src, ~/models
bash scripts/wsl/03_scope_install.sh        # clones Daydream Scope into ~/src/scope and syncs it (tested at v0.2.5)
bash scripts/wsl/04_download_models.sh longlive   # LongLive 1.3B, Wan2.1 VAE, UMT5, VACE, LightTAE (~30 GB)
bash scripts/wsl/download_rife.sh           # RIFE weights for 32 fps display
bash scripts/wsl/05_frontend.sh             # builds Scope's UI
bash scripts/wsl/06_bench_env.sh            # identity harness (insightface, needed for scoring and onboarding)

# install the plugin into Scope's environment (editable; code changes apply on restart)
cd ~/src/scope
uv pip install --python "$(ls -d ~/.cache/uv/environments-v2/daydream-scope-*/bin/python)" \
    -e /mnt/c/git/projects/real-time-gen/plugins/rtg-character
```

Optional:
- `07_pose_env.sh`: the MediaPipe action scorer (benchmarks only).
- `08_ndi_llm_downloads.sh` + `10_llm_env.sh`: the LLM director for free-text commands. Without it, the plugin falls back to rule-based rewriting.
- `09_install_libndi.sh`: NDI output for OBS (accept the NDI SDK license first).

[docs/environment.md](docs/environment.md) has the full machine setup and the gotchas found along the way.

## Run it

```bash
cd ~/src/scope && uv run --no-sync daydream-scope
```

Open `http://localhost:8000`, choose **Perform**, set the pipeline to **rtg-character**, and press Play. The first load takes about a minute: it encodes the action vocabulary, warms up and captures the CUDA graphs. Then type commands in the prompt box:

- **Actions** play once and return to a neutral stance: `wave`, `laugh`, `look to the left`, `cross your arms`, `clap your hands`, `shrug`, `drink some coffee`, `scratch your head`. Use `keeps waving` to hold one, `stop` to end it.
- **Clothing and scene** persist until changed: `wearing a red leather jacket`, `in a sunny park`.
- **Free text** (`do a little dance`) goes through the LLM director if it's installed.

A control page with buttons and keyboard shortcuts runs at `http://localhost:8090` while the pipeline is loaded. NDI output for OBS is described in [docs/environment.md](docs/environment.md).

Always pass `--no-sync`. Without it, uv re-checks Scope's lockfile on every start, and a GitHub hiccup can then stop the server from starting.

## Tests and benchmarks

The plugin's tests live in [`plugins/rtg-character/tests/`](plugins/rtg-character/tests).

**No GPU needed:**
- `director_check.py`: command parsing and captions.
- `llm_check.py`: the LLM director.
- `control_check.py`: the control page.

**GPU, headless:**
- `run_plugin.py`: drives the pipeline with a timeline of commands, exactly as Scope builds it. It writes a video and per-chunk stats to `bench/runs/`.
- `check_identity.py --equiv-only`: the hooked attention, with every feature off, matches stock LongLive bit for bit.
- `graph_check.py`: CUDA graphs against eager, bit for bit.
- `kv_update_check.py`, `speed_ab.py`.

**End to end through Scope:**
- `webrtc_e2e.py`, via `scripts/wsl/e2e_stream.sh`. It acts as a WebRTC client and measures what a viewer receives.

**The action protocol:** `scripts/wsl/phase4_actions.sh` runs 3 seeds of typed commands, then scores ArcFace identity, pose tracks and actions. A speed change counts as a regression if the identity median drops by more than 0.03 or action success drops by more than 10 points.

Never benchmark while another GPU app (Scope's own server, ComfyUI, a game) is running: speed moves ~18% with desktop load.

## Repository layout

```
plugins/rtg-character/  the Scope plugin: pipeline, identity layer, director, CUDA graphs, RIFE, LLM, control page, NDI
  tests/                headless harness, end-to-end WebRTC client, equivalence and A/B tests
bench/                  benchmark + identity/pose/action scoring; results.md holds every measurement; runs/ the per-run CSV/JSON
characters/mara/        the test character: one source image + everything derived from it (start frame, masks, prompts, gallery)
tools/                  character onboarding (one image -> package), ComfyUI client
scripts/wsl/            numbered setup scripts and the benchmark/test drivers
docs/                   research, architecture, roadmap, status, environment
CLAUDE.md               working notes for AI coding agents (also a dense summary of the gotchas)
```

## Known limitations

- **Tested on one machine.** The paths in `scripts/wsl/*.sh` and some docs are hardcoded (`/mnt/c/git/projects/real-time-gen`, `/home/<user>`).
- **One character.** Mara's package was made offline from one generated image ([docs/characters.md](docs/characters.md)). The tooling in `tools/onboard_character.py` builds the same package from any single image, but there's no UI for it in this release.
- **Some actions are beyond the model at this framing.** It can't nod, and pointing ends up pointing up. A laugh lowers the identity score (eyes shut).
- **Onset is 1.8 s, not the targeted 1.5 s.** The gap is playback already queued ahead. Trimming it was rejected because it visibly cuts the motion.
- **Pinned to Daydream Scope v0.2.5.** The plugin patches a few Scope internals (an NDI sink-queue bug, the STUN default, frame hand-over) that may move in later versions.

## License and third-party terms

This repository is licensed under **[CC BY-NC-SA 4.0](LICENSE)**: share and adapt for non-commercial purposes, with attribution, under the same terms.

It builds on, and downloads, components with their own terms. Check each before use:
- **[Daydream Scope](https://github.com/daydreamlive/scope):** CC BY-NC-SA 4.0.
- **LongLive 1.3B weights:** unclear. The Hugging Face card says CC BY-NC-SA 4.0; the GitHub README says Apache 2.0.
- **Wan2.1, VACE:** Apache 2.0.
- **insightface `buffalo_l`** (used for identity scoring and onboarding): its models are for non-commercial research only.
- **Qwen2.5 / Qwen3-VL:** Apache 2.0.
- **SageAttention, RIFE, MediaPipe:** their own repositories' licenses.
- **NDI SDK:** NDI's license, accepted at install.

Mara is synthetic: generated with Qwen-Image 2.1, not a real person.

## Acknowledgements

[LongLive](https://github.com/NVlabs/LongLive) (NVIDIA), [Daydream Scope](https://github.com/daydreamlive/scope), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [SageAttention](https://github.com/thu-ml/SageAttention), [RIFE](https://github.com/hzwer/ECCV2022-RIFE), [insightface](https://github.com/deepinsight/insightface), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [llama.cpp](https://github.com/ggml-org/llama.cpp) / [llama-cpp-python](https://github.com/abetlen/llama-cpp-python), and the Custom Forcing, Knot Forcing and StreamAvatar papers, whose inference-time ideas the identity layer rebuilds ([docs/identity-research.md](docs/identity-research.md)).
