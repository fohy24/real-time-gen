# Environment

## Machine (checked 2026-11-29)

| | |
|---|---|
| GPU | RTX 5070 Ti 16 GB (GB203, Blackwell **sm_120**), PCIe 5.0, driver 617.14 |
| VRAM in use at idle | **~1–4 GB** depending on open apps (Wallpaper Engine, Brave, Steam, Spotify, NVIDIA overlay, Electron apps): 4.2 GB at first check, 1.6–2.7 GB during the Phase 0 runs |
| CPU / RAM | Ryzen 7 7800X3D (8C/16T, has an RDNA2 iGPU) / 31 GB |
| Disk | C: ~217 GB free |
| Windows | 11 Home 26200 |
| CUDA on Windows | Toolkit 13.2; VS 2022 Community 17.13 |
| WSL | 2.6.3, kernel 6.6.87. **`Ubuntu-24.04`** (default distro, user `fohy2`), installed 2026-11-29 after the old `Ubuntu` lost its disk; 22 GB RAM / 16 GB swap / mirrored networking via `C:\Users\fohy2\.wslconfig`. `docker-desktop` distro also present |
| ComfyUI | Desktop 1.1.10 → v0.46.3, torch 2.12.1+cu130, Python 3.13 (see [comfyui.md](comfyui.md)) |
| ai-toolkit | ostris/ai-toolkit at `C:\git\projects\ai-toolkit` (commit b69b983, 2026-10-27), native Windows with its own venv. Used for character LoRAs on Wan2.1-T2V-1.3B |

## VRAM hygiene

The real-time pipeline needs roughly 6–12 GB. 4.2 GB in use at idle leaves too little margin.
- Before a session: pause Wallpaper Engine, quit Steam, and turn off hardware acceleration in browsers you don't need. Keep one browser tab for the viewer.
- **Better:** plug the monitor into the motherboard's video output (7800X3D iGPU). Windows and desktop apps then render on the iGPU, leaving nearly all 16 GB for compute. The catch: games on that monitor would also go through the iGPU unless you switch back.
- Never run ComfyUI and the real-time pipeline at the same time.

## What is installed (Phase 0, 2026-11-29)

| Where (WSL) | What |
|---|---|
| `~/src/scope` | Daydream Scope v0.2.5 (`2aced4de`), its own uv venv: torch 2.9.1+cu128 (sm_120), flash-attn 2.8.3, SageAttention 2.2.0, triton 3.5.1, torchao 0.15, peft 0.18.1 |
| `~/src/scope/frontend/dist` | Built UI (Node 24 LTS in `~/.local/node`) |
| `~/.daydream-scope/models` | 30 GB: Wan2.1-T2V-1.3B, UMT5-XXL FP8 encoder, VACE 1.3B, LongLive-1.3B, MemFlow, Reward-Forcing, LightTAE/TAE/LightVAE; RIFE v4.25 (`RIFE/flownet.pkl`, 21 MB, `scripts/wsl/download_rife.sh`) |
| `~/src/rtg-bench/.venv` | Identity harness: insightface 2.1 (buffalo_l), onnxruntime-gpu 1.32 + CUDA 13 libs, torch 2.9.1, transformers |
| `~/src/rtg-pose/.venv` + `models/` | Action scorer (Phase 4): MediaPipe 1.2.3 on the CPU, with `pose_landmarker_heavy.task` (31 MB) and `face_landmarker.task` (4 MB) from MediaPipe's model storage. Set up by `scripts/wsl/07_pose_env.sh`; needs the system package `libgles2` (installed as root) |
| `~/bench.sh`, `/tmp/ib.sh` | Copies of `scripts/wsl/bench.sh` and `identity_batch.sh` with LF line endings (recreate `/tmp/ib.sh` after a reboot) |

### Day-to-day

Start the Scope server (then open `http://localhost:8000` in Windows; on first launch, choose **Run Locally**):
```powershell
wsl.exe -d Ubuntu-24.04 --cd /home/fohy2/src/scope -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/fohy2/.local/bin/uv run daydream-scope
```
Run a benchmark (the result lands in `bench/runs/<tag>.*`):
```powershell
wsl.exe -d Ubuntu-24.04 -- /home/fohy2/bench.sh --pipeline longlive --width 320 --height 576 --vae lighttae --merge-builtin-lora --seconds 30 --tag my_run
```
**In the UI, use our plugin pipeline "RTG Character".** In the graph: add Pipeline → RTG Character, add a Sink, connect the pipeline's video output to the Sink, then Run.

It runs at bench speed: merged LoRA, LightTAE, text encoder streamed from RAM, FP8 hidden. Identity is anchored on the whole start chunk (`sink_acg_cache`), and clothing/scene prompts get a transition window. It starts from the character's own image. Defaults: character `mara`, 320×576. The first load encodes the action vocabulary; later loads use `characters/<id>/embeds/`.

Type prompts like this:
- **Actions** play once. She lets go of the pose ("uncrosses her arms …") and returns to a lively neutral stance.
  - Short commands work best: "wave", "laugh", "look to the left", "cross your arms", "clap your hands", "point to the left", "shrug", "drink some coffee", "scratch your head", "nod twice".
  - Plain commands like these get captions measured to work (the action library, 90% performed). Add detail ("wave with your left hand") and your own words are used.
  - A nod doesn't show: the model can't do it at this framing.
- **Holding:** "keeps waving" holds the action until the next prompt. "stop" ends it.
- **Clothing and scene** persist until changed: "wearing a red leather jacket", "in a sunny park". The change takes about 4–5 s.
- **Repeating:** send the same text again to repeat an action.
- **Free text** the library doesn't know ("do a little dance", "look surprised", "you're freezing") goes through the **LLM director**: Qwen2.5-1.5B on the CPU rewrites it into a caption (~0.4 s; cached per character in `characters/<id>/llm_captions.json`, so repeats start at once). Without its model or venv it's off and the rule-based rewrite is used.

**Control page** (action buttons, a text box, keyboard shortcuts), served by the plugin while it's loaded: open `http://localhost:8090` in Windows.
- Keys: 1–9 and 0 = wave … shrug, D drink, H scratch head, W keep waving, Esc stop; J/S/G = jacket, denim shirt, sunglasses; P/B = park, beach. Typing in the text box disables the keys.
- A click works like a send from Scope's prompt box and is picked up before the next chunk. Scriptable too: `curl -d '{"text":"wave"}' localhost:8090/command`.
- Load param `control_port` (0 = off).

**OBS via NDI:**
1. In WSL, once: the NDI SDK library. Running these scripts accepts the NDI SDK license; check that you agree first.
   - `scripts/wsl/08_ndi_llm_downloads.sh`, then the SDK's installer (it shows the license);
   - then `scripts/wsl/09_install_libndi.sh` as root.
   - Done 2026-12-01: libndi 6.4.0 in `/usr/local/lib`.
2. On Windows:
   - install NDI Tools (the NDI runtime and Access Manager) and the DistroAV plugin for OBS;
   - in **NDI Access Manager → Remote Sources**, add `127.0.0.1`. NDI's mDNS discovery doesn't reach out of WSL here; unicast to localhost works with mirrored networking.
3. In Scope's graph editor, set up the NDI output:
   - add a second **Sink** node, set its mode to **NDI** and give it a name (e.g. `rtg-character`);
   - connect RTG Character's video output to it too, and keep the browser sink;
   - OBS then lists the stream as `<COMPUTER> (rtg-character)` under an NDI source.
   - Scope only feeds NDI through such a sink node in graph mode; the generic `output_sinks` parameter got 0 frames there.
   - The plugin paces the sender with a jitter buffer at the stream's own rate (`ndi_out.py`): 31.2 fps, no gaps over 100 ms, ~0.75 s behind the generator. Scope's stock sink clocks at a fixed 29.97 fps against our 32 and would fall behind and drop frames.
   - `tests/ndi_check.py` tests the sender from WSL and `tests/ndi_recv.py` the receiving end. `scripts/wsl/p4_live_extras.sh` runs it live.

The plugin is installed editable from this folder (code changes apply on server restart):
```powershell
wsl.exe -d Ubuntu-24.04 --cd /home/fohy2/src/scope -- /home/fohy2/.local/bin/uv pip install --python /home/fohy2/.cache/uv/environments-v2/daydream-scope-cp3.12.8-fb698a292c0a5f17/bin/python -e /mnt/c/git/projects/real-time-gen/plugins/rtg-character
```
The built-in browser pane of the Claude app cannot complete WebRTC to the WSL server, so watch the stream in a normal Windows browser. Scope's stock "LongLive" pipeline in the UI still keeps the text encoder on the GPU and the LoRA unmerged (slower, tight on VRAM).

### Gotchas found in Phase 0

- **Quoting:** `wsl.exe ... bash -c '...'` lets the *outer* shell expand `$VAR` and `$(...)`, and the Windows PATH it inherits contains parentheses. Put anything non-trivial in a script under `scripts/wsl/` and run it with `tr -d "\r" < script > /tmp/x.sh && bash /tmp/x.sh`, since Windows-written files may have CRLF line endings.
- **`uv run download_models -p <id>`** finds no artifacts (the CLI never imports the pipeline registry). Use `scripts/wsl/download_models.py <id> ...` instead.
- **insightface installs CPU-only `onnxruntime`**, which shadows the GPU build. `06_bench_env.sh` swaps it for `onnxruntime-gpu[cuda,cudnn]`.
- **`pkill -f <pattern>`** run through `wsl.exe bash -c` matches its own command line and kills itself. Use `pgrep -af` first, or kill by PID.
- **Scope's resident text encoder oversubscribes VRAM** on 16 GB. The driver silently pages to system RAM (GPU at 100% but ~80 W). The bench parks it (`--te-mode bank`, the default).
- **Scope's FP8 option is 3.5× slower** on sm_120 (torchao eager). Don't use it.
- **Scope hard-cuts every stream at ~4.2 min** (latent frame 1021): the RoPE table has 1024 positions, and the stream restarts as a new random video. The `rtg-character` identity layer extends the table to 16384.
- **Desktop GPU load moves fps by about ±1**: Wallpaper Engine, video playback and browsers drew ~100 W and ~20% SM during the Phase 2 sweeps. Compare speeds interleaved in one process (`plugins/rtg-character/tests/speed_ab.py`).
- **Plugin editable installs with setuptools fail on /mnt/c** (egg-info "Operation not permitted"); the plugin uses hatchling.

## WSL2 setup (done in Phase 0; kept for rebuilds)

### 1. Replace the broken distro
Nothing could be recovered: only the registration and an icon file remained.
```powershell
wsl --unregister Ubuntu
```
```powershell
wsl --install -d Ubuntu-24.04
```

### 2. `.wslconfig`
Create `C:\Users\fohy2\.wslconfig` (none exists today), then run `wsl --shutdown`:
```ini
[wsl2]
memory=22GB          # leave ~9 GB for Windows; model loading and RIFE need host RAM
swap=16GB
networkingMode=mirrored   # WebRTC/NDI between WSL and Windows without NAT trouble
```

### 3. Inside Ubuntu
```bash
nvidia-smi                      # must show the 5070 Ti. The driver comes from Windows: NEVER install a Linux NVIDIA driver in WSL
sudo apt update && sudo apt install -y build-essential git git-lfs ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
# CUDA toolkit is only needed to build kernels (NVFP4, flash-attn). Use NVIDIA's "wsl-ubuntu" repo, not the generic one:
#   https://developer.nvidia.com/cuda-downloads  → Linux → x86_64 → WSL-Ubuntu
```

### 4. Scope, models, UI, identity harness
Scripts in `scripts/wsl/`, run in order. `01` runs as root; the rest run as your user:

| Script | Does |
|---|---|
| `01_base_packages.sh` | build-essential, git, git-lfs, ffmpeg, python3-dev, libgl1 |
| `02_user_tools.sh` | uv, `~/src`, `~/models` |
| `03_scope_install.sh` | clone Scope + `uv sync --group dev`, then print torch/kernel availability |
| `download_models.py longlive memflow reward-forcing` | model files (~30 GB); run with Scope's `uv run python` |
| `05_frontend.sh` | Node 24 LTS (checksum-verified) into `~/.local/node`, then `npm ci && npm run build` |
| `06_bench_env.sh` | identity-harness venv |
| `07_pose_env.sh` | action-scorer venv (MediaPipe) + its two models; first `apt-get install -y libgles2` as root |
| `bench.sh` / `sweep_phase0.sh` / `identity_batch.sh` / `frame_strips.sh` | benchmarks, identity scoring, frame strips |

Scope pins Python ≥ 3.12 and torch 2.9.1 from the cu128 index, which supports sm_120. Plugins install with `uv run daydream-scope install <git-url>`.

### Rules
- Keep code, venvs, the HF cache and model files on the WSL ext4 disk (`~/`), **not** `/mnt/c/...`. Cross-filesystem reads are slow.
- Copy any model you need from `C:\Users\fohy2\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models` into WSL once. Don't read it live from `/mnt/c`.
- This project folder (`C:\git\projects\real-time-gen`) holds docs, benchmark results and plugin source. The runtime checkout lives in WSL.
