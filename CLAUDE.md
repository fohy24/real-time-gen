# CLAUDE.md

Real-time **character** video on a single RTX 5070 Ti 16 GB (Blackwell sm_120). The character's actions follow the prompt live, and its identity must hold. Read `README.md` first, then `docs/status.md` (the current status, phase by phase), then `docs/roadmap.md` for the current phase.

- Decisions are fixed in docs/status.md: character streaming with prompt-driven actions and identity retention, latency over quality, personal/research licensing, runtime in WSL2. Don't reopen them unless the user does.
- **Single-image contract** ([docs/characters.md](docs/characters.md)): the input is ONE image of the character. Everything else is derived from it. Extra images (the gallery) or a LoRA may improve identity but must never be required. Test character: `mara` (synthetic); the user's own photo comes later.
- Base is LongLive 1.3B in Daydream Scope. Identity layer: reference sink, sink RoPE re-index, `{CHAR}` text anchor, character LoRA, drift guard. Action layer: prompt compiler, embedding bank, KV re-cache, idle fallback.
- ComfyUI (native Windows) and ai-toolkit (`C:\git\projects\ai-toolkit`) are **offline only**: character references, LoRA dataset and training. Never run them alongside the real-time pipeline or a benchmark (VRAM, timing).
- The runtime (Scope + `plugins/rtg-character`) lives in WSL2 `Ubuntu-24.04` at `~/src`. Keep models and venvs on ext4, not `/mnt/c`.
- Real time = generated frames/s ≥ content fps (16 for Wan2.1). RIFE raises display fps, not throughput.
- Every speed change is gated on identity (ArcFace median drop ≤ 0.03 over ≥ 3 seeds) and action success (drop ≤ 10 points). Record every measurement in `bench/results.md`, and mark estimates as estimates.

## Operating notes (learned in Phase 0)

- Benchmarks: `wsl.exe -d Ubuntu-24.04 -- /home/fohy2/bench.sh --tag <tag> ...` (a copy of `scripts/wsl/bench.sh`). Identity: `identity_batch.sh`. Table: `python bench/summarize.py`.
- Known-good fast config: `--pipeline longlive --vae lighttae --merge-builtin-lora --steps 1000,667,333` (BF16, text encoder parked by default), 320×576. That gives ~20.7 fps steady with the identity layer on a quiet desktop (Phase 3). The plugin's defaults are the same (plus a 3-frame re-cache on user sends).
- **Never** leave Scope's UMT5 text encoder resident on the GPU (oversubscription: the GPU sits at 100% at ~80 W and crawls), **not even during load**: Scope's LongLive moves it onto the GPU in `__init__` (a 10.3 GiB load peak). Load inside `embedding_bank.text_encoder_on_cpu()`; the plugin and the bench (`--te-mode bank`) do. **Never** use Scope's built-in FP8 (3.5× slower on sm_120); FP8 only with `torch.compile`, per-row.
- `wsl.exe ... bash -c '...'` expands `$VAR`/`$(...)` in the outer shell: wsl.exe hands its arguments to the login shell, so even PowerShell single quotes don't protect them (a `P=...; ... $P/...` one-liner ran with `$P` empty and waited forever). Put logic in `scripts/wsl/*.sh` and strip CRLF (`tr -d "\r"`) before running.
- Single 30 s runs vary by about ±0.1 in identity score. Don't rank configs on one rollout.
- Desktop load moves speed a lot: a YouTube video plus Wallpaper Engine made the same code ~18% slower (580 → 680–800 ms per chunk, even stepping up mid-run). Compare speed only interleaved in one process (`plugins/rtg-character/tests/speed_ab.py`, `regress_ab.py`), never across runs hours apart, and note the desktop's idle GPU load (`nvidia-smi`: util, power, memory used).
- Character runs: `--character mara --session /mnt/c/git/projects/real-time-gen/bench/session_v1.json --seconds 120` (start image = the package's `ref_320x576.png`; `--r2v-every N` re-sends it as VACE R2V). Score with `identity_batch.sh --ref .../characters/mara/source.png`, then `bench/motion.py` and `bench/analyze_run.py`.
- **Never report identity without pose deviation + responsiveness** (`bench/motion.py`): a frozen stream (pose dev ~0.33, responsiveness ~1.0) scores the *best* identity.
- ComfyUI is driven headless (`scripts/comfy_headless.ps1`, port 8189, via `tools/comfy_client.py`). Stop it (close its terminal tab) before any stream run.

## Identity layer (Phase 2)

- Code: `plugins/rtg-character/src/rtg_character/` (`identity.py` = anchors / RoPE follow / DVA / ACG / gating; `drift.py` = ArcFace sidecar in the rtg-bench venv; `pipeline.py` = Scope pipeline `rtg-character`). The bench imports it from source.
- Bench: `--id-preset <name>` (presets in `identity.py` `PRESETS`) plus `--id-set key=value` overrides. Sweeps: `scripts/wsl/sweep_phase2.sh` (env SEED, PRESETS, EXTRA, SUFFIX). Tables: `python bench/compare_runs.py <tags>` (`--group --seeds 42,43,44 "tag_s{seed}"` for means). Action frames: `bench/action_strips.py <tag>` (rtg-bench venv).
- With every feature off and `fast_rope` off, the hooked attention is bit-identical to stock (`plugins/rtg-character/tests/check_identity.py --equiv-only`), so Phase 1a runs are valid stock baselines. With `fast_rope` on (the default since Phase 3) it differs by rounding (mean 0.003).
- Stock Scope hard-cuts the stream at latent frame 1021 (~4.2 min: the RoPE table runs out, a brand-new random video starts). The identity layer extends the table to 16384; any 10-min run needs it.
- Anchors are built at onboarding: `tools/onboard_character.py --id <id> --anchors source[,gallery keys]` (GrabCut subject masks per token); `--face-ref` builds the face-crop R2V reference.
- Plugin install into Scope's env (editable, hatchling; setuptools' egg-info step fails on /mnt/c): `uv pip install --python ~/.cache/uv/environments-v2/daydream-scope-*/bin/python -e /mnt/c/git/projects/real-time-gen/plugins/rtg-character`, then restart the server.
- The plugin's prompt path:
  - `director.py`: one-shot actions plus neutral return, persistent clothing/scene slots, command → caption rewrite.
  - `streaming_encoder.py`: new prompts in 0.18 s. **Never** move the whole UMT5 encoder to the GPU mid-stream: it takes 4–12 s and spills into host RAM. Blocks go through two fixed GPU buffers (event-synchronised). Don't allocate per-block tensors on the side stream: the CPU queues all 24 blocks before the GPU frees any, and that pool held ~3.8 GiB that the main stream could not reuse.
  - Soft switch: no KV re-cache when an action runs out.
  - Clothing/scene transitions: drop the body sink tokens for 6 chunks, then `refresh_body_sink`. They work with any `follow` preset once `head_tokens.npy` exists. The default is `sink_acg_cache` (whole-frame anchoring; flat over 10 min). Head-only anchoring (`head_acg_cache`) drifted −0.057 over 10 min, so don't make it the default without a 10-min run.
  - Test it headless with `tests/run_plugin.py` (a timeline of UI sends).
  - Scope delivers prompts two ways, and the plugin must handle both: the graph editor sends a new `prompts` list; the stream page's prompt box sends a `transition` (`target_prompts`) and leaves `prompts` unchanged. `run_plugin.py --ui stream|graph` reproduces each. Only testing the graph path is how the "stuck in neutral" bug got through.
- Long background jobs: `grep` in a pipeline buffers until the job ends, so watch for result files or the final line, not progress lines. Check RSS (`ps -o rss`) if a run takes far longer than expected; a runaway loop looks like a leak.

## Speed (Phase 3)

- Plugin defaults:
  - 3 denoising steps (1000/667/333);
  - `recache_frames=3` on user sends;
  - `fast_rope`, `index_mirror`, `lean_kv` on (`IdentityConfig`). The last two are bit-identical to stock; `fast_rope` differs by rounding only.
- **Headless numbers measure generation only.** That covers `run_plugin.py`, the bench and `speed_ab.py`. What a viewer gets comes from `tests/webrtc_e2e.py` via `scripts/wsl/e2e_stream.sh`, which starts Scope and runs WebRTC client sessions. Never run it while the user's server is up. Live claims need that number.
- **Scope never throttles the pipeline.** It queues each chunk (24–30 frames) and silently drops what doesn't fit, while playback drains the queue at the plugin's `frame_rate` (≤ 16). The plugin paces itself on that queue (`pipeline.py` `_pace_wait`, found via the caller frame). Its log line every 10 s gives generated fps, waits and estimated drops. Test toggles: `rtg_pacing=false`, `rtg_honor_steps=true`.
- **The stream page sends its own step list.** It falls back to `[1000, 750, 500, 250]`, not the schema default, whenever the stream is built in the graph editor. The plugin maps that stock list to its own steps and logs it; any other list is honoured.
- **RIFE x2 runs inside the plugin** (`rife.py`; load param `interpolation`, on by default, off automatically without the weights). It delivers 32 fps from 16 generated and doubles `frame_rate`.
  - Weights: Scope's `rife` artifact, via `scripts/wsl/download_rife.sh`.
  - Interpolation spans chunk borders: each chunk becomes exactly 24 frames.
  - Don't put Scope's RIFE graph node after it. That node does 12 → 23 frames per chunk, plays at its measured rate, and hides the playback queue from the pacing.
  - Headless: `run_plugin.py --interpolation`. Cost: `tests/rife_check.py`.
- **STUN:** the plugin drops Scope's default STUN server at registration (`plugin.py`). From WSL it times out and delayed every stream start by 5 s. `RTG_KEEP_STUN=1` keeps it.
- The plugin warms up at load: two throwaway chunks plus one streamed encode, then it resets `first_call`. The first chunk then takes 0.65–0.84 s instead of 3–13 s; the first frame arrives 0.90 s after the offer, end to end. Pass `warmup=False` to skip it.
- `tests/run_plugin.py` writes `<tag>_vram.json`: load and stream peaks, the whole-GPU peak (nvidia-smi once a second), first-chunk ms, sustained fps. Use `--no-smi` / `--no-warmup` for clean A/Bs.
- Whole-GPU VRAM includes the desktop (2.6–3.5 GB here). The ≤ 12 GB target counts it.
- **CUDA graphs (`graphs.py`, load param `cuda_graphs`, on by default since 2026-12-01; `cuda_graphs=false` for eager):**
  - **Piecewise:** one graph segment per transformer layer; ACG's two SageAttention calls run eagerly between segments. Sage's sm_120 kernel is not captured at all: replay returns garbage even on the capture's own inputs (`tests/graph_attn_check.py`, SageAttention #392). flash-attn 2 and SDPA replay exactly but are 1.3–1.7× slower at our shapes, so they are not used.
  - Captured at load: the warm-up runs 3 extra chunks to fill LongLive's window. That gives 3 graphs (a chunk's first step that rolls the window; the rewrite used by later steps, the t=0 cache pass and the re-cache; the rewrite before the sink starts shifting), ~0.6 s, ~356 MiB pool.
  - **Nothing per-call may be baked in.** The latents, timestep (as float64), prompt, RoPE table, sink-follow rotation and ACG weight come from static buffers (`Recorder` = `IdentityState.graph` during capture). The index tensors and the CPU mirror are written after each replay. Cross-attention K/V are recomputed inside the graph, never read from Scope's cache.
  - **Eager fallback** (`GraphRunner._plan` returns None): the first 4 chunks, VACE, clothing/scene transitions (body tokens dropped), anchors, head-only presets. A new feature in the hooked attention must either take its per-call values from `st.graph` buffers or make `_plan` refuse; a GPU read (`.item()`) or a host→GPU tensor inside the captured path breaks the capture.
  - **Bit-identical to eager:** `tests/graph_check.py` (deferred eager / eager / graphs, same sends). `tests/kv_update_check.py` pins the plugin's KV-cache update to Scope's. Each layer now writes its K/V cache right after its attention (`kv_write_now`), not after the last layer: same output, 0.4 GB less held during a forward.
  - Profile after Phase 3: the GPU is busy 86% of a steady chunk (521 of 609 ms), not 27% idle as before the sync removal. Graphs recover most of the idle; past that, speed has to come from less GPU work (fused elementwise ops, FP8 GEMMs).
- **Never hand Scope GPU frames that its other threads must copy.** Scope's WebRTC sender calls `.cpu()` on each queued CUDA frame from its own thread, on the default stream. That copy waits behind everything the pipeline has queued. With CUDA graphs that was up to a whole forward per frame, and playback fell to ~20 fps with 70+ stalls. The plugin returns uint8 frames in pinned host memory inside Scope (`host_output`; Scope's own conversion, same bytes). Watch for the same trap on the input side (`_frame_array_to_gpu`) if video input is ever used.
- **Onset is queue-bound, not chunk-bound.** With pacing, a command waits for the content already committed ahead of it (queued frames, cushion, chunk in progress: ~0.8–1.5 s) before its switch chunk shows. CUDA graphs made the switch chunk ~10% faster and the onset didn't move. The same happened in Phase 3 with the 3-frame re-cache. Trimming that content would shorten it, but **the user rejected any visible cut** (2026-12-01: it reads as the motion jumping backwards). Don't propose dropping, skipping or fast-forwarding displayed frames.

## Action layer (Phase 4)

- **Measure actions with the pose scorer, not by eye:**
  - `scripts/wsl/phase4_actions.sh` (env PREFIX, SEEDS, TIMELINE, SECONDS_, PLUGIN_ARGS) runs the plugin headless, then ArcFace, `bench/pose_track.py` (MediaPipe on the CPU, venv `~/src/rtg-pose`) and `bench/action_score.py`.
  - A/B variants: `scripts/wsl/phase4_ab.sh "<prefix>|<run_plugin args>" ...`.
  - The scorer agrees with eye judgments (72% vs 70% on the Phase 3 runs). Check new signatures on frames (`bench/frames_at.py --pose`).
- **Test with commands as typed** ("wave", "cross your arms"), not the session's full captions. Through the old director's bare rewrite ("waves"), typed commands got 40% where the captions got 72%. The action library (`director.py` `LIBRARY`) maps plain commands to measured captions: 90%. Detailed commands keep the user's words.
- **The model can't nod** at this framing (stock LongLive neither). Pointing ends up pointing up at the side: her hand is already at the frame edge.
- **Release captions must describe the motion** ("uncrosses her arms and drops both hands down to hang loosely at her sides"). A re-cache alone doesn't release a pose. A full 12-frame re-cache adds nothing over 3 frames and costs +0.8 GiB.
- **Clothing changes:**
  - Colour tracking (`bench/look_track.py`) misses an open jacket at the frame's edge and a pale background, so judge from frame sheets (`scripts/wsl/p4k_sheets.sh`).
  - Acted changes (`act_changes`, default on): replacing tops come out as real garments (15/15).
  - Acted outerwear (`outerwear_keep_anchor`) is put on with the old anchor in place; the transition window opens after the act. Re-anchoring on the act's mid-motion frames left the sweater grainy, and with no window at all the jacket faded.
  - Scene changes stay morphs.
  - **A scene change drops and re-anchors only the background tokens** (`scene_tokens=background`; head/body/background split from `head_tokens.npy` + `anchors/source_tokens.npy`). Dropping the body too for the 6-chunk window let the sweater's texture harden: grainy in 3/3 seeds before, clean in 3/3 after.
  - Re-anchoring from a re-encoded decoded frame (`refresh_mode=reencode`) also removes the grain, but it freezes a half-formed background, so scene refreshes always copy the newest frames' K/V.
- **Pointing points up** at this framing: only "raises …" moves the arm (`bench/point_angle.py`: forearm ~80° up). Level-arm captions left the arms down (0/18). Treat it like the nod, a framing limit.
- **The LLM director** (`llm.py` + `llm_worker.py`, venv `~/src/rtg-llm`, model `~/models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf`) only rewrites free-text actions, never the stream's first two chunks: the starting prompt shapes the identity sink. A rewrite runs ~0.4–0.8 s, and the command waits for it (≤ `llm_timeout_s`). `tests/llm_check.py` needs no GPU. Its cache (`characters/<id>/llm_captions.json`) carries across runs, so delete it for clean A/Bs of the LLM itself.
- **Control page** (`control.py`, port 8090, 127.0.0.1 only): its commands go through `queue_command` → `_is_new_command` → `__call__`, the same path as a prompt-box send. `tests/control_check.py` tests it without Scope; `webrtc_e2e.py --control-url` sends a timeline through it.
- **NDI:** Scope feeds hardware outputs only through graph sink *nodes* (`sink_mode: ndi`). Every sink node also gets a WebRTC track, so a client must offer one recvonly video transceiver per sink node (the browser does; `webrtc_e2e.py --ndi-sink` too).
  - The node gets each chunk's 24 frames in a burst. `ndi_out.JitterPacer` holds ~24 frames and sends at the measured arrival rate: 0 gaps over 100 ms. A 12-frame target still underran.
  - Scope's own sink is clocked at a fixed 29.97 fps, below our 32.
  - Scope 0.2.5 bug, patched in `ndi_out.py`: graph queues start at 30 frames and are replaced on the first chunk when the chunk doesn't fit (ours: 24 frames → target 48). The hardware sink thread kept polling the replaced queue, and sent 0 frames.
- **Onset end to end** is ~1.8 s (send → visible movement, `scripts/wsl/phase4_e2e.sh`; A/B with `scripts/wsl/p5_e2e_ab.sh`); the model's part is ~0.5 s and the rest is content committed ahead (see Speed). Pacing lives in `prepare()`, so a send is seen within 10 ms. Waiting inside `__call__` held the old parameters for a whole chunk.
- **Live sends make e2e runs content-dependent:** a send lands at a different chunk position from run to run, so the same action is a different sample. Compare onsets paired by action over ≥ 2 rounds, not as one median.
- **Write long-job logs to `/mnt/c` or `~`, not `/tmp`:** WSL stops the distro when no process runs, and `/tmp` goes with it.
- **Don't edit plugin code while queued runs start new seeds:** each seed imports the source when it starts. An attribute read before `__init__` set it crashed three seeds in Phase 4. `python -m py_compile` and `tests/director_check.py` (no GPU) catch most of it first.
