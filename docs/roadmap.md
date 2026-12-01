# Roadmap

Each phase ends with measured numbers in [`bench/results.md`](../bench/results.md). Don't move on without them. When an exit criterion can't be met, use the phase's "if blocked" line instead of pushing harder.

Order matters:
- **Identity comes before speed.** Whether identity holds at all is the bigger unknown, and identity choices (VACE vs prefill, LoRA) change the speed and VRAM picture.
- **Speed comes before action polish.** LongLive's prompt switching already gives basic action control.

## Phase 0: Environment, baseline, metrics

**Status: done 2026-11-29** ([results](../bench/results.md)).
- LongLive BF16 + LightTAE + merged LoRA + parked text encoder: **17.0 fps steady** at 576×320 and 320×576, switch chunk 1.22 s, warm time to first frame 0.61 s, ~10 GB whole-GPU peak.
- Scope's resident text encoder and its FP8 option are both traps on this card.
- Identity self-consistency (text anchor only) scores 0.29–0.57, with about ±0.1 run-to-run variance.

1. Repair WSL: the existing `Ubuntu` distro has lost its disk (see [environment.md](environment.md)). Add `.wslconfig`, uv and the CUDA toolkit.
2. Install Daydream Scope in WSL2 and open the UI from the Windows browser.
3. Run built-in **LongLive** text-to-video at 576×320, 320×576 and 368×640. Record fps, chunk p50/p95, time to first frame and peak VRAM. Repeat for MemFlow and RewardForcing.
4. Build the bench harness: frame capture from the stream, SCRFD + ArcFace face similarity, DINOv2 crop similarity, and a per-chunk CSV log.

**Exit:** a baseline performance table for this card, and the identity harness producing a per-chunk similarity curve.
**If blocked** (out of memory): free VRAM (close desktop apps, or move the monitor to the iGPU), offload the text encoder.

## Phase 1: Stock character stream

**Status: mostly done 2026-11-29** ([results](../bench/results.md#phase-1-results-2026-11-29-test-character-mara-one-start-image)).
- The single-image path works: Mara's one image starts a 16 fps stream.
- **Stock identity decays within ~60 s, even without actions** (median 0.41–0.48 → 0.14–0.17 over 2 min).
- Re-sending the reference as VACE R2V stops the decay but pulls the pose back: every chunk = frozen; every 4th chunk = identity ~0.43 held and 4/6 actions done.
- Still open: the offline LTX-2.5 quality-ceiling clips (step 4), a VLM action judge, and the other two pipelines (MemFlow, RewardForcing) under the same protocol.

1. **Test character (done):** **one** synthetic character, `mara`, per the user (2026-11-29). Your own single photo comes later, once the pipeline is stable.
   - She is onboarded through the **single-image path** ([characters.md](characters.md)): `source.png` → derived `ref_320x576.png`, `ref_face.npy`, `{CHAR}`/`{SCENE}`.
   - Plus an optional 24-view gallery synthesized from the same image with Qwen-Image 2.1 edit. ArcFace similarity to the source is 0.55 (profiles) to 0.94.
   - Vertical 320×576 only, since Phase 0 showed it matches horizontal speed with better identity.
2. **Action vocabulary (done):** [`bench/session_v1.json`](../bench/session_v1.json). The original list (sit down, stand up, walk forward, turn around) doesn't fit a waist-up static shot, so it is now: wave, nod, laugh, look left, arms crossed, clap, point left, shrug (large), plus drink, scratch head (harder). Each runs 4 s after an 8 s idle, looped. Pronoun-neutral, so it works for any character.
3. Run LongLive with **VACE extension (I2V)** from each reference. Script a session: idle → 10 actions with switches every 4 s → idle, and loop it for 10 minutes.
   - Use the Phase 0 config: BF16, LightTAE, merged LoRA, parked text encoder, **320×576** (576×320 for comparison).
   - First check that `merge_and_unload()` still routes VACE hints when VACE is loaded. The wrapper order is LoRA → VACE → base.
   - Extend `bench/scope_bench.py` to read the session script (actions + durations) and to accept the start image (`--first-frame`).
   - Run **≥ 3 seeds per character**. Phase 0 showed ±0.1 identity variance between rollouts.
4. Measure:
   - identity curve (median, p5, trend from minute 1 to minute 10)
   - action onset latency
   - action success, judged by you or a VLM against the prompt
   - snap-back rate
5. Compare LongLive, MemFlow and RewardForcing, and horizontal vs vertical framing.
6. Calibrate the README identity thresholds against these results.

**Exit:** chosen model + orientation + framing, plus baseline identity and action numbers. Speed is not required yet.

## Phase 2: Identity layer (`plugins/rtg-character`)

**Status: done 2026-11-30, except the median target** ([results](../bench/results.md#phase-2-results-2026-11-29-identity-layer-pluginsrtg-character)).
- **Kept configuration** (`sink_acg_cache`, the plugin default):
  - LongLive's sink re-positioned to stay 9 latent frames behind the current chunk (RoPE "follow").
  - ACG on the sink, including the cache-writing passes.
  - RoPE table of 16384 frames, which removes Scope's hard cut at ~4.2 min.
  - No extra anchor: the one start image is all it uses.
- **Numbers:**
  - 3 seeds × 2 min: ID median 0.567, p5 0.437 (stock 0.277 / 0.105), responsiveness 1.48 (stock 1.24).
  - 10 min: median 0.579, p5 0.448, trend −0.004; the same actions as stock, still at minute 9.
  - Speed: +9% per chunk vs stock (13.9 fps steady in the interleaved A/B).
- **Exit check:**
  - Met: no trend over 10 min; p5 at target; ≥ 8 fps; action success the same as Phase 1.
  - Not met: median 0.579 vs 0.60. Laughs (~0.39) and occlusions such as the mug drag the median down.
- **Plugin `rtg-character`** works in Scope:
  - Registered in the server, loadable from the graph UI, and checked end to end headless (`tests/run_plugin.py`: 0.588 / 0.48 over 60 s).
  - It pre-encodes the action vocabulary, with a disk cache in `characters/<id>/embeds/`.
  - Not yet seen streaming: the in-app browser can't complete WebRTC to WSL.
- **Tried and rejected:**
  - (a) extra anchors with fixed positions (no gain);
  - multi-view anchors (worse identity, framing drift);
  - (c) DVA at gain ~2.6 (oversaturated colours);
  - (e) timestep gating (no gain on average);
  - (f) face-crop R2V (halo, flicker);
  - a stronger ACG blend.
  - (g), the Phantom/RefAlign merge, was not run: it needs a 3–6 GB download, and identity is close to target without it.
- **If the median must reach 0.60:**
  - a milder, face-only DVA on top of `sink_acg_cache`;
  - the character LoRA (layer 4 below);
  - the Phantom/RefAlign task-vector merge.
  - Each must be measured on the same protocol.

The plan as executed (a–g) and the original layers:

First, make the plugin match the Phase 0 bench, so the live UI runs at bench speed:
- embedding bank with the text encoder parked
- built-in LoRA merged at load
- LightTAE as the default decoder
- Scope's FP8 option hidden or disabled

Today the UI path keeps the encoder resident, which risks VRAM oversubscription.

Then add one layer at a time and keep each only if it improves the identity curve **without hurting responsiveness or action success**. Phase 1 showed a frozen stream scores the best identity.

**Plan revised after the identity research** ([identity-research.md](identity-research.md) §5). Everything is training-free and works from the one image. The core is **Custom Forcing** (arXiv 2610.02914), a training-free method on a Wan2.1-1.3B autoregressive model: it holds identity over 2 minutes without reducing motion, at ~1.1–1.3× cost.
- a. **KV anchors:** prefill 1–4 reference latents (the source + best gallery views) as clean frames into an enlarged sink.
- b. **Sink re-positioning:** keep the anchors' temporal RoPE just behind the window. This is the root cause confirmed in LongLive's code: sink keys stay at frames 0–2 while queries move ~480 frames away.
- c. **DVA:** drift-adaptive value amplification of the anchors' subject tokens, driven by the ArcFace EMA.
- d. **ACG:** anchor contrast guidance, the counterweight that keeps motion.
- e. **Timestep gating:** identity only at the later denoising steps.
- f. **Face-crop R2V** as a cheap comparison and fallback.
- g. **Experimental:** a Phantom-1.3B / RefAlign-1.3B task-vector merge into LongLive.
- Every step is measured on identity **and** pose deviation / responsiveness **and** fps.

Then the originally planned layers:
1. **Direct reference KV prefill** as a permanent sink, replacing VACE (saves ~1.4 GB). Compare it against VACE extension.
2. **Sink RoPE re-indexing** (training-free) plus sink-size variants. Watch snap-back.
3. **Text identity anchor**: a fixed `{CHAR}` block, with an A/B of short vs detailed description.
4. **Character LoRA**:
   - Dataset: stills via Qwen-Image 2.1 edit (angles, expressions, poses, same outfit). **The 24-view gallery already exists for `mara`** (`characters/mara/gallery/`, all identity-checked); add more views if the LoRA needs them. Plus 10–20 short clips at 480p of the character doing the vocabulary actions (LTX-2.5 I2V in ComfyUI). Caption with trigger token + `{CHAR}` + action.
   - This keeps the single-image contract: every training image is synthesized from the one `source.png`, so a user's single photo can go through the same path. The LoRA is an optional upgrade, never a requirement.
   - Train with local ai-toolkit on Wan2.1-T2V-1.3B.
   - Load in Scope with `permanent_merge` and sweep scale 0.5 / 0.75 / 1.0.
   - Clips of the character performing the vocabulary should help action following too.
5. **Drift guard + re-anchor**, with threshold and hysteresis tuned on the Phase 1 recordings.
6. Optional **face-lock**, only if 1–5 can't reach the target.

**Exit:** README identity targets met over 10-minute sessions at ≥ 8 fps (any speed), with action success no worse than Phase 1.
**If blocked:** a LoRA that doesn't transfer means dropping it and relying on 1+2+5. If identity still fails, go to 480p framing (more face pixels), or bring in Phase 5's bigger model early.

## Phase 3: Speed to target (with quality gates)

**Status, 2026-11-30 ([results](../bench/results.md#phase-3-results-2026-11-30-speed-to-target-with-the-quality-gates)): done.**
- **RIFE x2 runs inside the plugin:** 31 fps received, interpolated across chunk borders, no stalls. It costs 29.5 ms per chunk and no peak VRAM. In the user's own browser the stream looks smooth at 32 fps (2026-11-30).
- **VRAM is borderline:** the whole-GPU peak is 11.0–12.2 GiB, depending on the desktop (this process ~8.8 GiB).
- **Plugin defaults now:**
  - 3 denoising steps (1000/667/333);
  - a 3-frame re-cache on user sends;
  - `fast_rope`, `index_mirror` and `lean_kv` in the hooked attention;
  - the text encoder never on the GPU, not even at load;
  - a warm-up at load.
- **Speed:**
  - headless: 20.7–21.9 fps steady (13.9 before), 20.7 sustained with a user send every 4 s;
  - inside Scope's server: ~18 fps generated, with the plugin pacing itself to playback;
  - a WebRTC viewer receives 15.75 fps (playback is capped at 16), with 0 frames dropped;
  - a user-send chunk costs 0.73–0.76 s (1.4 s before);
  - first frame 0.90 s after the offer, end to end.
- **Found by measuring through Scope, after the user's live test showed ~15 fps:**
  - the stream page sent its own 4-step list;
  - Scope drops frames when its queue is full (21% at 3 steps without pacing);
  - Scope's default STUN server added 5 s to every stream start.
  
  All three are fixed in the plugin ([results](../bench/results.md#end-to-end-through-scopes-server-after-the-users-live-test-showed-15-fps)).
- **VRAM:** peak 11.0–11.7 GiB whole-GPU, desktop included. It was 15.6 GB: Scope loaded the encoder onto the GPU, and the old streaming encoder's side-stream pool held ~3.8 GiB.
- **Gates:**
  - ID 0.588 / p5 0.451 over 3 seeds (baseline 0.567 / 0.437);
  - 10 min 0.587, flat after minute 2;
  - action success 19/27 clear mid-point frames vs 17/27.
- **Caveat:** desktop load (a playing video, an animated wallpaper) costs ~18%, giving 16.6 fps sustained.
- **Not built:**
  - decode overlap (only 21 ms per chunk);
  - `torch.compile` / CUDA graphs;
  - FP8 per-row;
  - NVFP4.
  
  CUDA graphs are next if 16 fps must hold on a busy desktop. Parking VACE between stream starts would free 1.4 GiB during the stream.

**Readiness check, 2026-11-30 ([results](../bench/results.md#drift-fix-whole-frame-anchoring-plus-clothingscene-transitions-scriptswslphase2_driftsh)): ready.**
- **Phase 2:**
  - Identity is accepted by the user at this resolution.
  - Prompts drive actions once each; clothing and scene changes persist.
- **The 10-minute drift is fixed.** The plugin default is now `sink_acg_cache`, with clothing/scene transitions on.
  - 3 seeds: ID 0.567 / p5 0.437 / responsiveness 1.48.
  - 10 min: 0.579 / 0.448, trend −0.004.
  - Clothing and scene changes take and persist.
  - **This is the baseline every Phase 3 change is gated against** (`p2a_sink_acg_cache_s42/43/44`, `p2d_sink_acg_cache_10min_s42`).
- **Starting point:**
  - Steady speed: 13.3–15.9 fps, depending on desktop GPU load. The identity layer costs +9% per chunk.
  - A sent prompt costs one 1.34–1.53 s chunk (KV re-cache).
  - Automatic returns to neutral and new-prompt encoding (0.18 s) are hitch-free.
  - Peak VRAM: 11.0 GiB at load.
- **Gap:** ≥ 16 fps sustained *including* a switch every 4 s needs about 18 fps steady, or cheaper switches. That shortfall is the uneven playback seen in the UI.
- **Order adjusted:**
  1. Prompt-switch cost first: it's the hitch users see.
  2. Decode overlap.
  3. 3 steps: gate on motion as well as identity.
  4. `torch.compile` / CUDA graphs. Harder than planned: the hooked attention keeps LongLive's `.item()` syncs and Python cache logic.
  5. FP8 per-row compiled.
  6. NVFP4.
  7. RIFE.
- **Not blocking:** the Phase 4 items above (acted-out clothing changes, motion amplitude, change fidelity, lingering poses).
- **Measure speed interleaved in one process** (`tests/speed_ab.py`): desktop GPU load moves single runs by ±1 fps.

Already in place from Phase 0: LightTAE, parked text encoder, merged LoRA, SageAttention. Together they reach 17.0 fps steady (stock; the Phase 2 identity layer adds +9% per chunk).

Apply the rest in order and measure after each step. A change is kept only if fps rises **and** the identity median drops ≤ 0.03 (over ≥ 3 seeds) **and** action success drops ≤ 10 points.
1. **Cheaper prompt switch.** The switch chunk is 1.22 s vs 0.71 s. Options: re-cache fewer frames, run the re-cache while the previous chunk decodes, or pre-compute the switch during the jitter buffer.
2. Decode on a second CUDA stream, overlapping the next chunk's denoise.
3. `torch.compile` + CUDA graphs on the denoise step.
4. FP8 W8A8 **per-row, compiled only**. Never Scope's eager FP8, which measured 3.5× slower. Microbenchmark: compiled per-row FP8 GEMMs are 1.0–2.1× BF16.
5. 3 steps instead of 4.
6. NVFP4 via LightX2V kernels for sm_120, then `fouroversix` with `CUDA_ARCHS=120`, then comfy-kitchen.
7. RIFE 16→24 (or ×2 → 32).

**Exit (hard targets):** ≥ 16 generated fps sustained *including* prompt switches every 4 s, at 320×576. Also: 24 fps displayed, time to first frame < 1.5 s, peak VRAM ≤ 12 GB, identity targets still met.
**If blocked** at 12–15 fps: drop to 288×512 or 2 steps, or accept 0.75–0.9× playback speed. Below 10 fps: run at reduced speed and treat NVFP4 or the 5B route as the next project.

## Phase 4: Action layer

**Status, 2026-12-01 ([results](../bench/results.md#phase-4-results-2026-11-30-action-layer)): done, except onset end to end.**
- **Measurement:** an automatic action scorer (`bench/pose_track.py` + `bench/action_score.py`, MediaPipe on the CPU) gives success, onset, size and release per action. It agrees with eye judgments (72% vs 70% on the Phase 3 runs). The protocol sends the 10-action vocabulary as typed commands ("wave", "cross your arms").
- **Action success: 40% → 90%** for typed commands (3 seeds), from the action library: plain commands get measured captions instead of the bare rewrite ("waves"). Over 10 minutes: 92% without nod. Nod is 0% even in stock LongLive at this framing.
- **Movement:** actions move about twice as much as before (0.11–0.18 vs 0.05–0.06 shoulder widths per second). Between actions, a livelier neutral stance doubles idle motion at −0.015 ArcFace.
- **Lingering poses:** hand actions end with a release caption that describes the motion. Poses left over at the next send dropped from 5 to 2 of 24; crossed arms now come down in ~1 s (they took 1–6 s).
- **Clothing changes are acted out:** she puts on a real leather jacket and keeps it, and changes into a real denim shirt. The old morph gave a red knit zip cardigan and a blue-purple knit. Scene changes still morph.
- **Identity and speed held:**
  - ArcFace median 0.60–0.66 on every protocol, 10 minutes flat (0.60–0.64 per minute);
  - ~20 fps generated headless; 31 fps received through Scope, 0 stalls.
- **Not met:** onset end to end, send → visible movement, is **1.83 s median** (target ≤ 1.5 s), after moving the pacing into Scope's `prepare()` hook (2.15 s before). The model's own part is ~0.5 s. The rest is the content already committed ahead of the command (queued frames, cushion, the chunk in progress: ~0.8–1.5 s). The first split, into "chunk in progress ~0.3 s + switch chunk ~0.8 s + queue ~0.2 s", suggested faster chunks would help. Measured with CUDA graphs, they don't (below).
- **Next: latency** (plan revised after the research report, [review](research-report-review.md), and again after building CUDA graphs):
  1. **CUDA graphs over the DiT: built and on by default** (`graphs.py`, [results](../bench/results.md#cuda-graphs-2026-12-01)).
     - **Piecewise:** SageAttention can't be captured, so it runs eagerly between per-layer graph segments. flash-attn 2 would have been graph-safe but 1.3–1.7× slower.
     - **Output bit-identical** to eager: 4 shipped protocol runs reproduced byte for byte.
     - **Speed:** steady chunk −8.6%, switch chunk −9.6% headless. Through Scope, 16.8 → 18.4 fps generated: more headroom for a busy desktop.
     - **Cost:** +0.30–0.37 GiB VRAM reserved.
     - **The onset didn't move** (1.75–1.85 s eager vs 1.94–2.09 s graphs; per action within ±0.1 s for 7 of 8, see 4).
     - The graphs exposed a delivery bug: Scope's WebRTC sender copied each frame to the CPU on the default CUDA stream and waited behind the next chunk's queued work. With graphs that dropped playback to ~20 fps. Fixed: the plugin now hands Scope uint8 frames in host memory (`host_output`).
     - The speed ceiling was lower than planned: since Phase 3 removed the syncs, the GPU is busy 86% of a chunk, not 73%. The chunk is now GPU-bound (~520 ms).
  2. **Trimming the queue when a switch chunk lands: rejected by the user (2026-12-01).**
     - With pacing, a command waits for all content committed ahead of it: queued frames, cushion, and the chunk in progress (~0.8–1.5 s). A faster switch chunk just finds more frames ahead. Dropping those frames would have brought the onset to ~1.5 s with graphs (estimate).
     - The user's verdict: the cut would read as the motion jumping backwards, like the jerky playback of Phase 3. Continuous playback matters more than ~0.3 s of onset.
     - Onset stays queue-bound at ~1.8 s for now. Any future lever has to keep every frame: a model-side onset, or a smaller cushion only if it stays stall-free.
  3. **Less GPU work per chunk**, the only throughput lever left:
     - fused elementwise ops (`torch.compile` on the graph segments; copy, mul, cat and add alone take ~90 ms of a chunk's GPU time);
     - FP8 GEMMs (linear layers are 53% of GPU time).
     - Both change numerics, so they need the gates.
  4. **Preempting the in-flight chunk** looks worse than first estimated: aborting it leaves a gap the queue doesn't cover (estimate: ~0.8 s queued vs up to ~1.2 s until the switch chunk lands), so the viewer would likely see a freeze at sends.
  5. **Decode + RIFE on a side stream:** little left to gain. Overlap only helps where the GPU idles, and with graphs a chunk keeps it busy throughout.
  6. Measure each end to end with `scripts/wsl/phase4_e2e.sh` (`scripts/wsl/p5_e2e_ab.sh` for A/B), and gate on identity and actions.
- **The open items, done 2026-12-01** ([results](../bench/results.md#phase-4-follow-up-2026-12-01-the-open-items)):
  - **Sweater grain after a scene change: fixed.**
    - A scene change used to drop the whole non-head sink, the body's included, for 6 chunks, and the unanchored sweater's texture hardened.
    - Now the sink splits by the start image's person mask, and a scene change re-anchors only the background (`scene_tokens=background`).
    - Grainy in 3/3 seeds before, clean in 3/3 after; the park still forms; identity and actions unchanged.
    - A re-anchor from a re-encoded frame (`refresh_mode=reencode`, the report's idea) also removed the grain, but froze half-formed backgrounds.
  - **Pointing: a framing limit, like the nod.**
    - Only captions with "raises" move the arm, and the raised arm points up in a 320 px wide frame.
    - Captions describing a level arm left the arms down (0/18).
    - The caption's pronoun bug ("where her points") is fixed.
  - **Control page** (`control.py`, `http://localhost:8090`): action, clothing and scene buttons, keyboard shortcuts, free text and live status. 9/10 actions sent through it live.
  - **LLM director** (`llm.py`, Qwen2.5-1.5B Q4 on the CPU, its own venv): free-text commands get a caption in ~0.4–0.8 s, cached; the rules are the fallback.
  - **NDI output** for OBS: Scope's NDI sink node with libndi 6.4 in WSL (`ndi_out.py`):
    - two Scope 0.2.5 issues fixed in the plugin: the sink queue replaced under the NDI thread, and a fixed 29.97 fps clock;
    - a jitter buffer for the bursty chunks;
    - measured from WSL: 31.2 fps, no gaps over 100 ms.
    - On Windows, OBS needs DistroAV, plus NDI Access Manager with 127.0.0.1 as a remote source ([environment](environment.md)). Not yet seen in OBS.

**Partly pulled forward 2026-11-30** (live-test feedback; [results](../bench/results.md#phase-2-follow-up-2026-11-30-live-test-feedback)). Built in `plugins/rtg-character`:
- `director.py`, a rule-based prompt compiler:
  - one-shot actions with an estimated duration, then a neutral stance;
  - repeat cues (hold / ×N) and "stop";
  - persistent clothing and scene slots, with the face/hair text fixed;
  - command → caption rewriting ("rotate the head counterclockwise" moved the head 4–6°, the caption phrasing 46–86°).
- `streaming_encoder.py`: new prompts encode in 0.18 s, with the encoder streamed block by block from page-locked RAM. The old full move took 4–12 s and leaked host RAM mid-stream.
- A soft switch (no KV re-cache) when an action runs out.
- A steady playback `frame_rate` reported to Scope.

- **Clothing and scene changes that persist:**
  - the whole start chunk stays anchored (`sink_acg_cache`, the plugin default since the drift fix);
  - a clothing/scene send opens a 6-chunk transition with the body/background sink tokens dropped;
  - after it, those tokens are re-anchored on the new look (`identity.refresh_body_sink`).
  - Result: the red jacket and the park took and persisted, at ID 0.629 over 60 s.

Still open after the live test 2026-11-30. All but the LLM enhancer were addressed in Phase 4 (status above):
- **Clothing/scene changes are morphs, not actions.** On "put on a red jacket" she barely moves while the sweater slowly turns into a red jacket.
  - Cause: the director treats clothing/scene prompts as pure state changes. It updates the slot and plays the *neutral* prompt with the new outfit, and the transition window lets the old clothes morph in place.
  - Fix idea: play the request as an action for the transition window ("takes off her sweater and puts on a red leather jacket" / "walks out into a sunny park"), then keep the new state.
- **Movement feels reduced overall** in the live UI. The 2-min metrics don't show it (responsiveness 1.4–1.5 vs stock 1.24), so check against what users notice:
  - one-shot actions end after 2–4.5 s;
  - the neutral prompt ("stands relaxed… arms at their sides") is static by design;
  - automatic returns use the gradual soft switch.
  - Options: longer action windows, a livelier neutral ("shifts weight, small natural gestures"), and a per-action amplitude check.
- **Change fidelity:** the "leather jacket" came out as a red zip cardigan, with colour drift toward burgundy.
- **Lingering poses:** crossed arms stay after the return to neutral.
- **Optional local LLM enhancer** for free text the rules don't cover. CPU only: a 1.5–3B model at Q4 needs ~1–2.5 GB RAM, with ~11 GB free in WSL and the CPU ~92% idle. The GPU has no room. Latency is ~1–2 s per rewrite (estimate), so run it asynchronously. It needs a model download; ask first.

The original plan:
1. Prompt compiler, plus a per-character embedding bank built at session start.
2. Action durations + idle fallback, so one-shot actions don't loop.
3. Transition smoothing: embedding interpolation over 1–2 chunks. A/B test it against hard switches.
4. Control UI: a text box plus action buttons (Scope params or a small page), and keyboard shortcuts.
5. Optional director: a small local LLM on the CPU (free text → vocabulary action / clean action + duration).
6. Output: OBS via NDI.

**Exit:** action onset ≤ 1.5 s and action success ≥ 70 %, with Phase 3 speed and identity held.

## Phase 5: Stretch (pick by results)

Added after the research-report review ([review](research-report-review.md)):
- **A nod LoRA** (or another motion LoRA for actions the model under-performs). The report's explanation fits our data: a 60–80 px face is only ~4–5 DiT tokens tall, and the head's pitch range stays at the idle 2–6°. Needs nod clips and offline training (ai-toolkit or musubi-tuner); transfer to the distilled model is unproven.
- **Single-pass action-vs-neutral cross-attention contrast** for weak actions ("point", "look"): ~1–4% cost (report estimate).
- **A local VLM judge** (Qwen2.5-VL-7B-AWQ, Apache 2.0, ~6 GB download: ask first) for what pose and colour can't judge: outfit fidelity, scene changes, laugh nuance.
- **Scene changes by matting** (RVM) and compositing, if they must be instant rather than morphed.

- **Pose-driven precise actions**: text → real-time motion model → pose sequence → VACE pose control. Costs ~20–30 % fps.
- **LongLive-2.0-5B** (Wan2.2-TI2V-5B, NVFP4, has I2V training configs). Better action following and faces; needs sm_120 kernel work.
- **Adopt a trained reference anchor** if Knot Forcing / StreamAvatar / LiveAnimate weights are released.
- 480p; display upscaling (RTX VSR / Maxine); several characters in one scene.

## Out of scope (for now)

- Training or distilling our own causal model (needs datacenter GPUs). Only LoRAs are trained locally.
- Speech / lip-sync. Audio-driven avatar streamers (Live Avatar, JoyStreamer-Flash, StreamChar) are a different control signal; revisit if the character needs to talk.
- Commercial use. Scope is CC BY-NC-SA 4.0, and the LongLive weights license is unclear (the HF card says CC BY-NC-SA 4.0; the GitHub README says Apache 2.0 since 2025-11-01). That choice was made deliberately.
