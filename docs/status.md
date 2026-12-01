# real-time-gen

Real-time **character video** on one RTX 5070 Ti (16 GB) with open models. The character stays recognisably the same person, and its actions follow the prompt live.

## Goal

Inputs: a character (one reference image, optionally a character LoRA) and a stream of action prompts ("waves", "sits down", "turns to the camera and laughs"). Output: an endless video of that character at natural speed. A new prompt changes **what the character does** within about a second. **Who the character is** never changes.

| Metric | Hard target | Stretch |
|---|---|---|
| Generated frames/s, sustained | **≥ 16** (Wan's native content rate) | ≥ 20 |
| Displayed frames/s | **24** (RIFE from 16) | 32 |
| Resolution (W×H) | **320×576 vertical** (~360p; same cost as 576×320, better identity in Phase 0) | 832×480 |
| Framing | one character, medium shot, mostly static camera | full body, moving camera |
| Time to first frame | < 1.5 s | < 1 s |
| Action response (prompt → visible onset) | **≤ 1.5 s** (≤ 2 chunks) | ≤ 0.8 s |
| Action success (10-action vocabulary) | **≥ 70 %** | ≥ 90 % |
| Identity: face similarity to reference (ArcFace cosine), median over 10 min | **≥ 0.60**, no downward trend | ≥ 0.70 |
| Identity: worst 5 % of chunks | ≥ 0.45 | ≥ 0.55 |
| Peak VRAM | ≤ 12 GB (desktop apps open) | — |

The identity thresholds are provisional; Phase 1 calibrates them against the stock pipeline. Stylised (non-photoreal) characters use DINOv2 similarity on a character crop instead of ArcFace.

## Status (2026-12-01): Phase 4 done except end-to-end onset; actions follow typed commands

**Typed commands now play out: 90% of the vocabulary, up from 40%.** Measured with an automatic pose-based action scorer on `mara`, 3 seeds, commands as a user types them ("wave", "cross your arms", "drink some coffee"):

| | Phase 3 plugin | Phase 4 |
|---|---|---|
| Actions performed (10-action vocabulary) | 12/30 (40%) | **27/30 (90%)**; nod is the miss (the model can't nod) |
| Over 10 minutes | – | 92% without nod; ArcFace flat (0.60–0.64 per minute) |
| How much the actions move (shoulder widths/s) | 0.05–0.06 | 0.11–0.18 |
| Poses lingering into the next moment | 5 of 24 | 2 of 24; crossed arms let go in ~1 s |
| Idle motion between actions | 0.022–0.027 | 0.040 (lively neutral stance) |
| "wearing a red leather jacket" | the sweater morphs into a red knit cardigan | she **puts on a real leather jacket** and keeps it |
| "wearing a blue denim shirt" | blue-purple knit | real denim shirt |
| Send → visible movement, through Scope (viewer's clock) | – | **1.83 s median** (target ≤ 1.5 s; the model's part ~0.5 s) |
| Speed, identity | 20.7 fps, ArcFace 0.588 | ~20 fps headless, 31 fps received; ArcFace 0.60–0.66 |

**How:**
- **Action library:** a plain command gets a caption measured to work. The old rewrite ("waves") was mostly ignored by the model.
- **Releasing a pose:** an explicit release ("uncrosses her arms and drops both hands down …") before a lively neutral stance.
- **Acted clothing changes:** the outfit stays anchored while she puts the jacket on, then re-anchors once she stands still.
- **Pacing in Scope's per-chunk `prepare()` hook:** a new prompt no longer waits behind the pacing.

Details: [bench/results.md](../bench/results.md#phase-4-results-2026-11-30-action-layer).

**Since (2026-12-01): CUDA graphs over the DiT** ([results](../bench/results.md#cuda-graphs-2026-12-01)):
- **On by default.** Output is bit-identical (4 shipped protocol runs reproduced byte for byte).
- **Speed:** chunks −8.6% headless; through Scope, 16.8 → 18.4 fps generated, so more headroom for a busy desktop. Costs +0.3 GiB VRAM.
- **A delivery fix they needed:** Scope's WebRTC sender copied each frame off the GPU behind the next chunk's queued work, and playback fell to ~20 fps. The plugin now hands over frames in host memory.
- **The onset didn't move** (see below).

**Also since (2026-12-01): the remaining Phase 4 items** ([results](../bench/results.md#phase-4-follow-up-2026-12-01-the-open-items)):
- **Control page** at `http://localhost:8090`: buttons, keyboard shortcuts and free text for the running stream. 9/10 actions sent through it live.
- **LLM director:** free-text commands ("do a little dance", "you're freezing") get a caption from Qwen2.5-1.5B on the CPU in ~0.4–0.8 s, cached. The rules are the fallback.
- **NDI output for OBS:** 31.2 fps and no gaps over 100 ms, measured in WSL. Needs DistroAV and NDI Access Manager on Windows ([environment](environment.md)).
- **No more sweater grain** after a scene change: the change re-anchors only the background, so the body keeps its anchor. Grainy in 3/3 seeds before, clean in 3/3 after.
- **Pointing** still points up at this framing, like the nod a model limit. The caption's pronoun bug is fixed.

**Still open:**
- **Onset end to end (~1.8 s):** a command waits for the content already committed ahead of it: the queued frames plus the chunk in progress, ~0.8–1.5 s. Faster chunks just find more frames ahead. Trimming the queue would reach ~1.5 s (estimate), but it cuts the motion visibly, so it was rejected: continuous playback comes first.
- **The identity median target** (0.60): 0.598–0.66 on the Phase 4 protocols. Not re-run on the Phase 2 two-minute session protocol, which gave 0.588 in Phase 3.

## Phase 3 status (2026-11-30): speed and display targets met

**The character now streams in real time on this card, with headroom, and identity and actions held.** Measured on `mara` at 320×576 with the identity layer on:

| | Phase 2 | Phase 3 |
|---|---|---|
| Generated fps, steady, headless (pipeline call only) | 13.9 | **20.7–21.9** |
| Generated fps inside Scope's server, a user prompt every 4 s | ~14 | **~18**; the plugin paces itself to playback |
| Received by a WebRTC viewer (Scope plays at ≤ 16 fps, Wan's content rate) | ~14 | **15.75 fps, 0 dropped frames** |
| Displayed with the plugin's RIFE x2 (on by default) | – | **31 fps** (32 nominal), no stalls; smooth in the user's own browser |
| Chunk after a user prompt | 1.4 s | **0.73–0.76 s** |
| First frame after pressing play, end to end | 3.4–13 s + 5 s WebRTC set-up | **0.90 s** |
| Peak VRAM, whole GPU (desktop included) | ~15 GB at load | **11.0–12.2 GiB**; this process ~8.8 GiB, the desktop 2.6–3.5 GB |
| ArcFace median / p5 (3 seeds × 2 min) | 0.567 / 0.437 | **0.588 / 0.451** |
| 10-minute session, median | 0.579, flat | 0.587, flat after minute 2 |
| Actions clearly visible at mid-point (9 actions × 3 seeds) | 17/27 | 19/27 |

**How:**
- 3 denoising steps instead of 4.
- When a prompt arrives, only the newest 3 frames are re-cached.
- Three attention fixes that leave the output the same up to rounding: RoPE tables in complex64 instead of float64, no host syncs for cache indices, no cache copies.
- The text encoder stays off the GPU entirely.
- A warm-up runs at load.
- Inside Scope, the plugin paces itself to playback, so no frames are dropped.

Details: [bench/results.md](../bench/results.md#phase-3-results-2026-11-30-speed-to-target-with-the-quality-gates).

- **The model's content rate is 16 fps.** Wan2.1 generates 16 frames per second of motion, so faster generation is headroom, not a higher display rate.
- **RIFE x2 runs inside the plugin** and doubles what's shown to 32 fps (31 received). It interpolates across chunk borders and keeps every generated frame. It's on by default: don't also add Scope's RIFE node.
- **Measuring through Scope (2026-11-30)** found three problems that headless tests missed. All are fixed in the plugin:
  - the stream page sends its own 4-step list, so live streams ran 4 steps (~15.6 fps, no headroom);
  - Scope drops frames when its output queue is full, so 3 steps without pacing dropped 21% of frames;
  - Scope's default STUN server delayed every stream start by 5 s.

  Measure live numbers with `scripts/wsl/e2e_stream.sh`.
- **Still open:** the identity median (0.588 vs 0.60). The whole-GPU VRAM peak is at the 12 GB line when the desktop holds 3.5 GB.
- **A busy desktop costs ~18%.** With a video playing, generation can fall to ~15 fps, and playback slows slightly instead of stuttering.
- **Then Phase 4 (action layer)** took on the open items from the live tests: clothing changes acted out rather than morphed, livelier movement, change fidelity, lingering poses. See the status above and [docs/roadmap.md](roadmap.md).

## Phase 2 status (2026-11-30): done, except the median target

**Identity now holds for 10 minutes.** The Phase 2 identity layer (`plugins/rtg-character`, training-free, from the one start image) keeps LongLive's start chunk at a fixed RoPE distance behind the stream and applies anchor contrast guidance to it.

| 320×576, mara, actions every ~4 s | Stock LongLive | With the identity layer |
|---|---|---|
| ArcFace vs her image, median (3 seeds × 2 min) | 0.277 | **0.567** |
| Worst 5% of chunks | 0.105 | **0.437** |
| Per 30 s window | 0.44 → 0.29 → 0.25 → 0.16 | 0.57 → 0.56 → 0.55 → 0.58 |
| 10-minute session: median / p5 / trend | – (hard cut at 4.2 min) | **0.579 / 0.448 / −0.004** |
| Responsiveness (actions vs idle motion) | 1.24 | 1.48 |
| Cost per chunk | 1.00× | 1.09× (13.9 fps steady) |

Targets: the trend, p5 and action success are met. The median is 0.02 short of 0.60, mostly laughs and occlusions. **Speed is now the gap:** about 14 fps steady and 12 fps with prompt switches, against 16 (Phase 3). The plugin loads in Scope's graph UI as "RTG Character" (type actions as prompts). Details: [bench/results.md](../bench/results.md#phase-2-results-2026-11-29-identity-layer-pluginsrtg-character).

**After the live test (2026-11-30)**, the plugin was reworked ([results](../bench/results.md#phase-2-follow-up-2026-11-30-live-test-feedback)):
- **Actions play once,** then she returns to a neutral stance. Repeat cues ("keeps waving", "twice") and "stop" work.
- **Commands are rewritten into caption style.** The model ignores "rotate the head counterclockwise" even in stock; the caption phrasing turns her head 46–86°.
- **Clothing and scene prompts change her look and keep it** (red jacket, sunny park), through a short transition window.
- **New prompts cost 0.18 s,** with the text encoder streamed block by block. The old full move took 4–12 s and leaked host RAM.
- **Returning to neutral has no hitch.**
- **Playback speed is reported** steadily to Scope.

User sends still cost one slower chunk (~1.4 s, the KV re-cache), and generation stayed under 16 fps until Phase 3.

**Live UI check (2026-11-30):** the character responds to prompts.
- **Noted for later:** during clothing changes she barely moves (the sweater morphs into a jacket in place), and movement feels reduced overall.
- **Drift fixed:** the head-only default drifted over 10 minutes (0.596 → 0.54; noisy knit, tinted backdrop). The default is now whole-frame anchoring plus a transition window for clothing/scene prompts:
  - 3 seeds: ID 0.567, p5 0.437, responsiveness 1.48;
  - 10 min: flat (0.579, trend −0.004);
  - the jacket and the park still change and persist.

## Phase 0 status (2026-11-29)

Measured on this card, LongLive in BF16 with LightTAE, the built-in LoRA merged and the text encoder parked in CPU RAM:

| | 576×320 | 320×576 (vertical) |
|---|---|---|
| Steady fps (between prompt switches) | **17.0** | **17.1** |
| Average incl. a switch every 4.5 s | 14.9 | 14.9 |
| Prompt-switch chunk (KV re-cache) | 1.22 s | 1.22 s |
| Time to first frame, warm | 0.61 s | 0.61 s |
| Peak VRAM, torch / whole GPU incl. desktop | 6.2 GiB / 9.9 GB | 6.2 GiB / 10.1 GB |
| Identity self-consistency (ArcFace median, text anchor only) | 0.48 | 0.55 |

What this tells us:
- **Real time between prompt switches is already met.** The gaps are the cost of a switch chunk and identity.
- **Some Scope defaults are traps on this card:** the resident text encoder oversubscribes VRAM, and the built-in FP8 option runs 3.5× *slower*.

Full numbers and findings: [bench/results.md](../bench/results.md).

**Phase 1 (mostly done):**
- The test character `mara` is onboarded from **one image** (`characters/mara/`), plus an optional 24-view gallery synthesized from it.
- Streams started from her image (LongLive + VACE extension, 320×576) run at 16 fps steady and act out the session's actions.
- **Her identity decays within about a minute**, with or without actions: ArcFace vs her image falls from ~0.45 to ~0.15 over 2 min.
- Re-sending her image as VACE reference conditioning stops the decay but pulls the pose back. Every chunk freezes her. Every 4th chunk holds identity at ~0.43 and still does most actions.
- **Root cause, confirmed in LongLive's code:** its 3-frame sink keeps its keys at frames 0–2 while the stream moves ~480 frames on in 2 minutes, so rotary-position attention to the anchor fades.
- **Phase 2** ([docs/identity-research.md](identity-research.md)) built a training-free identity layer modelled on **Custom Forcing**. Of its parts, sink re-positioning plus anchor contrast guidance on the sink won (see the status above). Extra reference anchors, DVA and face-crop R2V did not help.

## Decisions

| Question | Answer | Consequence |
|---|---|---|
| Main goal (rev. 2, 2026-11-29) | **Real-time character; actions follow the prompt; identity must hold** | Identity layer + action layer on top of a streaming model |
| Character input (2026-11-29) | **One image** of the character. The eventual real use is a single photo you provide, once the pipeline is stable | Everything else (start frame, face reference, gallery, LoRA) is derived from that image. Extra images may *improve* identity but are never required ([docs/characters.md](characters.md)) |
| Test character | One synthetic character, `mara`, generated with Qwen-Image 2.1 | Used until the pipeline is stable; your own photo comes later |
| What kind of real time? | Streaming from an image | Causal autoregressive models, not clip models |
| Latency or quality? | Instant response | 1.3B-class model at ~360p; sub-second chunks |
| License | Personal / research | Can build on Daydream Scope (CC BY-NC-SA 4.0) and research weights |
| Platform | WSL2 is fine | Runtime in WSL2 Ubuntu |
| ComfyUI? | **Not the runtime**; it is the character-prep lab | See [docs/comfyui.md](comfyui.md) |

## Direction

Base: **LongLive 1.3B** (causal Wan2.1, 12-frame chunks, KV cache) hosted in **Daydream Scope on WSL2**. Three layers sit on top:

1. **Identity layer** (built in Phase 2)
   - The stream starts from the character image (VACE extension). LongLive keeps that first chunk in the KV cache permanently as its *sink*.
   - The sink's temporal RoPE is rotated so it always sits just behind the attention window. Stock keeps it at frame 0, so attention to it fades with distance.
   - **Anchor contrast guidance** amplifies each query's share of attention on the sink, also when the cache is written.
   - A fixed character description leads every prompt.
   - Available but off by default: extra reference anchors, drift-adaptive value amplification driven by an ArcFace monitor, and timestep gating. Optional if the median must rise: a character LoRA.
2. **Action layer**
   - Short commands are compiled into full prompts (character + action + scene).
   - Their text embeddings are precomputed, so switching costs no encode time.
   - LongLive's KV re-cache lands the change on the next chunk without a cut.
   - One-shot actions fall back to an "idle" prompt so they don't loop.
3. **Speed layer**: tiny VAE, text encoder off the GPU, FP8 → NVFP4, 3 steps, CUDA graphs, RIFE. Identity and action metrics act as regression gates.

**Why this direction:**
- LongLive already has both mechanisms this goal needs: a permanent first-chunk *frame sink* and prompt switching by *KV re-cache*. Of the open 1.3B streamers it scores highest on long-video subject consistency (VBench-Long subject 97.78 at 60 s versus 96.53 for Self-Forcing, per the FreqForcing paper).
- Purpose-built character streamers confirm the recipe: reference KV anchor + short window + positional fix. Knot Forcing (Wan2.1-1.3B) and StreamAvatar (Wan2.2-5B) both do this, but neither has released weights, and StreamAvatar is audio-driven only. We rebuild their inference-time parts on LongLive.
- Speed is measured, not estimated: 17 fps steady at ~360p on this card (Phase 0). The remaining speed work is making prompt switches cheaper and adding headroom for the identity layer.

**Main risks:**
1. Speed headroom. 17 fps steady leaves little margin for VACE, the drift guard or a 2nd decoder pass, and every switch chunk costs ~0.5 s extra (see [architecture](architecture.md)).
2. Action following of a 1.3B model. Big body actions are fine; hand-level detail is weak. Fallbacks: pose-driven control, or LongLive-2.0-5B.
3. Identity vs motion. A strong anchor can make the character snap back to the reference pose ("sink collapse"). Measured explicitly.
4. Face pixels. At 320 px height a full-body face is ~25 px, too small to hold identity. Use a medium shot or a vertical 320×576 frame.
5. Character-LoRA transfer from base Wan 1.3B to the distilled LongLive model is unproven; only style LoRAs are documented.

## Docs

- [docs/research.md](research.md): open real-time video and character-streaming landscape, numbers, licenses, sources
- [docs/comfyui.md](comfyui.md): why ComfyUI isn't the runtime; its role in character prep
- [docs/characters.md](characters.md): the single-image contract, character package layout, onboarding commands, the test character
- [docs/identity-research.md](identity-research.md): how bidirectional and streaming models keep identity, what fits real time on 16 GB, and the Phase 2 identity plan
- [docs/architecture.md](architecture.md): pipeline, identity and action layers, frame and VRAM budgets
- [docs/roadmap.md](roadmap.md): phases 0–5 with exit criteria and fallbacks
- [docs/longlive_1_3b_research_report.md](longlive_1_3b_research_report.md): an external 17-item optimization report. [docs/research-report-review.md](research-report-review.md) checks it against the sources and our measurements, and gives a decision per item
- [docs/environment.md](environment.md): machine facts, VRAM hygiene, WSL2 + Scope setup
- [bench/results.md](../bench/results.md): protocol and measured numbers

## Layout

```
docs/        direction documents
bench/       benchmark + identity harness, protocol, results; runs/ holds per-run CSV/JSON/MP4
scripts/wsl/ repeatable WSL setup and benchmark scripts (numbered setup steps 01–06)
characters/  one package per character: source.png (the one input image) + derived refs, prompts, gallery
tools/       character onboarding (one image -> package), ComfyUI API client, contact sheets
plugins/     our Scope plugin(s), e.g. rtg-character (created in Phase 2)
```
The runtime checkout (Scope, model weights) lives in WSL at `~/src`, not in this folder. See [docs/environment.md](environment.md) for how to start the server and run benchmarks.
