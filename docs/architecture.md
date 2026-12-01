# Pipeline architecture

## Shape of the loop

```
 CHARACTER (once per session)              ACTION (per prompt)                     PER CHUNK (12 frames ≈ 0.75 s at 16 fps)
 ────────────────────────────              ───────────────────                     ────────────────────────────────────────
 reference image ─► Wan VAE encode         "wave"  ─► prompt compiler               ┌──────────────────────────────────────┐
        │                                  {CHAR} + {ACTION} + {SCENE}              │ causal DiT: LongLive 1.3B             │
        ▼                                         │                                 │ (+ character LoRA, merged)            │
 reference sink: clean KV, never evicted   precomputed UMT5 embedding ─────────────►│ 3–4 steps on 3 latent frames          │
 (+ RoPE re-index, Phase 2)                (bank per character; free text            │ attends to: reference sink            │
        │                                   encoded on demand)                       │   + rolling window (~9 latent frames) │
        └───────────────────────────────────────────────► KV cache ◄────────────────┤ appends clean chunk to window         │
                                                              ▲                      └──────────────┬───────────────────────┘
 character LoRA (ai-toolkit, Wan2.1-T2V-1.3B) ─ merged at load │ prompt switch / re-anchor:         │ latent chunk
 reference face embedding (ArcFace) ─┐                         │ rebuild window KV (KV re-cache)    ▼
                                     │                         │                      tiny VAE decode (taew2_1 / LightTAE)
                                     ▼                         │                                    │ 12 RGB frames
                            drift guard: face sim per chunk ───┘ (below threshold → re-anchor)     ├─► RIFE → 24/32 fps
                                                                                                    ├─► [optional face-lock]
                                                                                                    ▼
                                                                                   jitter buffer (1 chunk) → WebRTC / NDI → OBS
```

## Identity layer

**Input contract:** one image of the character ([characters.md](characters.md)).
- Layers 1, 2, 3 and 5 below need only that image (or text derived from it).
- Layer 4 (LoRA) trains on views *synthesized from* that image.
- So every layer works for a single user photo, and none is required for the stream to run.

Layered from cheapest to heaviest. Each layer is measured on its own in Phase 2 and kept only if it moves the identity curve.

| # | Mechanism | How | Cost | Evidence / risk |
|---|---|---|---|---|
| 1 | **Reference sink** | Start the stream from the reference image. Phase 1 uses Scope's VACE "extension (I2V)" mode; Phase 2 switches to our direct KV prefill. LongLive keeps the first chunk in the KV cache permanently ("frame sink"), so the character is always in context | ~0 (prefill), or +1.4 GB for VACE | LongLive paper: first chunk "permanently retained". Knot Forcing and StreamAvatar use the same idea with a dedicated reference KV |
| 2 | **Sink RoPE re-index** | Move the sink's temporal position to just before the current window, so attention to it doesn't decay as the stream runs | ~0 | StreamAvatar: a plain sink drifts because of RoPE long-range decay. FreqForcing shifts sink positions training-free on Self-Forcing. Untested on LongLive |
| 3 | **Text identity anchor** | Every prompt starts with the same character block (`{CHAR}` = LoRA trigger + fixed description of face, hair and outfit). Only `{ACTION}` changes | 0 | Standard practice; keeps the text side from fighting the sink |
| 4 | **Character LoRA** | Train a Wan2.1-T2V-1.3B LoRA with ai-toolkit on stills + short clips of the character doing the action vocabulary. Load it in Scope with `permanent_merge` | 0 at runtime (merged) | Scope lists LongLive, RewardForcing and MemFlow as compatible with Wan2.1-1.3B LoRAs. Only *style* LoRAs are documented, so identity transfer to the distilled model is unproven. Sweep scale 0.5–1.0 |
| 5 | **Drift guard** | Each chunk: detect the face in one frame (SCRFD) and compute an ArcFace embedding, compared against the reference (EMA). If it stays below threshold for N chunks, re-anchor: rebuild the window KV from [reference sink + last frames] with the identity-heavy prompt | ~5–10 ms/chunk; re-anchor ≈ one prompt switch | Closed-loop recovery instead of hoping drift doesn't happen |
| 6 | **Face-lock (optional, last resort)** | Per-frame face swap or restore toward the reference face | ~10 ms/frame, overlapped; flicker risk | Hard identity guarantee for the face only. Use only for your own or a fictional character; swap models are typically non-commercial |

**Measured in Phase 1** ([results](../bench/results.md#phase-1-results-2026-11-29-test-character-mara-one-start-image)):
- **Layer 1 alone does not hold:** identity decays within ~60 s even with no actions.
- **A periodically re-sent VACE R2V reference (full frame) stops the decay** but drags the pose back: every chunk = frozen, every 4th = 4/6 actions.
- So layer 5 (re-anchor) is needed. It should use a **face crop** and fire **adaptively**, not on a fixed schedule. Phase 2 tests exactly that.
- **After the identity research** ([identity-research.md](identity-research.md)), layers 1, 2 and 5 are implemented as one coherent, training-free mechanism modelled on **Custom Forcing**: reference KV anchors + sink RoPE re-positioning + drift-adaptive value amplification + anchor contrast guidance. All of it hooks into `CausalWanSelfAttention.forward`, where attention runs over `[sink ‖ local window]`.

### As built in Phase 2 (`plugins/rtg-character/src/rtg_character/identity.py`)

The hook replaces `CausalWanSelfAttention.forward` on the 30 main blocks. It keeps Scope's cache update unchanged and changes only which keys and values each query sees. When nothing is enabled it calls the original forward, so stock output is bit-identical.

```
attention keys per call:  [anchors (N_a x 720 tokens) | sink (3 x 720) | local window (<= 9 x 720)]
                             ^ prefilled once            ^ LongLive's first chunk
temporal RoPE positions ("follow"):  anchors at F-9-N_a .. F-10 | sink at F-9 .. F-7 | window F-6 .. F+2
                                     (F = first frame of the current chunk; stock "abs": sink stays at 0..2)
```

| Piece | Implementation | Cost (measured, 320×576) |
|---|---|---|
| Anchors | Each image goes through the full Wan VAE (1 latent frame), then through the generator alone at t=0 with the idle prompt. Per-layer K/V are kept outside LongLive's cache (127 MiB per anchor) | +6–10% per chunk (1 anchor), +15% (4) |
| Follow positions | Rotate the temporal RoPE band (first 44 of 128 dims per head) of the stored keys by Δ frames. RoPE composes, so this is exact to bf16 | ~1% |
| RoPE table | 16384 frames instead of 1024, so Scope's hard cut at frame 1021 (~4.2 min, a brand-new random video) goes away | 0 |
| DVA | ArcFace of one decoded frame per chunk in a CPU sidecar (~150 ms, async). Drift b = clip(baseline − EMA(sim), 0, 0.3) sets the subject gain G = 1 + α·b, capped at 3. G scales the values of the anchor's subject tokens (GrabCut mask per token), from the next chunk on | +2–4% |
| ACG | Two attention calls (anchor set, generated context) with SageAttention's log-sum-exp, recombined exactly. The anchor share is extrapolated (κ=4) and blended (α=0.25), with a norm clip (τ=2.5) | +4% |
| Gating | Anchors only at chosen denoising timesteps and/or in the t=0 cache passes | saves compute |

**Tension to watch: identity vs motion.** A dominant sink can make the character snap back to the reference pose ("sink collapse", per the DySink paper) and fight the requested action.
- Mitigation: use a **neutral-pose** reference image, then tune sink size and position.
- Measure it as "snap-back": how often the pose returns to the reference within 2 s after an action.

## Action layer

- **Prompt compiler** (`director.py`, as built). `{CHAR}` (fixed face/hair) + outfit slot + `{ACTION}` + scene slot + framing. For example: "*a woman in her late 20s with shoulder-length wavy copper-auburn hair, …* — *wearing a chunky mustard-yellow knit sweater …* — *waves at the camera with her right hand raised to shoulder height and smiles* — *standing in front of a plain light-grey studio backdrop, waist-up shot, static camera*".
- **Action library** (Phase 4). A plain command ("wave", "cross your arms", "drink some coffee") maps to a caption measured to work. The bare rewrite ("waves") got 40% of the vocabulary performed, the library 90%. Detailed commands keep the user's words in caption style (`to_caption`). Counts ("twice") and holds ("keeps waving") scale or hold the library caption.
- **Embedding bank.** UMT5 embeddings for the idle prompt, the session vocabulary and every library caption and release are precomputed per character, so switching to them costs no encode time. Anything new is encoded by streaming the encoder block by block (~0.17 s).
- **Switching.** LongLive's KV re-cache on user sends: 3 frames since Phase 3. Automatic returns to neutral use the soft switch (no re-cache).
- **One-shot actions, release, neutral.**
  - Video models treat actions as ongoing states, so a held "wave" keeps waving. Each action gets a duration (library: 3–4.5 s).
  - Hand actions then play a release caption for 2 chunks, re-caching 3 frames ("uncrosses her arms and drops both hands down to hang loosely at her sides"). Then the lively neutral stance ("… shifting her weight slightly and moving her head a little").
  - The release must describe the motion: a re-cache alone doesn't let go of a pose.
- **Clothing and scene.** Persistent slots. A change opens a transition window: the body/background sink tokens are dropped for 6 chunks, then re-anchored on the new look.
  - Scene changes morph.
  - Clothing is acted out (`act_changes`, default). A replacing top ("a blue denim shirt") is acted with no outfit text and comes out as the real garment; the morph gave a blue-purple knit.
  - Outerwear ("a red leather jacket") is put on with the old anchor in place. The prompt then says "… over a mustard-yellow sweater", and the transition window opens once she stands still. Re-anchoring on the act's mid-motion frames left the sweater grainy (bench/results.md, Phase 4).
  - An accessory is added to the outfit.
- **Director (optional).** A small local LLM on the CPU could map chatty commands onto the library, or to a cleaned free-form action plus a duration. Not built; it needs a model download. Scope ships a sample local-LLM prompt-enhancer plugin to start from.
- **Limits.** A 1.3B model follows large, clear body actions (wave, sit, turn, walk, laugh) much better than fine or compound ones (pick up a cup, then drink). If action success stays low, the Phase 5 options are pose-driven control (text → motion model → VACE pose) or a bigger AR model.

## Frame budget (target: 16 generated fps → 750 ms per 12-frame chunk)

| Stage | Budget | Notes |
|---|---|---|
| Denoise: 3–4 steps × 3 latent frames + KV update | ≤ 600 ms | Dominant cost |
| Tiny VAE decode (12 frames) | ≤ 60 ms, overlapped | The full Wan VAE is not affordable |
| Drift guard (1 face per chunk) | ≤ 10 ms, overlapped | |
| RIFE 16→32 | ≤ 40 ms, overlapped | Measured 29.5 ms per chunk in line (not overlapped), inside the plugin |
| Face-lock, if enabled (12 faces) | ≤ 120 ms, overlapped | Must stay off the critical path |
| Pacing / encode / transport | ≤ 50 ms | NVENC H.264 if available |

**Measured in Phase 0** ([bench/results.md](../bench/results.md)): LongLive BF16 at 576×320 / 320×576 with LightTAE, merged LoRA and a parked text encoder runs a **707 ms steady chunk (17.0 fps)** and a **1.22 s prompt-switch chunk**. Between switches the budget is met with ~40 ms to spare. The switch chunk is ~470 ms over budget, and a jitter buffer can only absorb that if switches are rare.

**Measured in Phase 3** (plugin, identity layer on, quiet desktop): a **548–580 ms steady chunk (20.7–21.9 fps)**, **0.73–0.76 s** on a user send (3-frame re-cache), and ~0.56 s on an automatic return to neutral (soft switch). With a prompt every 4 s that sustains 20.7 fps (headless). A busy desktop (video playing, animated wallpaper) costs ~18%.

**Delivery through Scope is capped at 16 fps.** The worker calls the pipeline back to back and drops frames that don't fit the 24–30-frame output queue. Playback drains the queue at the pipeline's reported `frame_rate`, which is ≤ 16, Wan's content rate. So the plugin paces itself on that queue, and spare speed becomes headroom: ~18 fps generated in the server, 15.75 fps received by a WebRTC viewer, 0 dropped (`tests/webrtc_e2e.py`).

| Lever | Gain | Status | Identity risk |
|---|---|---|---|
| Text encoder parked (embedding bank) | prerequisite: resident encoder oversubscribes 16 GB and stalls the stream | **measured**. The plugin streams it block by block (0.18 s per new prompt) and keeps it in CPU RAM even during load (Phase 3) | none |
| Full Wan VAE → LightTAE | **1.54×** (7.25 → 11.18 fps) | **measured** | low (visually close) |
| Merge LongLive's rank-256 LoRA | **1.33×** (11.18 → 14.91 avg; chunk 962 → 707 ms) | **measured, bench only**; plugin in Phase 2 | none (identical frames) |
| 576×320 → 320×576 | ~1.0× | **measured** | better (0.55 vs 0.48 median) |
| Scope's built-in FP8 (torchao eager, per-tensor) | **0.28×** (3.5× slower) | **measured: never use** | worse (0.29) |
| FP8 per-row + `torch.compile` | GEMMs 1.0–2.1× (microbenchmark) | not done (Phase 3 met its target without it) | low; gate on identity |
| CUDA graphs on the DiT, piecewise (`graphs.py`, `cuda_graphs`) | steady chunk −8.6%, switch chunk −9.6% headless; through Scope 16.8 → 18.4 fps generated; **onset unchanged** (queue-bound); +0.30–0.37 GiB VRAM | **measured, plugin default** (2026-12-01). SageAttention isn't captured on sm_120 (replays garbage), so it runs eagerly between per-layer graph segments; flash-attn 2 would be graph-safe but 1.3–1.7× slower. After Phase 3 the GPU was already busy 86% of a chunk, so this is close to the ceiling | none: bit-identical to eager |
| Frames handed to Scope as uint8 in host memory (`host_output`) | needed for graphs: Scope's sender copied each frame on the default CUDA stream behind the next chunk's queued work (playback fell to ~20 fps with graphs) | **measured, plugin default** | none: same bytes |
| Trim the queue when a switch chunk lands | onset ~1.8 → ~1.5 s with graphs (estimate): a command otherwise waits for ~0.8–1.5 s of content already committed ahead of it | **rejected by the user** (2026-12-01): continuous playback first | a visible jump in the motion at each command |
| `torch.compile` fusion of the elementwise ops (norms, RoPE, ACG blend, modulation) | copy, mul, cat and add alone take ~90 ms of a chunk's GPU time (profile); fusion would save part of it | candidate | rounding changes; gate on identity |
| Re-cache only the newest 3 frames on a user send (`recache_frames=3`) | switch chunk overhead +630 → **+183 ms** | **measured, plugin default** (Phase 3) | none seen (same onset) |
| RoPE in complex64 with cached tables (`fast_rope`) | **−5%** per chunk (LongLive rebuilds the table in float64 every call) | **measured, default** | none (rounding only) |
| Cache indices mirrored on the CPU (`index_mirror`, no `.item()` syncs) | **−2.5%** (920 host syncs per chunk removed) | **measured, default** | none (bit-identical) |
| Attention reads the cache through views (`lean_kv`) | **−2%** | **measured, default** | none (bit-identical) |
| 4 → 3 steps (1000/667/333) | **1.24×** (16.4 → 20.3 fps steady) | **measured, default** | none measured (ID 0.588 vs 0.567, 3 seeds) |
| NVFP4 W4A4 (sm_120 kernels) | ~1.5–2× over BF16 on the linear part, expected | not done, low confidence | medium; gate on identity |
| Decode on a second CUDA stream | at most ~21 ms per chunk (LightTAE decode, measured), ~50 ms with RIFE x2 | skipped so far: small; a candidate after CUDA graphs | none |
| RIFE x2 in the plugin (`rife.py`, Practical-RIFE v4.25), across chunk borders | display 16 → 32 fps (31 received); costs 29.5 ms per chunk, transient fits the DiT's | **measured, plugin default** | none (generated frames untouched) |

**Real time means content rate, not display rate.** Wan2.1 is trained at 16 fps, so natural-speed playback needs ≥ 16 *generated* frames/s. RIFE smooths the display but cannot fix a throughput shortfall.

## VRAM budget (target ≤ 12 GB; ~4 GB is used by the desktop at idle)

| Item | BF16 | Quantized |
|---|---|---|
| LongLive 1.3B causal DiT (+ merged LoRA) | ~2.8 GB | FP8 ~1.4 / NVFP4 ~0.8 GB |
| UMT5-XXL text encoder | ~11 GB | **not resident** (embedding bank; swap in for free text) |
| KV cache: reference sink + ~9-frame window at 576×320 (720 tokens/latent frame, 30 layers) | ~1.5–2 GB | FP8 KV ~1 GB |
| VACE blocks (Phase 1 only) | ~1.4 GB | — (dropped once prefill works) |
| Tiny VAE + RIFE + SCRFD/ArcFace (+ face-lock) | ~0.5–1 GB | — |
| Activations / workspace | 1–2 GB | — |
| **Total without text encoder** | **~7–9 GB** | **~5–6 GB** |
| **Measured (Phase 0, LongLive merged, 576×320, LightTAE, no VACE)** | **6.24 GiB alloc / 6.97 GiB reserved**; whole GPU ~10 GB incl. 1.6–2.7 GB desktop | — |
| **Measured (Phase 3, plugin: VACE, identity layer, streamed encoder buffers, 3 steps)** | **7.42 GiB alloc / 8.14 GiB reserved peak**; whole GPU 11,935 MiB incl. 3,318 MiB desktop | — |

VACE (1.37 GiB) only runs on the stream's first chunk. Parking it in CPU RAM between stream starts would free that much during the stream, but not the first-chunk peak. It's an unused lever.

## Components

| Component | Source |
|---|---|
| Host (UI, WebRTC, NDI, params, LoRA loading, plugins) | Daydream Scope |
| AR model | LongLive 1.3B (built into Scope); MemFlow / RewardForcing as alternates |
| Reference sink, RoPE re-index, drift guard, prompt compiler, embedding bank | **our Scope plugin `rtg-character`** |
| Character LoRA training | ai-toolkit (local, `C:\git\projects\ai-toolkit`), Wan2.1-T2V-1.3B |
| Character onboarding (one image → package) | `tools/onboard_character.py`: face-aware start-frame crop, ArcFace reference, prompt blocks, optional gallery |
| Character prep (gallery, LoRA dataset) | ComfyUI headless (`scripts/comfy_headless.ps1` + `tools/comfy_client.py`): Qwen-Image 2.1 edit (stills, ~30 s each), LTX-2.5 I2V (action clips) |
| Face metrics | insightface (SCRFD + ArcFace) on onnxruntime-gpu; DINOv2 for stylised characters |
| Decoder / interpolation | TAEHV `taew2_1` or LightTAE / Practical-RIFE |
| Quantization | TorchAO FP8 → LightX2V / comfy-kitchen / fouroversix NVFP4 (sm_120) |

## Process layout

- Real-time runs in **one Python process in WSL2 Ubuntu** (Scope + `rtg-character`). Models live on ext4, not `/mnt/c`.
- The viewer is a Windows browser at `http://localhost:8000`, or OBS via NDI.
- ComfyUI and ai-toolkit (native Windows) run **offline only**, never during a real-time session.
