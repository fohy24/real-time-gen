# Benchmark results

## Protocol

### Inputs
- **Characters** in `characters/<name>/`: `ref_576x320.png` and `ref_320x576.png` (neutral pose, medium shot, plain background), `char.txt` (the `{CHAR}` block), `scene.txt` (the `{SCENE}` block), and optionally `lora/`. Start with three: photoreal adult, stylised/anime, photoreal with distinctive features.
- **Action vocabulary** in `bench/actions.md`: 10 actions (8 large body actions + 2 harder), each with an `{ACTION}` text and a duration.
- **Session script:** idle 8 s → 10 actions, switching every 4 s → idle, looped for 10 minutes. The same script is used for every run, with **≥ 3 seeds per config** (see variance note below).

### Conditions
Note whether desktop apps were open, VRAM in use before launch (`smi_used_before_mib` in the run JSON), and GPU clock/power if it changed. Discard the first 3 chunks, except for time to first frame. Never run ComfyUI or another GPU job at the same time.

### Performance metrics
- **gen fps**: frames generated / wall time over steady-state chunks, *including* prompt-switch chunks
- **steady fps**: 12 frames / chunk p50, i.e. throughput between prompt switches
- **chunk p50/p95** (ms): non-switch chunks only
- **switch chunk** (ms): median latency of chunks on which the prompt changed (includes LongLive's KV re-cache)
- **TTFF**: cold = first chunk after load; warm = first chunk after a cache reset on the warm pipeline
- **peak VRAM**: `torch.cuda.max_memory_allocated()` / reserved, plus whole-GPU `nvidia-smi` (includes the desktop)

### Character metrics
- **ID median / ID p5**: ArcFace cosine (insightface buffalo_l), reference face vs **3 frames per chunk, averaged**. With no reference image (T2V), the reference is frame 6 of the stream ("self-consistency"). For stylised characters use DINOv2 crop similarity, and say which in Notes.
- **ID frontal**: median over chunks with mean |yaw| ≤ 25°. ArcFace similarity drops with head pose even for the same face.
- **ID trend**: median of the last minute minus median of the first minute. Needs ≥ 2 minutes of video.
- **Pose deviation** (`bench/motion.py`): per chunk, mean |middle frame − frame 0| over the body region (lower 70%), on brightness/contrast-normalised frames. A stream that never leaves the start pose scores ~0.33; acting streams score 0.46–0.58.
- **Responsiveness** (`bench/motion.py`): median frame-to-frame motion during action steps ÷ during idle steps. ~1.0 = actions requested but nothing extra moves; stock LongLive is 1.2–1.3.
- **Always report identity next to pose deviation and responsiveness.** A frozen stream keeps the reference's pose and expression and scores *high* identity (Phase 1b).
- **Action onset** (s), **action success** (%), **snap-back** (%): currently judged from frame strips at action mid-points (`scripts/wsl/frame_strips.sh`); a VLM judge is still to do.

### Tools
| Task | Command (WSL) |
|---|---|
| One benchmark run | `~/bench.sh --pipeline longlive --width 320 --height 576 --vae lighttae --merge-builtin-lora --seconds 30 --tag <tag>` |
| Identity scoring | `bash /tmp/ib.sh <tag> ...` (from `scripts/wsl/identity_batch.sh`; `--ref <img>` for a reference image) |
| Frame strips | `bash scripts/wsl/frame_strips.sh <tag> ...` → `bench/runs/frames/` |
| Markdown table | `python bench/summarize.py "p0_*.json"` (Windows or WSL) |

---

## Phase 0 results (2026-11-29)

**Setup:**
- Hardware and stack: RTX 5070 Ti 16 GB (sm_120, driver 617.14), WSL2 Ubuntu 24.04, Scope v0.2.5 (`2aced4de`), torch 2.9.1+cu128.
- SageAttention 2.2.0 active. Text encoder parked in CPU RAM via the embedding bank (`--te-mode bank`).
- Workload: text-to-video (no reference image), seed 42, 30 s of video per run. The prompt switches every 6 chunks (4.5 s) through 6 actions of the same character (`CHAR` / `ACTIONS` in `bench/scope_bench.py`).
- Desktop apps were open, using 1.6–2.7 GB of VRAM before each run.

### Performance

| Run | Pipeline | Res (W×H) | Decoder | Precision | LoRA merged | Gen fps | **Steady fps** | Chunk p50/p95 ms | Switch chunk ms | TTFF cold/warm s | Peak VRAM GiB (torch alloc/reserved) | GPU used peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p0_ll_576x320_wan | longlive | 576×320 | wan | BF16 | – | 7.25 | 8.2 | 1465 / 1512 | 2157 | 9.36 / 1.23 | 8.05 / 8.39 | 10710 |
| p0_ll_576x320_lightvae | longlive | 576×320 | lightvae | BF16 | – | 10.44 | 11.6 | 1033 / 1052 | 1729 | 2.58 / 0.92 | 7.22 / 7.52 | 9739 |
| p0_ll_576x320_tae | longlive | 576×320 | tae | BF16 | – | 11.04 | 12.4 | 970 / 1004 | 1663 | 2.17 / 1.00 | 7.04 / 7.35 | 9566 |
| p0_ll_576x320_lighttae | longlive | 576×320 | lighttae | BF16 | – | 11.18 | 12.5 | 962 / 974 | 1651 | 1.51 / 0.90 | 7.04 / 7.35 | 9619 |
| p0_ll_576x320_lighttae_fp8 | longlive | 576×320 | lighttae | **FP8 (Scope eager)** | – | **3.14** | 3.3 | 3600 / 3763 | 4924 | 4.91 / 3.65 | 6.06 / 6.29 | 9468 |
| p0_ll_320x576_lighttae | longlive | 320×576 | lighttae | BF16 | – | 11.91 | 13.5 | 888 / 898 | 1520 | 4.46 / 0.81 | 7.04 / 7.35 | 10116 |
| p0_ll_640x368_lighttae | longlive | 640×368 | lighttae | BF16 | – | 9.76 | 11.0 | 1095 / 1100 | 1956 | 1.80 / 0.97 | 8.03 / 8.38 | 11033 |
| p0_ll_832x480_lighttae | longlive | 832×480 | lighttae | BF16 | – | 5.04 | 5.6 | 2131 / 2168 | 3647 | 3.60 / 1.82 | 11.23 / 11.98 | 14746 |
| p0_mf_576x320_lighttae | memflow | 576×320 | lighttae | BF16 | – | 11.57 | 12.8 | 938 / 960 | 1576 | 1.31 / 0.85 | 7.53 / 7.80 | 10414 |
| p0_rf_576x320_lighttae | reward-forcing | 576×320 | lighttae | BF16 | (none) | 15.55 | 15.7 | 762 / 817 | 766 | 1.01 / 0.61 | 5.12 / 5.43 | 8158 |
| **p0_ll_576x320_lighttae_merged** | longlive | 576×320 | lighttae | BF16 | ✔ | **14.91** | **17.0** | 707 / 785 | 1218 | 1.35 / 0.61 | 6.24 / 6.97 | 9887 |
| **p0_ll_320x576_lighttae_merged** | longlive | 320×576 | lighttae | BF16 | ✔ | **14.86** | **17.1** | 702 / 770 | 1222 | 3.69 / 0.61 | 6.24 / 6.97 | 10125 |
| p0_ll_640x368_lighttae_merged | longlive | 640×368 | lighttae | BF16 | ✔ | 12.18 | 13.8 | 867 / 880 | 1543 | 2.45 / 0.73 | 7.20 / 8.01 | 11040 |
| p0_mf_576x320_lighttae_merged | memflow | 576×320 | lighttae | BF16 | ✔ | 14.45 | 16.0 | 748 / 757 | 1255 | 1.13 / 0.65 | 6.74 / 7.38 | 9929 |
| sanity (text encoder **resident**) | longlive | 576×320 | wan | BF16 | – | ≪ 1 | — | — | — | — | — | 15904 (oversubscribed) |

### Identity (self-consistency, T2V, text anchor only)

ArcFace cosine against frame 6 of the same stream. 41 chunks, 3 frames per chunk.

| Run | ID median | ID p5 | ID frontal (chunks) |
|---|---|---|---|
| p0_ll_576x320_wan | 0.394 | 0.317 | 0.420 (38) |
| p0_ll_576x320_lightvae | 0.364 | 0.268 | 0.374 (38) |
| p0_ll_576x320_tae | 0.389 | 0.309 | 0.421 (38) |
| p0_ll_576x320_lighttae | 0.374 | 0.285 | 0.384 (38) |
| p0_ll_576x320_lighttae_merged | 0.481 | 0.258 | 0.490 (38) |
| p0_ll_576x320_lighttae_fp8 | 0.291 | 0.225 | 0.299 (38) |
| **p0_ll_320x576_lighttae** | **0.570** | 0.362 | 0.572 (40) |
| **p0_ll_320x576_lighttae_merged** | **0.552** | **0.393** | 0.563 (39) |
| p0_ll_640x368_lighttae | 0.488 | 0.383 | 0.488 (41) |
| p0_ll_640x368_lighttae_merged | 0.452 | 0.357 | 0.452 (41) |
| p0_ll_832x480_lighttae | 0.490 | 0.301 | 0.490 (41) |
| p0_mf_576x320_lighttae | 0.457 | 0.306 | 0.462 (38) |
| p0_mf_576x320_lighttae_merged | 0.397 | 0.240 | 0.411 (38) |
| p0_rf_576x320_lighttae | 0.538 | 0.303 | 0.580 (31) |

### Microbenchmarks

**Attention kernels** (`bench/kernel_check.py`, 1×12 heads×4096 tokens×128, BF16): torch SDPA 1.467 ms · flash-attn 2.8.3 1.380 ms · **SageAttention 2.2.0 0.634 ms**. All three run on sm_120.

**FP8 GEMMs** (`bench/fp8_check.py`, 2160 rows = one 576×320 chunk):

| Shape (in→out) | BF16 | raw FP8 `_scaled_mm` | torchao eager, per-tensor (**Scope's path**) | torchao compiled, per-tensor | torchao compiled, per-row |
|---|---|---|---|---|---|
| 1536→1536 | 0.116 ms (88 TF) | 0.061 ms (168 TF) | 1.812 ms (6 TF) | 0.220 ms | 0.115 ms (88 TF) |
| 1536→8960 | 0.671 ms (89 TF) | 0.312 ms (191 TF) | 1.826 ms (33 TF) | 0.340 ms | 0.338 ms (176 TF) |
| 8960→1536 | 0.827 ms (72 TF) | 0.317 ms (187 TF) | 1.832 ms (32 TF) | 0.421 ms | 0.383 ms (155 TF) |

### Findings

1. **The text encoder must not stay on the GPU.** Scope keeps UMT5-XXL (FP8, ~6.7 GB) resident, which oversubscribes 16 GB. The Windows driver then pages to system RAM: 15.9/16.3 GB used, 100% "utilization" at only 84 W, and a 10 s run that never finished. With the embedding bank, 3.6 GB stays resident and generation peaks at 6.2–8.4 GiB (torch), about 10 GB for the whole GPU including the desktop.
2. **Decoder: LightTAE.** It is 1.54× faster than the full Wan VAE (7.25 → 11.18 fps) and looks very close in frame strips. TAE and LightVAE are slightly slower.
3. **Merging LongLive's built-in rank-256 LoRA gives +33%** (11.18 → 14.91 fps average; chunk 962 → 707 ms). Frames are visually identical. MemFlow gains the same (+25%). This is why RewardForcing, which ships a single checkpoint, looked fastest.
4. **Scope's FP8 option is 3.5× *slower* on sm_120.** torchao's eager dynamic quantization adds ~1.7 ms per linear layer, even though the raw FP8 GEMMs run 2.1–2.6× faster than BF16. FP8 is only a win together with `torch.compile`, and per-row scaling beats per-tensor.
5. **Resolution:** vertical 320×576 is as fast as 576×320 and scored the best identity in both runs. 640×368 costs 19% speed. 832×480 is 3× slower and peaks at 14.7 GB.
6. **Steady state already exceeds 16 fps** (LongLive merged: 17.0–17.1 fps). Prompt-switch chunks are the gap: 1.22 s vs 0.71 s, because of LongLive's KV re-cache. With one switch every 4.5 s the average is 14.9 fps; with one every ~10 s it would be ~16.1 fps. RewardForcing's switches cost nothing extra, but its character kept the previous action longer (frame strip at 27.5 s).
7. **Warm time to first frame is 0.61 s**, under target. Cold start is 1.1–3.7 s, so the pipeline should be pre-warmed at session start.
8. **Identity metric caveats:**
   - Self-consistency medians range 0.29–0.57. Head turns pull ArcFace down (e.g. 0.20–0.29 during "turns her head to look to her left"), and within the first action similarity slid from 0.71 to 0.51 over 5 chunks.
   - **Run-to-run variance is about ±0.1.** Merged and unmerged LongLive differ only in rounding, yet scored 0.48 vs 0.37 because the autoregressive rollouts diverge.
   - So single 30 s runs cannot rank configs closer than ~0.1. Phase 1 needs ≥ 3 seeds × 3 characters and ≥ 2 min runs to get a trend.
   - FP8 (eager, per-tensor) visibly hurt identity: 0.29.

### Phase 0 exit check

- [x] Baseline performance table for this card.
- [x] Fits in VRAM with desktop apps open: ~10 GB whole-GPU peak at 320×576 and 576×320, once the text encoder is parked.
- [x] Identity harness produces a per-chunk curve (`bench/runs/<tag>_identity.csv`).
- [x] Scope UI reachable from the Windows browser at `http://localhost:8000` (mirrored networking).

---

## Phase 1 results (2026-11-29): test character `mara`, one start image

**Setup:**
- Model: LongLive BF16, LightTAE, built-in LoRA merged, text encoder parked, 320×576, SageAttention.
- Start: VACE extension, with `characters/mara/ref_320x576.png` as frame 0.
- Prompts: `{CHAR}` + action + `{SCENE}` from the package; `bench/session_v1.json` (8 s idle, then 10 actions × 4 s, looped; a switch every 3.75 s, 28 switches per run). 120 s per run.
- **Identity = ArcFace vs `characters/mara/source.png`** (the one input image), 3 frames per chunk. Desktop apps open (1.4–3.0 GB VRAM in use before each run).

### Identity ceiling at stream resolution (`bench/calibrate_ref.py`)

| Image (downscaled to 320 px wide) | ArcFace vs source |
|---|---|
| the start frame itself (`ref_320x576.png`) | **0.972** |
| gallery: wave / three-quarter right / smile with teeth / laugh | 0.862 / 0.808 / 0.767 / 0.642 |

Resolution alone costs almost nothing. Expressions and head turns of the *same* face score 0.64–0.86.

### Gallery QC (24 views synthesized from the one image, full resolution)

| View group | ArcFace vs source |
|---|---|
| actions, mostly frontal (arms crossed, clap, point, hands on hips, sitting) | 0.93–0.94 |
| wave / drink / nod / over-shoulder | 0.85 / 0.82 / 0.73 / 0.72 |
| expressions | 0.64 (laugh) – 0.86 (eyes closed) |
| three-quarter views (yaw ±34–36°) | 0.71 / 0.81 |
| profiles (yaw 71–83°) | 0.55–0.56 |

### Streams

| Run | Reference re-sent (VACE R2V) | Steady fps | Avg fps (incl. switches) | ID median | ID p5 | ID trend (last − first min) | Pose deviation | Responsiveness |
|---|---|---|---|---|---|---|---|---|
| p1a_mara_i2v_s42 | never | 16.5 | 14.56 | 0.297 | 0.120 | **−0.191** | 0.478 | 1.23 |
| p1a_mara_i2v_s43 | never | 16.3 | 14.21 | 0.274 | 0.088 | −0.145 | 0.486 | 1.32 |
| p1a_mara_i2v_s44 | never | 15.8 | 13.62 | 0.261 | 0.107 | −0.109 | 0.458 | 1.17 |
| p1a_mara_text_s42 | text only, no start image | 15.3 | 13.68 | 0.260 | 0.170 | −0.059 | 0.577 | 1.27 |
| p1b_mara_i2v_noswitch_s42 | never; **idle prompt only** | 16.3 | 15.99 | 0.386 | 0.196 | −0.170 | 0.330 | n/a |
| p1b_mara_i2v_r2v1_s42 | **every chunk** | 11.2 | 10.39 | **0.529** | **0.474** | −0.014 | **0.318 (frozen)** | **1.04** |
| p1c_mara_i2v_r2v2_s42 | every 2nd chunk | 13.6 | 12.43 | 0.499 | 0.406 | −0.025 | 0.329 (frozen) | 1.02 |
| p1c_mara_i2v_r2v4_s42 | every 4th chunk | 16.4 (R2V chunks ~1.0 s) | 13.41 | 0.432 | 0.291 | −0.035 | 0.341 | 1.36 |

**Identity per 30 s window** (median):

| Run | 0–30 s | 30–60 s | 60–90 s | 90–120 s |
|---|---|---|---|---|
| never (s42 / s43 / s44) | 0.48 / 0.41 / 0.41 | 0.34 / 0.31 / 0.23 | 0.25 / 0.22 / 0.27 | 0.14 / 0.15 / 0.17 |
| text only | 0.30 | 0.29 | 0.23 | 0.23 |
| idle only, no switches | 0.52 | 0.43 | 0.33 | 0.25 |
| R2V every chunk | 0.55 | 0.52 | 0.50 | 0.53 |
| R2V every 2nd | 0.51 | 0.50 | 0.48 | 0.49 |
| R2V every 4th | 0.47 | 0.42 | 0.39 | 0.42 |

**Actions at their mid-points** (frame strips, seed 42):

| Action | Stock (never) | R2V every 4th | R2V every chunk |
|---|---|---|---|
| wave | ✔ | ✘ suppressed (ghost hand) | ✘ frozen |
| laugh / smile | ✔ | ✔ | ✘ frozen |
| arms crossed | ✔ | ✔ | ✘ frozen |
| clap | ✔ | ✔ | ✘ frozen |
| drink | ✔ natural | ✘ floating mug, no hands | ✘ frozen |
| arms crossed, 2nd loop (~95 s) | ✔ but the face has drifted | ✔ and still recognisably Mara | ✘ frozen |

### Findings

1. **The single-image path works end to end.** One generated image → package → a stream that starts exactly on it, at 16 fps steady.
2. **Stock identity decays within about a minute, even without actions.** With actions, the median falls from 0.41–0.48 (first 30 s) to 0.14–0.17 (last 30 s), below the text-only stream (~0.23–0.30). With the idle prompt only it still decays from 0.52 to 0.25. LongLive's 3-frame sink cannot hold a face, consistent with StreamAvatar's finding. Action switches only speed the decay up.
3. **Drift includes the scene:** a green tint, gradients and stray objects appear in the backdrop, and the eyes become over-saturated after ~60 s.
4. **Re-sending the reference (VACE R2V) stops the decay at any frequency tested** (trend −0.01 to −0.04), but it pulls the pose back toward the reference.
   - Every chunk or every 2nd: frozen, washed-out image, 11–14 fps.
   - Every 4th: identity holds at ~0.43, most actions happen (arms crossed, clap, smile), but some break (wave suppressed, a floating mug). Steady speed is unchanged except on R2V chunks (~1.0 s).
5. **Identity metrics need motion metrics beside them.** The frozen stream "wins" on identity.
6. **Phase 1 exit status:**
   - Model: LongLive.
   - Orientation: vertical 320×576.
   - Framing: waist-up (face 118 px).
   - Baselines: recorded above.
   - The README identity thresholds stay provisional. The calibration says same-face expressions score 0.64–0.86 at this resolution, so a median ≥ 0.60 *while acting* is a demanding but sensible target.

## Phase 2 results (2026-11-29): identity layer (`plugins/rtg-character`)

**Setup:** same as Phase 1a (mara, 320×576, LightTAE, merged LoRA, VACE-extension start, `session_v1`, 120 s, identity = ArcFace vs `source.png`, 3 frames per chunk). Stock baseline = the Phase 1a runs. With every feature off, the hooked attention is bit-identical to stock (`plugins/rtg-character/tests/check_identity.py`). Configurations are the presets in `rtg_character/identity.py`; all use one anchor = the package's own start image (single-image contract) unless noted.

### Seed 42 ablation (`scripts/wsl/sweep_phase2.sh`)

| Run | What's on | Steady fps | Avg fps | ID median | ID p5 | 0–30 s | 30–60 | 60–90 | 90–120 | Pose dev | Resp. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p1a_mara_i2v_s42 | stock | 16.5 | 14.6 | 0.297 | 0.120 | 0.48 | 0.34 | 0.25 | 0.14 | 0.478 | 1.23 |
| p1c_mara_i2v_r2v4_s42 | Phase 1: R2V every 4th chunk | 16.4 | 13.4 | 0.432 | 0.291 | 0.47 | 0.42 | 0.39 | 0.42 | 0.341 | 1.36 |
| p2a_sink_follow_s42 | (b) sink RoPE follow | 16.2 | 13.9 | 0.490 | **0.367** | 0.54 | 0.50 | 0.49 | 0.42 | 0.653 | 1.15 |
| p2a_anchor1_abs_s42 | (a) 1 anchor, fixed positions | 15.6 | 13.7 | 0.304 | 0.164 | 0.49 | 0.33 | 0.30 | 0.26 | 0.438 | 1.24 |
| p2a_anchor1_follow_s42 | (a)+(b) | 14.8 | 13.2 | 0.474 | 0.335 | 0.50 | 0.43 | 0.45 | 0.50 | 0.647 | 1.26 |
| p2a_anchor4_follow_s42 | (a)+(b), 4 anchors (source + ¾ L/R + smile) | 14.1 | 12.6 | 0.349 | 0.274 | 0.40 | 0.34 | 0.32 | 0.36 | 0.984 | 1.17 |
| p2a_anchor1_dva_s42 | (a)+(b)+(c) DVA (mean gain 2.64) | 14.5 | 13.0 | 0.459 | 0.366 | 0.50 | 0.45 | 0.46 | 0.44 | 0.506 | 1.20 |
| p2a_anchor1_dva_acg_s42 | (a)+(b)+(c)+(d) | 14.0 | 12.5 | 0.530 | 0.362 | 0.56 | 0.54 | 0.51 | 0.52 | 0.413 | 1.35 |
| p2a_anchor1_acg_s42 | (a)+(b)+(d) ACG | 14.1 | 12.6 | 0.555 | 0.346 | **0.61** | 0.55 | 0.52 | 0.57 | 0.497 | 1.35 |
| p2a_sink_acg_s42 | (b)+(d), **no extra anchor**: ACG on LongLive's own sink | 15.1 | 13.4 | **0.566** | 0.387 | 0.60 | **0.56** | 0.55 | 0.57 | 0.520 | **1.42** |
| p2a_sink_acg_late_s42 | sink_acg, steering only at t = 750/500/250 (e) | 15.2 | 13.3 | 0.555 | **0.437** | 0.60 | 0.54 | **0.58** | 0.54 | 0.589 | 1.28 |
| p2a_anchor1_acg_late_s42 | anchor1_acg, steering only at t = 750/500/250 (e) | 14.9 | 13.1 | 0.544 | 0.394 | 0.61 | 0.54 | 0.53 | 0.52 | 0.485 | 1.17 |
| p2a_stock_facer2v2_s42 | (f) no identity layer; **face-crop** VACE R2V every 2nd chunk | – | – | 0.531 | 0.444 | – | – | – | – | 0.716 | 1.07 |

### Three seeds (42, 43, 44), mean per configuration

| Configuration | Steady fps | Avg fps | ID median | ID p5 | 0–30 s | 30–60 | 60–90 | 90–120 | Pose dev | Resp. |
|---|---|---|---|---|---|---|---|---|---|---|
| stock (p1a) | 16.2 | 14.1 | 0.277 | 0.105 | 0.44 | 0.29 | 0.25 | 0.16 | 0.474 | 1.24 |
| sink_follow | 16.0 | 14.0 | 0.461 | 0.347 | 0.50 | 0.43 | 0.45 | 0.46 | 0.656 | 1.35 |
| anchor1_acg | 14.5 | 12.9 | 0.547 | 0.317 | 0.57 | 0.56 | 0.50 | 0.56 | 0.538 | 1.49 |
| **sink_acg** | **15.3** | **13.6** | **0.550** | **0.395** | 0.57 | 0.55 | 0.52 | 0.56 | 0.553 | **1.54** |

Per seed, sink_acg scores 0.566 / 0.545 / 0.539 (p5 0.387 / 0.364 / 0.434) and anchor1_acg 0.555 / 0.556 / 0.532.

### ACG tuning (`scripts/wsl/sweep_phase2c.sh`)

| Run | Change vs sink_acg | Steady fps | ID median | ID p5 | 0–30 s | 30–60 | 60–90 | 90–120 | Pose dev | Resp. |
|---|---|---|---|---|---|---|---|---|---|---|
| p2a_sink_acg_a05_s42 | ACG blend α 0.25 → 0.5 | 15.6 | 0.544 | 0.356 | 0.55 | 0.55 | 0.52 | 0.55 | 0.521 | 1.74 |
| **p2a_sink_acg_cache_s42** | **ACG also in the t=0 cache passes** | 14.9 | **0.584** | **0.448** | 0.61 | 0.57 | 0.57 | 0.58 | 0.539 | 1.39 |
| sink_acg_late (n=3: 42/43/44) | steering only at t = 750/500/250 | 14.6 | 0.547 | 0.407 | 0.56 | 0.54 | 0.54 | 0.55 | 0.595 | 1.35 |

A stronger blend does not help. Timestep gating matches plain sink_acg on average (0.547 vs 0.550) with a slightly better tail. Applying ACG when the clean K/V are written is the first change that moves both median and tail.

**sink_acg_cache over 3 seeds** (42 / 43 / 44): ID median 0.584 / 0.566 / 0.551 (**mean 0.567**), p5 0.448 / 0.413 / 0.449 (**mean 0.437**), responsiveness 1.39 / 1.73 / 1.33 (mean 1.48). This is the Phase 2 configuration and the plugin's default.

### 10-minute session (the exit criterion): `p2d_sink_acg_cache_10min_s42`

| Metric | Value | Target |
|---|---|---|
| Chunks / faces found | 801 / 801 | – |
| ID median (10 min) | **0.579** | ≥ 0.60 (stretch 0.70) |
| ID p5 | **0.448** | ≥ 0.45 |
| ID trend (last − first minute) | **−0.004** | no downward trend |
| Per-minute median, min 0–9 | 0.587, 0.584, 0.564, 0.568, 0.588, 0.570, 0.582, 0.579, 0.589, 0.582 | flat |
| Pose dev / responsiveness | 0.569 / 1.50 | not frozen (stock 0.474 / 1.24) |
| Steady / avg fps | 13.5 / 11.9 | ≥ 8 for Phase 2 |
| Hard cut at 4.2 min | none (RoPE table 16384) | – |

Actions in the **last** loop (9.3–9.9 min): wave ✔, laugh ✔, arms crossed ✔, clap ✔, drink ✔, scratch head ✔, shrug partial, look-left ✘. This is the same as stock in its first loop, but now sustained for 10 minutes, with a clean backdrop and no colour drift.

### Speed cost, interleaved in one process (`plugins/rtg-character/tests/speed_ab.py`)

Single runs move by about ±1 fps with desktop GPU load: Wallpaper Engine, video playback and browsers drew ~100 W and ~20% SM during these sweeps. So the presets were interleaved in one process, 2 rounds × 12 steady chunks each, idle prompt:

| Preset | ms / chunk | fps | vs stock |
|---|---|---|---|
| stock | 789 | 15.2 | 1.00× |
| sink_follow | 823 | 14.6 | 1.04× |
| sink_acg | 849 | 14.1 | 1.08× |
| sink_acg_cache | 862 | 13.9 | **1.09×** |

### Phase 2 exit check

- **Met:**
  - no downward trend over 10 minutes;
  - p5 at target (0.448 vs 0.45);
  - ≥ 8 fps;
  - action success the same as Phase 1 stock, and now held for 10 minutes.
- **Not met:** median 0.579 vs 0.60.
  - The gap is mostly expressions: laugh chunks score ~0.39 even when the face is clearly hers.
  - The same-face calibration says a laugh scores 0.64 at full resolution and lower in motion.
- **Rejected along the way:**
  - multi-view anchors (identity down, framing drift);
  - DVA at this strength (oversaturated colours);
  - face-crop R2V (halo, flicker);
  - a stronger ACG blend (no gain).

(f) **Face-crop R2V is rejected on sight:**
- The edge of the face cut-out shows as a bright ellipse ("halo") around her head.
- The sweater gets an over-sharpened texture, and colours shift darker.
- Every R2V chunk flips between a washed-out frame and a textured one; that flicker is the high motion median (4.15, about 2× any other run) with low responsiveness.
- Plants appear behind her late in the stream.

Identity per action, anchor1_acg (sink_follow / stock): idle 0.62 (0.53 / 0.33), arms crossed 0.62, nod 0.57, shrug 0.56, wave 0.51 (0.47 / 0.39), clap 0.51, drink 0.49 (mug over the mouth), **laugh 0.39** (0.42 / 0.21; eyes shut, mouth open).

Visual check (mid-point frames, first loop; late frames 94–119 s):
- sink_follow, anchor1_acg, anchor1_dva_acg: wave, laugh, arms crossed, clap and drink happen as in stock. Look-left fails as in stock. No freezing.
- Late frames: stock has a different-looking face, a green tint and clutter in the backdrop. sink_follow and anchor1_acg keep a clean backdrop and her face. With DVA the sweater and skin drift toward oversaturated orange.
- anchor4_follow: the only one where look-left happens (multi-view anchors allow head turns), but she drifts sideways in the frame (pose dev 0.98) and the face is less like her.

## Phase 2 follow-up (2026-11-30): live-test feedback

The live test in Scope's UI gave about 14 fps, with three complaints:
1. Each action repeats as long as the prompt stands.
2. Frame timing is uneven: 1–2 s freezes on a new prompt, and sudden speed-ups.
3. Prompt following is weak: "rotate the head counterclockwise" barely moves her. Changing clothing or the background is also wanted.

### Head-turn prompts: is the identity layer making her rigid? (`bench/session_head.json`, `bench/head_turn.py`, seed 42)

Max |yaw| in degrees reached during each 5 s prompt (+2 chunks):

| Prompt | stock | sink_acg_cache | head_acg_cache |
|---|---|---|---|
| "rotate the head counterclockwise" (user phrasing) | 3.9 | 6.0 | 4.6 |
| "rotate the head clockwise" | 6.0 | 5.7 | 4.1 |
| "tilt the head to the side" | 7.6 | 8.5 | 6.9 |
| "slowly turns their head to their left until their face is in profile, looking away from the camera" | 53.4 | 49.4 | **65.5** |
| "… to their right …" | 37.4 | 38.7 | **45.1** |
| "turns their body away from the camera and looks back over their left shoulder" | 47.1 | 76.1 | **86.4** |

- **The layer is not what stiffens her:** caption-style turns reach 38–86° with it, as much as stock or more.
- **The phrasing is:** imperative commands barely move the head even in stock. The model was trained on descriptive captions.
- So the plugin now rewrites commands into caption style (`rtg_character/director.py`, `to_caption`). For example, "rotate the head counterclockwise" becomes "slowly turns her head to her left until her face is in profile, then turns back to the camera".

### One-shot actions (`rtg_character/director.py`; `plugins/rtg-character/tests/run_plugin.py`, 60 s timeline of UI sends)

The director plays each sent action once for an estimated duration (2.25–4.5 s), then returns to a neutral stance. Repeat cues hold the action ("keeps …", "repeatedly", "until …") or extend it ("twice", "3 times"); "stop" returns to neutral at once. Clothing and scene sends update persistent prompt slots. Scope passes the same `prompts` object until the next Send, so re-sending identical text triggers the action again.

| `p2g_director_cache_s42` (sink_acg_cache) | Seen |
|---|---|
| wave → stops on its own | ✔ waves, then neutral 2 s later |
| "nods twice", "laughs", "claps her hands", "crosses her arms" | ✔ each once, then neutral |
| "keeps waving" → "stop" | ✔ waves for 6 s, stops on "stop" |
| "wearing a red leather jacket" | ✘ no change: whole-frame anchoring pins the sweater |
| "in a sunny park" | ✘ no change |
| identity over the 60 s | median 0.629, p5 0.487 |

- **Return to neutral:** gradual, taking about 2 s with the soft switch.
- **Crossed arms tend to linger:** the recent frames hold that pose.

### Prompt-switch cost and the text encoder

| Path for a new prompt mid-stream | Time | Side effects |
|---|---|---|
| Scope/bench default: move the whole 6.7 GB UMT5 encoder to the GPU and back | **3.6–12.6 s** | VRAM over the limit mid-stream; host RAM grew 10.4 → 13.5 GiB over 4 swaps (driver spill) |
| Encode on the CPU (autocast bf16, 8–12 threads) | 8–10 s | none (cosine 0.99975 vs GPU) |
| **Layer-streamed GPU encode** (`rtg_character/streaming_encoder.py`) | **0.18 s** | +0.6 GB VRAM peak, RAM flat. Output identical to the GPU encode (cosine 1.00000) |

**How it works:** weights are page-locked in place (`cudaHostRegister`, no copy). Blocks are prefetched on a side stream with `record_stream`; without it, freed blocks were reused while still in use, and the output was garbage. The plugin now uses this for every new prompt.

Switch chunks in the director runs:
- full KV re-cache (user sends): 1407–1530 ms;
- soft switch (automatic return to neutral, no re-cache): 777–801 ms, the same as a normal chunk (771–797 ms, 15.1–15.6 fps).

### Head + hair-only anchoring (`head_acg_cache`: sink follow + ACG on the head/hair tokens only, from `characters/<id>/head_tokens.npy`)

| Seed 42, 120 s session_v1 | Steady fps | ID median | ID p5 | 0–30 / 30–60 / 60–90 / 90–120 | Motion | Pose dev | Resp. |
|---|---|---|---|---|---|---|---|
| sink_acg_cache | 14.9 | 0.584 | 0.448 | 0.61 / 0.57 / 0.57 / 0.58 | ~2.3 | 0.539 | 1.39 |
| head_acg_cache | 15.1 | 0.590 | 0.404 | 0.61 / 0.59 / 0.56 / 0.59 | 3.02 | 0.444 | 1.44 |

- **Identity:** the same median; the tail is slightly lower.
- **Motion:** more of it, and bigger head turns (table above).
- **Clothing:** in the director timeline, "wearing a red leather jacket" turns the sweater into a zipped jacket in orange-red tones. It's a partial blend with texture artifacts, but it then persists.
- **Background:** "in a sunny park" still doesn't change it. A continuous shot resists an instant scene change, because each chunk continues the recent frames.

### Clothing and scene changes: what the body/background sink tokens do

Director timeline: red leather jacket sent at 23 s, sunny park at 35 s.

| Seed 42 | Jacket | Park | Persists | ID median / p5 (60 s director) | 2-min session_v1 ID / p5 / motion / pose dev |
|---|---|---|---|---|---|
| sink_acg_cache (whole start chunk anchored) | ✘ | ✘ | – | 0.629 / 0.487 | 0.584 / 0.448 / ~2.3 / 0.539 |
| head_acg_cache (body tokens kept, fading) | partial (zip, orange-red blend) | ✘ | ✔ | – | 0.590 / 0.404 / 3.02 / 0.444 |
| head_acg_cache_drop (body tokens always dropped) | ✔ | ✔ | ✔ | 0.399 / 0.305 | 0.352 / 0.200 / **6.03 / 1.086** (texture noise, sweater turns to mosaic) |
| **head_acg_cache + transition window** (drop 6 chunks after a clothing/scene send, then re-anchor) | ✔ red zip jacket | ✔ trees, lawn | ✔ to the end | **0.613 / 0.515** | (same as head_acg_cache between changes) |

- **The body/background sink tokens stabilise the stream, whatever they show.** Without them it degrades within seconds: an attention-sink effect.
- **The transition window gets both.** The tokens are dropped only while a change happens. Then `refresh_body_sink` copies the newest frames' clean K/V into those token slots (keys re-rotated to the sink's positions), while the head and hair keep the original image's tokens.
- **Caveats:** the jacket comes out as a red zip cardigan rather than leather (the sweater's texture carries over), and its colour drifts toward burgundy over the next 20 s.
- `head_acg_cache` with transitions is now the plugin default. Without `head_tokens.npy` the plugin falls back to `sink_acg_cache`.

### Second live test: stuck in the neutral stance (fixed)

Scope's UI delivers prompts two ways:
- **Graph editor:** sends a new `prompts` list.
- **Stream page's prompt box:** while streaming, it sends each prompt as a `transition` (`target_prompts`, blended over 4 steps) and leaves `prompts` at the old text.

The plugin read only `prompts` and discarded `transition`, so from the stream page only the first prompt ever arrived. Now both paths are commands for the director.

`tests/run_plugin.py --ui stream` reproduces the stream page (one-chunk transitions, unchanged `prompts`). `p2g_director_streamui_s42`:
- **Delivery:** all 11 of 11 sends reached the director.
- **Behaviour:**
  - wave / keep waving / stop / laugh / clap / wave acted out;
  - jacket and park changed and persisted.
- **Speed:** 14.8 fps steady.

### Close-out: the plugin default (`head_acg_cache`) on 3 seeds and 10 minutes

| Preset | 3-seed mean, 120 s: ID median / p5 / resp. / steady fps | 10 min (seed 42): median / p5 / trend | Per-minute median, 10 min | At minute 9 |
|---|---|---|---|---|
| sink_acg_cache (whole start chunk) | 0.567 / 0.437 / 1.48 / 13.9 | 0.579 / 0.448 / **−0.004** | 0.587 → 0.582, flat | clean sweater and backdrop; look-left ✘ |
| head_acg_cache (head + hair; plugin default) | 0.564 / 0.392 / 1.33 / 14.7 | 0.556 / 0.406 / **−0.057** | 0.596, 0.585, 0.568, 0.573, 0.562, 0.550, 0.544, 0.534, 0.548, 0.539 | look-left ✔. The sweater knit turns coarse and noisy, and the backdrop gets a green tint and an object at the edge |

Per seed, head_acg_cache: 0.590 / 0.561 / 0.543 (p5 0.404 / 0.357 / 0.415), responsiveness 1.44 / 1.30 / 1.25.

**The trade-off.** Anchoring only the head frees clothing, scene and head turns. But the body and background then drift slowly over minutes, and the face follows a little (−0.06 over 10 min). Whole-frame anchoring is stable for 10 minutes but pins the clothing and background.

**Candidate fix (not built yet):** whole-frame anchoring for stability, plus the transition window for clothing/scene changes. That means dropping the body tokens only during a change, then re-anchoring them on the new look.

### Drift fix: whole-frame anchoring plus clothing/scene transitions (`scripts/wsl/phase2_drift.sh`)

Candidates for the plugin default:
- **A** = `sink_acg_cache`: the whole start chunk anchored.
- **B** = `hybrid_acg_cache`: the whole start chunk follows, ACG boosts the head + hair only.

Both get the transition window for clothing/scene prompts (body tokens dropped for 6 chunks, then re-anchored on the new look). This works for any preset once `head_tokens.npy` exists.

| Preset | 3 seeds × 2 min: ID median / p5 / resp. | 10 min: median / p5 / trend | Head-turn max (left / right / over shoulder) | Director (stream-page path, 60 s): ID / jacket / park |
|---|---|---|---|---|
| head_acg_cache (previous default) | 0.564 / 0.392 / 1.33 | 0.556 / 0.406 / **−0.057** (knit noise, backdrop tint) | 66 / 45 / 86 | 0.613 / ✔ / ✔ |
| **A sink_acg_cache + transitions (new default)** | 0.567 / 0.437 / **1.48** | 0.579 / 0.448 / −0.004 | 49 / 39 / 76 | 0.629 / ✔ red zip top / ✔ trees |
| B hybrid_acg_cache + transitions | 0.569 / 0.437 / 1.30 | 0.578 / 0.455 / −0.007 (per minute 0.56–0.60) | 58 / 19 / 88 | 0.622 / ✔ / ✔ |

- **Both A and B remove the drift,** and both keep clothing and scene changes working.
- **A is the default:** equal identity and the most acting (responsiveness 1.48). B's head turns were mixed in one run (right only 19°).
- **What's still pinned:** the start chunk's clothing and background stay anchored unless a clothing/scene prompt opens a transition, which is what keeps 10-minute sessions clean.
- **B at minute 9.5:** clean, except a faint pale patch on the backdrop; wave, laugh, crossed arms, clap and drink happen.

### Resource headroom while streaming (for a local prompt-enhancer LLM)

WSL RAM: Scope's process ~11 GiB with the streamed encoder, 22 GB cap. CPU: ~92% idle (the generation loop uses about one core). GPU: no room (11 GiB peak + ~2.7 GB desktop on 16 GB, and any GPU work costs frames).

## Phase 3 results (2026-11-30): speed to target, with the quality gates

Same protocol as Phase 2: mara, 320×576, LightTAE, merged LoRA, identity preset `sink_acg_cache`, desktop apps open. Speed changes were A/B'd interleaved in one process (`plugins/rtg-character/tests/speed_ab.py`). The gates ran on 3 seeds × 2 min plus 10 min (`scripts/wsl/phase3_validate.sh`).

### Where a chunk's time went (`plugins/rtg-character/tests/profile_chunk.py`, 4 steps, Phase 2 code)

| Block | Steady chunk (ms) | User-send chunk (ms) |
|---|---|---|
| denoise (4 steps) | 599 | 608 |
| clean_kv_cache (the chunk re-run at t=0 to store its K/V) | 148 | 150 |
| recache_frames (LongLive re-runs up to 12 cached frames under the new prompt) | 0 | 582 |
| text_conditioning | 0 | 45 |
| decode (LightTAE) | 21 | 21 |
| **Total** (with per-block syncs) | **766** | **1808** |

- The GPU was busy 73% of a free-running chunk (654 of 892 ms under the profiler), over 20,485 kernel launches.
- **920 host syncs per chunk:** LongLive reads its cache indices back from the GPU (`.item()`) in every attention layer.
- Linear layers take 52% of GPU time.
- Decode is only 21 ms, so overlapping it on a second stream was not worth building.

### Changes (each A/B'd interleaved in one process)

| Change (`identity.py` flag / plugin param) | ms per chunk | Output |
|---|---|---|
| `fast_rope`: RoPE in complex64 with cached tables. LongLive rebuilds its table in float64 on every call, and FP64 runs at 1/64 rate on GeForce cards | 783 → 745 (**−5%**) | rounding only (mean pixel diff 0.004) |
| `index_mirror`: cache indices mirrored on the CPU, so no `.item()` syncs | 783 → 764 (**−2.5%**) | bit-identical |
| both | 783 → 727 (−7%) | |
| `lean_kv`: attention reads the cache through views instead of cloning the window in every layer | 731 → 717 (**−2%**) | bit-identical |
| `recache_frames=3`: on a user send, re-cache only the newest 3 latent frames (stock: up to 12) | send overhead +630 → **+183 ms** | same onset (below) |
| **3 denoising steps**, 1000/667/333 instead of 1000/750/500/250 | 16.4 → **20.3 fps** steady | gated below |

Re-cache cap: plugin path, director timeline, 60 s, seed 42, 4 steps (`p3a_*`):

| Frames re-cached | Steady ms | User-send chunk ms | ID median / p5 | Pose dev / resp. |
|---|---|---|---|---|
| up to 12 (stock) | 775 | 1405 | 0.629 / 0.488 | 0.589 / 1.47 |
| 6 | 782 | 1092 | 0.613 / 0.477 | 0.625 / 1.57 |
| **3 (default)** | 787 | **970** | 0.620 / 0.497 | 0.630 / 1.42 |

Denoising steps: bench, session_v1, 120 s, seed 42 (`p3b_*`):

| Steps | Steady / avg fps | ID median / p5 | Pose dev / resp. |
|---|---|---|---|
| 4: 1000/750/500/250 | 16.4 / 14.5 | 0.589 / 0.457 | 0.543 / 1.28 |
| 3: 1000/750/250 | 20.3 / 17.4 | 0.596 / 0.465 | 0.503 / 1.43 |
| **3: 1000/667/333 (default)** | 20.3 / 17.5 | 0.604 / 0.462 | 0.492 / 1.43 |

### VRAM: two leaks of the text encoder

The first validation peaked at **15,614 MiB whole-GPU** (3,087 MiB of it desktop) against the 12 GB target. Torch had allocated at most 7.9 GiB while streaming, but reserved 11.35 GiB.

- **At load, Scope moves the 6.7 GB UMT5 encoder onto the GPU** (`LongLivePipeline.__init__`), next to the DiT, VACE and the unmerged LoRA: 10.3 GiB allocated before the bank parks it. Fix: load inside `embedding_bank.text_encoder_on_cpu()` (plugin, and the bench in bank mode). The bank only ever streams the encoder.
- **The streaming encoder allocated each block's weights on its side stream.** The CPU queues all 24 blocks before the GPU frees any, so that stream's pool grew to ~3.8 GiB and stayed reserved, and the main stream couldn't reuse it. Fix: two fixed GPU buffers (~0.4 GB), double-buffered with CUDA events. Output identical to the full-GPU encode (cosine 1.00000, max diff 0), still 0.18 s per prompt.
- Also: `empty_cache` once after setup, and the RoPE table cache capped at 16 entries (a chunk uses one table). Cap 16 vs 128, interleaved over 6 rounds in one process (`tests/regress_ab.py`): 690 vs 687 ms per chunk, so no speed cost.

| Plugin path, prompt every 4 s | Before (`p3e`) | After (`p3f_vram_every4s_s42`) |
|---|---|---|
| Load peak, torch allocated | 11.0 GiB | **4.74 GiB** |
| Streaming peak, allocated / reserved | – / – (load peak dominated) | 7.42 / 8.14 GiB |
| Whole-GPU peak (nvidia-smi once a second, load included) | ≈ 15.6 GB (bench `p3d`, same load path) | **11,935 MiB = 11.66 GiB**, of which 3,318 MiB desktop before the run |

Bench path, `p3d` → `p3f_sink_acg_cache_3step_vram_s42` (allocated / reserved GiB, whole-GPU MiB): loaded 10.31 / 10.98 / 14,599 → 4.04 / 4.71 / 8,053; after the first chunk 5.77 / 10.06 / 13,677 → 6.12 / 7.52 / 10,952; peak reserved 11.35 → 8.67, whole-GPU peak 15,614 → 12,406 (desktop 2,952; the bench still re-caches all 12 frames on every switch).

### Time to first frame

- **Cold, the first chunk after load took 3.4–13.2 s:** LongLive's flex-attention autotune plus cuDNN/cuBLAS set-up. The first streamed encode took ~1.5 s.
- **The plugin now warms up at load** (`warmup`, on by default): one streamed encode, a chunk from the start image, and a chunk with a prompt switch (so the 3-frame re-cache runs once too). Then it resets to a fresh pipeline.
- Shipped plugin: the warm-up adds **10.6–12.3 s** to loading, and the stream's **first chunk takes 648–839 ms** (`p3i`, `p3g`). `p3i` ran right after a WSL restart had cleared the kernel cache. The bench's warm restart measured 0.955 s.

### Gates: the new defaults vs the Phase 2 baseline (both `sink_acg_cache`)

| | Phase 2 baseline (4 steps) | Phase 3 defaults | Gate |
|---|---|---|---|
| 3 seeds × 2 min: ID median / p5 | 0.567 / 0.437 | **0.588 / 0.451** (0.606, 0.581, 0.577) | median drop ≤ 0.03: ✔ (+0.021) |
| Responsiveness / pose dev (3 seeds) | 1.48 / – | 1.55 / 0.505 | not frozen ✔ |
| Action success: mid-point frames, first loop, 9 actions × 3 seeds (nod needs motion, so excluded). Sheets: `runs/frames/p3_actions_4step_vs_3step_s4*.png` | 17/27 clear (63%); 69% with half credit for partial | **19/27 clear (70%)**; 76% | drop ≤ 10 points: ✔ (+7) |
| 10 min: ID median / p5 | 0.579 / 0.448 | **0.587 / 0.459** | ✔ |
| 10 min: per-minute median | 0.587 0.584 0.564 0.568 0.588 0.570 0.582 0.579 0.589 0.582 | 0.617 0.605 0.579 0.588 0.584 0.575 0.591 0.571 0.594 0.572 | see below |
| Steady fps (bench) | 13.9 | **20.7** (3 seeds) | |
| Sustained fps, plugin, a user send every 4 s (stream-page path, 60 s, 14 sends re-cached + 10 automatic returns) | ~12 | **20.7** (`p3i`, shipped plugin, quiet desktop: 21.9 steady); 19.3 (`p3e`); 16.6 with a video playing on the desktop (`p3g`) | ≥ 16 ✔ |
| Plugin over those 60 s: ID median / p5, pose dev / resp. | – | 0.646 / 0.533, 0.429 / 1.12 (`p3e`); 0.645 / 0.524, 0.458 / 1.10 (`p3g` and `p3i`: same seed, same frames) | |
| User-send chunk | 1.34–1.53 s | **0.73–0.76 s** (0.9 s when the prompt is new and needs encoding) | |
| Peak VRAM, whole GPU, desktop apps open | 11.9 GB (`p2a` bench); ~15 GB plugin at load | **10.95–11.66 GiB** (plugin; desktop 2.6–3.2 GiB of it) | ≤ 12 GB ✔ |
| Time to first frame (the user's first stream after load) | 3.4–13.2 s (cold) + 5 s of WebRTC set-up | **0.90 s end to end** (WebRTC client through Scope's server). Headless 0.65–0.84 s, with the warm-up at load (0.65 s even with the kernel cache cleared by a WSL restart) | < 1.5 s ✔ |
| Displayed fps | 16 | **31 received** (RIFE x2 in the plugin, 32 nominal) | ≥ 24 ✔ |

**The 10-minute trend.** `identity_batch`'s trend (last minute − first) reads −0.046, but that's a higher start, not drift. The 3-step stream opens at 0.617 / 0.605, then settles. Minutes 2–9 are flat (0.571–0.594, slope −0.0005/min) at the same level as Phase 2 (mean 0.582 vs 0.578).

### Speed depends on what else the desktop draws

The same code ran ~18% slower in the afternoon. YouTube was playing in Brave and Wallpaper Engine was animating: the desktop held 3.0–3.5 GB of VRAM and drew ~12–14% GPU at ~70–80 W while idle.

| Measurement | Morning | Afternoon |
|---|---|---|
| Phase 3 flags off / on, 4 steps, interleaved in one process (`speed_ab.py`) | 783 / 717–727 ms | 926 / 856 ms (the flags still save 7.5%) |
| Plugin, a send every 4 s: steady chunk | 578 ms (20.8 fps) | 681–799 ms (15.0–17.6 fps) |
| Bench, 3 steps: steady chunk | 580 ms | 684 ms, stepping up to 800 ms mid-run |

- **It isn't the VRAM fix.** Scope's old load path (encoder on the GPU, then parked) and the new one ran equally slow back to back: 690 / 799 ms, at the same GPU clocks (2,887 MHz SM, 14,001 MHz memory). Even the Phase 2 code path (all flags off) is 18% slower than in the morning.
- **Both GPU and CPU are shared:** the desktop's 3D and video work time-slices the GPU, and a chunk already leaves the GPU idle ~27% of the time while Python launches kernels.
- **Consequence:** the 16 fps target holds with a light desktop (19.3 fps sustained with sends every 4 s). With a video playing it drops to ~15–16. The plugin then reports a lower playback rate, so playback slows slightly rather than stutters. More headroom needs CUDA graphs (cuts the launch overhead) or a lighter desktop.

### End to end through Scope's server (after the user's live test showed ~15 fps)

All the numbers above are **headless**: `run_plugin.py` times the pipeline call itself. A viewer gets what Scope's server delivers, so `tests/webrtc_e2e.py` (`scripts/wsl/e2e_stream.sh`) now measures that the way the browser does:
- load over the REST API;
- one WebRTC session (VP8, a `parameters` data channel);
- a stream-page prompt send every 4 s;
- a timestamp on every received frame.

What Scope does with the frames (`scope/server/pipeline_processor.py`, `tracks.py`):
- **The worker calls the pipeline back to back, with no backpressure.** Each chunk's 12 frames go into a 24–30-frame output queue, and frames that don't fit are **dropped** silently.
- **Playback drains that queue at the pipeline's reported `frame_rate`,** which the plugin caps at 16 (Wan's content rate). So no viewer sees more than 16 fps. Generating faster than 16 only buys headroom, or, without pacing, dropped frames.
- **The stream page sends its own step list** (`settings.denoisingSteps`, which falls back to `[1000, 750, 500, 250]`) whenever the stream is built in the graph editor. It never picks up this pipeline's default. The user's live test therefore ran **4 steps** (server log: `denoising_step_list: [1000, 750, 500, 250]`; 3,033 frames out in 206 s = 14.7 fps).

One server, three sessions of 60 s, prompt every 4 s (quiet desktop):

| Session | Generated on the server | Dropped (plugin's estimate from the queue) | Received by the client | Gap median / p95 / max | Stalls > 150 ms |
|---|---|---|---|---|---|
| A: the user's test (stream page's 4 steps, no pacing) | 15.5–15.9 fps | 51, all before the client connected | 15.62 fps | 63.9 / 67.3 / 121 ms | 0 |
| B: 3 steps, no pacing | 19.0–20.1 fps | **250 of 1,185 (21%)**: jerky, sped-up motion | 15.79 fps | 63.3 / 67.1 / 91 ms | 0 |
| C: plugin as fixed (stock list → 3 steps, pacing) | 17.8–18.6 fps (+11 s spent waiting) | **0** | 15.75 fps | 63.5 / 67.7 / 130 ms | 0 |

**The fixes:**
- **Pacing (`pipeline.py`).** Before a steady chunk, the plugin waits until Scope's queue (found through the caller, `PipelineProcessor.process_chunk`) has drained to 4 frames plus what playback consumes during one generation. A user send never waits. The reported `frame_rate` now comes from generation time with waits excluded. The queue then holds ~2–16 frames, which also keeps prompt latency low.
- **Steps.** The stream page's stock list `[1000, 750, 500, 250]` is replaced by the pipeline's own steps, with a log line saying so. Any other list is honoured.
- **Logging.** The plugin's INFO lines reach Scope's log now: commands, plus every 10 s the generated fps, playback rate, time spent waiting and estimated drops. Scope had set the root logger to WARNING.
- **First frame: 5.2 s → 0.90 s end to end.** Scope hands aiortc Google's STUN server when no TURN credentials are set. From WSL it goes unanswered, and aiortc waits its 5 s timeout before answering every offer (ICE gathering 5.0 s → 20 ms after the fix). The plugin drops that default STUN server at registration (`plugin.py`; `RTG_KEEP_STUN=1` keeps it). A same-machine browser connects over host candidates either way, which is also how the user's sessions connected while STUN was timing out.

**Notes:**
- Received fps stays ~1.6% under 16 because of the pacing overhead in Scope's playback track.
- With pacing the server generates ~8% slower than without (18 vs 19.5 fps), probably because the GPU idles between chunks. That still leaves ~12% headroom above 16.
- On a busy desktop (−18%) generation would fall to ~15 fps, and playback slows to match rather than stuttering.

### RIFE x2: a 32 fps display (`rtg_character/rife.py`)

**Weights.** Scope's own `rife` artifact: Practical-RIFE v4.25 HDv3, `flownet.pkl` (21.4 MB) + `config.json`, from Hugging Face `daydreamlive/RIFE` into `~/.daydream-scope/models/RIFE` (`scripts/wsl/download_rife.sh`).

**Why inside the plugin, not Scope's RIFE graph node.** Scope's node has three problems here:
- it interpolates only within a chunk (12 → 23 frames), so one in-between frame is missing at every chunk border;
- it plays at its measured output rate, so playback speed would follow generation speed;
- the plugin's pacing would only see the node's input queue.

The plugin instead interpolates from the previous chunk's last frame, so each chunk becomes exactly 24 frames, `frame_rate` doubles to 32, and pacing keeps working on the real playback queue. The identity monitor still sees only the generated frames. It's the load param `interpolation`: on by default, off automatically without the weights.

Cost on real stream frames (`tests/rife_check.py`, 12 → 24 frames per chunk, bf16):

| Pairs per IFNet pass | ms per chunk | Extra VRAM (transient) |
|---|---|---|
| 12 (all at once) | 24.0 | 1,745 MiB |
| 6 | 25.7 | 954 MiB |
| **4 (default)** | 29.5 | 691 MiB |

End to end, the plugin's defaults including RIFE, WebRTC client, 60 s, a send every 4 s:

| | No RIFE (session C) | RIFE x2, pairs of 6 | RIFE x2, pairs of 4 (default) |
|---|---|---|---|
| Received | 15.75 fps | 30.94 fps | **30.98 fps** |
| Gap median / p95 / max | 63.5 / 67.7 / 130 ms | 32.4 / 40.0 / 125 ms | 32.4 / 41.7 / 101 ms |
| Stalls > 150 ms, dropped | 0, 0 | 0, 0 | 0, 0 (5 after the client left) |
| Generated on the server (content fps, waits excluded) | 17.8–18.6 | 16.8–17.7 | 17.4–17.8 |
| First frame after the offer | 0.90 s | 0.92 s | 0.89 s |
| This process: peak allocated / reserved | 7.42 / 8.17 GiB (`p3g`) | – | **7.38 / 8.06 GiB** |
| Whole GPU peak (desktop share) | 10.95 GiB (2.6 GiB, `p3i`) | 12.26 GiB (3.1–3.8 GiB) | 12.22 GiB (3.3–3.4 GiB) |

- **RIFE costs no peak VRAM** with pairs of 4: its transient fits inside the DiT's own per-chunk transient (~1.4 GiB above resident).
- **Whether the whole card stays ≤ 12 GiB depends on the desktop:** about 8.8 GiB of this process plus whatever the desktop holds (2.6–3.5 GB here).
- **Headroom** above the 16 fps content rate is ~9% with RIFE, ~12% without.
- **Received rate** sits ~3% under 32, from the pacing overhead in Scope's playback track.

Visual check: the in-between frames are clean, also across chunk borders (`runs/frames/rife_border_check.png`). Ten consecutive received frames mid-wave show the hand moving smoothly, with no doubled fingers or ghosting.

**The user's own browser (2026-11-30):** after a server restart, the stream looks smooth at 32 fps.

### Phase 3 exit check

- **Met:**
  - ≥ 16 generated fps sustained with a user send every 4 s. Headless: 20.7 on a quiet desktop, 16.6 with a video playing. Through Scope's server with pacing: ~18 generated, 15.75 fps received, 0 frames dropped.
  - Time to first frame: 0.89–0.90 s end to end, after the STUN fix (0.65–0.84 s headless).
  - Identity held: +0.021 over 3 seeds, 10 minutes flat after minute 2.
  - Action success held: +7 points.
  - Display: **31 fps received** with the plugin's RIFE x2 (target 24, stretch 32).
- **Borderline:** the whole-GPU peak is 10.95–12.22 GiB, depending on the desktop's share (2.6–3.5 GB). This process peaks at ~8.8 GiB. Parking VACE between stream starts would free 1.4 GiB during the stream if needed.
- **Not built** (not needed for the target): decode overlap (21 ms), `torch.compile` / CUDA graphs, FP8 per-row, NVFP4. CUDA graphs are the next lever if 16 fps must hold on a busy desktop.
- **Still open from Phase 2:** the identity median is 0.588 vs the 0.60 target, mostly laughs and occlusions.

## Phase 4 results (2026-11-30): action layer

### Measuring actions automatically (`bench/pose_track.py`, `bench/action_score.py`)

Action success used to be judged by eye from mid-point frames, and onset wasn't measured. Phase 4 needs both for every variant, so it now has a scorer.

**How it works:**
- **Tracking:** MediaPipe Tasks runs on the CPU on every frame, in its own venv (`scripts/wsl/07_pose_env.sh`; ~50 ms per frame). It uses the pose landmarker (heavy) and the face landmarker (blendshapes + head rotation).
- **One signature per action**, measured in shoulder widths (S) from the body landmarks:
  - wave: a hand raised to shoulder height, at the side;
  - clap: the hands together in front of the chest;
  - arms crossed: both forearms pointing inward and level;
  - point: a hand raised at the side;
  - shrug: both hands up and apart;
  - drink: a hand at the mouth;
  - scratch head: a hand beside the head.

  Head actions use the face: yaw ≥ 20° for look, a pitch range ≥ 8° for nod, jawOpen + smile for laugh.
- **Success** = the signature holds for ≥ 3 frames running in the action's window.
- **Onset** = from the send to the first movement of that signature. Headless runs measure only the model's part; `tests/webrtc_e2e.py --save` adds what a viewer waits for.
- **Release** = from the action's planned end until the pose is back at neutral.

**Calibration.** Thresholds were set by eye on frames from the Phase 3 runs and the Phase 4 runs. Check: the Phase 3 bench runs (full session captions, 3 seeds) score **56/78 = 72%**, against 70% judged by eye in Phase 3.

**Limits:**
- At 320×576 the shoulders span ~57% of the frame width, so a hand can't move more than ~0.87 S sideways before it leaves the frame. "Point" therefore means a hand raised at the side.
- A mug held at the chin rather than the lips counts as a miss.
- Arms crossed low sit at the frame's bottom edge. The scorer reads the elbows' presence there, not their visibility.

### Baseline: short commands, typed as a user would (`bench/timeline_p4_actions.json`, `scripts/wsl/phase4_actions.sh`)

**Protocol:**
- The 10 vocabulary actions as short commands: "wave", "nod", "laugh", "look to the left", "cross your arms", "clap your hands", "point to the left", "shrug", "drink some coffee", "scratch your head".
- One send every 7 s on the stream-page path, through the plugin with its defaults.
- 3 seeds × 75 s (`p4a_base_s42/43/44`).

| Per action, 3 seeds | Full captions (Phase 3 bench runs) | **Short commands, plugin as shipped** |
|---|---|---|
| wave | 9/9 | **0/3**: she stands still |
| nod | 0/9 | 0/3 |
| laugh | 9/9 | 1/3 |
| look (left) | 4/9 | 2/3 |
| arms crossed | 9/9 | 3/3 |
| clap | 9/9 | 3/3 |
| point (left) | 2/6 | 0/3 |
| shrug | 2/6 | 0/3: no gesture |
| drink | 6/6 | 0/3: mug raised to the chin, no sip |
| scratch head | 6/6 | 3/3 |
| **All** | **56/78 (72%)** | **12/30 (40%)** |
| Action motion / idle motion (S/s) | 0.11–0.13 / 0.023–0.048 | **0.05–0.06** / 0.027 |
| ArcFace median / p5 | 0.588 / 0.451 | 0.624–0.653 / 0.51–0.56 (she barely moves) |

**What a user gets is much weaker than what the benchmark measured.** The director only rewrote a short command into a bare verb: "wave" became "waves", and the model mostly ignores that. The benchmark always used the full session captions. This is also the "movement feels reduced" complaint: actions that do happen move half as much (0.05 vs 0.12 S/s).

### Phrasing sweep for the weak actions (`bench/timeline_p4_phrasing.json`, `p4b_phr_s42/43/44`)

Each caption was sent as typed text, given 4 s (`min_action_s=4`) and followed by ~4 s of neutral. 3 seeds:

| Caption | Success | Signature peak per seed | Seen in the frames |
|---|---|---|---|
| nod: "nods slowly in agreement with a small smile" (session) | 0/3 | pitch range 4.3 / 3.0 / 2.6° | |
| nod: "nods her head up and down several times, saying yes" | 0/3 | 1.8 / 2.2 / 2.7° | |
| nod: "nods vigorously, her chin dipping down and up" | 0/3 | 5.6 / 4.8 / 2.7° | head still in frames 0.4 s apart |
| nod: "dips her head forward and lifts it back up, nodding yes" | 0/3 | 4.8 / 3.3 / 5.7° | |
| look: "turns her head to look to her left, then back at the camera" | 1/3 (2/3 in the baseline) | yaw 30 / 20 / 16° | **library** |
| look: "slowly turns her head to her left until her face is in profile, then turns back to the camera" | 0/3 | 9 / 11 / 8° | too slow for 4 s (the Phase 2 head study gave it 5 s) |
| point: "points towards the left side of the frame with her right hand" (session) | 3/3 | lateral 1.16 / 1.24 / 1.15 S | raised fist at the side |
| point: "raises her right arm and points with her index finger to the left side of the frame, looking where she points" | 3/3 | 0.94 / 0.93 / 0.94 S | index finger raised at the side, pointing up. **Library** |
| point: "stretches her right arm out to the side and points off-screen to the left with her index finger" | 3/3 | 0.77 / 0.92 / 0.95 S | the same, pointing up |
| shrug: "shrugs her shoulders with palms turned up and a puzzled expression" (session) | 2/3 | | |
| shrug: "shrugs, raising both shoulders and both open hands with palms up, as if saying I don't know" | **3/3** | | both hands up, palms open. **Library** |
| shrug: "lifts both shoulders up to her ears and spreads both hands with palms up in a big shrug" | 1/3 | | overshoots (arms behind the head) |

- **Any full caption gets a point:** 9/9, against 0/3 for the bare "points to the left". At this framing her right hand is already at the frame's edge, so the finger points up beside her face rather than to the left.
- **No phrasing makes her nod.** The head's pitch range stays at the idle level (2–6°).

### Action library, release, livelier neutral (`scripts/wsl/phase4_ab.sh`, the baseline protocol, 3 seeds each)

The new director switches (`rtg_character/director.py`):
- `action_library`: a plain command gets the library's measured caption. Anything with extra detail ("wave with your left hand") keeps the user's own words.
- `release`: a hand action ends with an active release caption for 2 chunks ("uncrosses her arms and lets them hang relaxed at her sides", "lowers the mug out of view …"), re-caching 3 frames. Then the soft switch to neutral, as before.
- `neutral=lively`: "… breathing and blinking naturally, shifting her weight slightly and moving her head a little" instead of the static stance.
- `return_recache`: re-cache on the automatic return to neutral, without a release caption. It separates the re-cache's effect from the caption's.

| Variant | Actions | Onset median / p90 (model part) | Lingered (of 24 release checks) | Motion idle / actions (S/s) | ArcFace median (mean of 3) / p5 | Steady fps |
|---|---|---|---|---|---|---|
| Baseline (Phase 3 plugin) | 12/30 (40%) | 0.47 / 1.67 s | 5 | 0.027 / 0.05–0.06 | 0.639 / 0.51–0.56 | 20.7–21.0 |
| **Action library** | **27/30 (90%)** | 0.56 / 1.16 s | 5 | 0.027 / 0.11–0.12 | 0.633 / 0.46–0.49 | 19.9–20.4 |
| Library + release | 27/30 (90%) | 0.56 / 1.11 s | **2** | 0.022 / 0.13–0.17 | 0.633 / 0.45–0.48 | 19.4–20.5 |
| Library + release + lively neutral | 27/30 (90%) | 0.56 / 0.96 s | 2 | **0.040** / 0.15–0.18 | 0.618 / 0.46–0.51 | 20.4–20.7 |
| Library + re-cache on return, no release caption | 26/30 (87%) | 0.50 / 1.09 s | 5 | 0.027 / 0.12–0.13 | 0.630 / 0.46–0.49 | 20.8 |

With the library, every action except nod succeeds 3/3 (nod 0/3: the model). Seen in the frames:
- **Release:** in seeds 42 and 44 she lets go of crossed arms within ~0.7 s. In seed 43 her arms stay crossed until the next send, with or without the release caption.
- **Re-cache alone** (no release caption) doesn't reduce lingering. The caption describing the motion does.
- **Lively neutral:** small head tilts and expression changes. It looks natural, not fidgety. Idle motion goes from 0.022 to 0.040 S/s, at −0.015 ArcFace (gate: ≤ 0.03).
- **Release cost:** 7 more re-caches per 75 s (17 hard switches vs 10), +~150 ms each. That's ~1.4% sustained, absorbed by the pacing.
- **Laugh threshold.** It was recalibrated before this table (jawOpen ≥ 0.15 with smile ≥ 0.4). A clear open-mouth laugh peaked at jawOpen 0.21 at this face size, a closed grin at 0.05–0.10. All runs are scored with the same rule: the Phase 3 bench runs now read 56/78 (72%).

### The new defaults over 10 minutes (`p4j_10min_s42`: the action timeline looped 8×, 81 sends)

Defaults: action library, release, lively neutral.

| | Value |
|---|---|
| ArcFace median / p5 / trend | 0.628 / 0.479 / −0.013 |
| Per-minute median | 0.644 0.604 0.632 0.621 0.622 0.643 0.624 0.633 0.610 0.630 (flat) |
| Actions | 66/80 (83%); **66/72 = 92% without nod** (0/8). Point 4/8, laugh 7/8, look 7/8, all others 8/8 |
| Onset (model part) median, lingered | 0.62 s, 1 of 64 |
| Steady speed | 19.8 fps headless |
| At minute 9–10 | sweater and backdrop clean; clap, drink and the return to neutral still work |

### End to end: what a viewer waits for (`tests/webrtc_e2e.py --save`, `scripts/wsl/phase4_e2e.sh`)

**Setup:**
- Scope's server with the plugin defaults (RIFE x2, pacing, the new action layer).
- One WebRTC client sending the action protocol on the stream-page path.
- Pose tracking on the received frames at their arrival times.
- Onset = from the moment the client sends to the first received frame showing the action's movement.

| `e2e_p4_defaults` | Value |
|---|---|
| Received | 31.08 fps, gap median / p95 / max 32 / 37 / 111 ms, 0 stalls; server 17.7–17.9 fps generated, 0 dropped |
| First frame | 0.96 s after the offer |
| Actions | 9/10 (all but nod) |
| **Onset, send → visible movement** | **median 2.15 s**: wave 1.73, laugh 1.34, look 1.56, arms 2.21, clap 2.41, point 2.15, shrug 3.04, drink 1.94, scratch 2.53 s |
| The model's part (headless, same actions) | ~0.3–1.0 s |

**Where the time goes:**
- A send waits for the chunk already being generated (~0.3 s on average).
- The switch chunk itself takes ~0.85 s in the server (re-cache + RIFE).
- The frames queued ahead of it play (~0.2 s), then the model's own onset inside the chunk (~0.5 s).
- About 12% of the time the plugin was waiting for the queue to drain, inside the call with the old parameters. A send arriving then missed the next chunk entirely: +0.75 s.

**Fix:** pacing moved to `prepare()`, which Scope calls before each chunk, right after merging new parameters. While the queue is too full, the plugin returns a one-frame input requirement that a text pipeline never meets, so Scope sleeps 10 ms and asks again with fresh parameters. A send starts the switch chunk within ~10 ms of reaching the worker.

| Same protocol, one session each | Waiting inside the call (`e2e_p4_defaults`) | **Pacing in `prepare()` (`e2e_p4_prepare`)** |
|---|---|---|
| Onset median / max | 2.15 / 3.04 s | **1.83 / 2.85 s** |
| Per action (wave, laugh, look, arms, clap, point, shrug, drink) | 1.73, 1.34, 1.56, 2.21, 2.41, 2.15, 3.04, 1.94 s | 1.70, 1.30, 1.55, **1.55**, 2.30, 2.11, 2.85, 1.97 s |
| Received / stalls / dropped | 31.08 fps / 0 / 0 | 31.10 fps / 0 / 0 (gap max 100 ms) |
| Generated in the server | 17.7–17.9 fps | 18.1–18.4 fps |

**Onset is still above the 1.5 s target, and near the floor at this speed.** Before any movement can show, a send waits for:
- the chunk in progress (~0.3 s);
- the switch chunk (~0.8 s);
- the queue cushion (~0.25 s);
- then the model's own onset, ~0.5 s for most actions.

The cushion could shrink at some stall risk. Real headroom needs faster chunks: CUDA graphs, the Phase 3 lever not yet built.

### Letting go of crossed arms (`bench/timeline_p4_release.json`: cross arms ×3, clap, drink, wave, 10 s apart; 3 seeds)

| Release (library + release + lively neutral) | Actions | Crossed arms back down (s after the planned end; ✘ = still crossed at the next send) | Clap / drink / wave back down | ArcFace median (mean) |
|---|---|---|---|---|
| 2 chunks (`p4e_rel2`) | 17/18 | 2.6, 4.8, 3.3 / 3.4, 6.3, 1.4 / 4.3, ✘, 1.2 | 0–1.6 s | 0.622 |
| 3 chunks (`p4e_rel3`) | 17/18 | 2.4, 4.8, 3.3 / 3.5, 5.2, 0.9 / 2.8, ✘, 1.2 | 0.5–1.3 s | 0.623 |

- **A third release chunk changes nothing,** so the plugin keeps 2.
- **Crossed arms are the stickiest end pose.** They loosen to a low cross and come down 1–6 s later. Once, she added a hand-to-chin pose (from "raises one eyebrow") and crossed again.
- **The other hand poses let go within ~1 s.**

**A more explicit release caption** for crossed arms: "uncrosses her arms and **drops both hands down to hang loosely** at her sides". Same timeline and seeds.

| Crossed arms back down (s after the planned end) | Seed 42 | Seed 43 | Seed 44 | Cost |
|---|---|---|---|---|
| Old caption, 3-frame re-cache (`p4e_rel2`) | 2.6, 4.8, 3.3 | 3.4, 6.3, 1.4 | 4.3, ✘, 1.2 | – |
| **New caption, 3-frame re-cache** (`p4g_rel_strong`) | 0.7, 1.3, 1.3 | 0.6, 2.2, 0.6 | 0.9, 1.7, 1.0 | – |
| New caption + a full 12-frame re-cache on the release (`p4g_rel_full`) | 0.6, 1.3, 1.3 | 0.6, 2.1, 0.6 | 0.6, 1.1, 1.0 | release chunk 954 vs 756 ms; **peak VRAM +0.8 GiB** (8.25 vs 7.44) |

The caption does the work: with it, crossed arms come down in ~1 s like the other hand poses. The full re-cache adds little for 0.8 GiB of VRAM, so the plugin keeps 3 frames.

### Clothing and scene changes: morphed vs acted out (`bench/timeline_p4_changes.json`, `bench/look_track.py`)

**Timeline:** "wearing a red leather jacket" at 4 s, wave, "in a sunny park" at 23 s, laugh, "wearing a blue denim shirt" at 42 s, cross arms. Library + release on, 2 seeds per variant.
- **Morph** (`p4d_chg_base`): the transition window as before. The new outfit/scene text goes into the prompt, and the body/background sink tokens are dropped for 6 chunks, then re-anchored.
- **Acted** (`p4d_chg_act`, `act_changes`): for those 6 chunks the prompt keeps the old outfit and plays "puts on a red leather jacket, pulling it on over her shoulders". The new text takes over afterwards. The scene version plays "looks around in wonder as the surroundings change to a sunny park".

| Seen in the frames | Morph | Acted |
|---|---|---|
| Red leather jacket | the sweater turns into a red **knit zip cardigan** within ~2 s (both seeds), the live-test complaint | she **puts on a real red leather jacket** (collar, zip, sheen) over the sweater in both seeds. Seed 42 keeps it, open over the sweater. Seed 43: re-anchoring as the act ended caught a half-on jacket, and the sweater front then morphed into a red knit zip front between leather sleeves |
| Sunny park | foliage background in ~2 s, both seeds | **didn't take**: the studio backdrop stays, with grass at the bottom (the old scene text during the act, then re-anchored on the old backdrop) |
| Blue denim shirt | a **blue-purple knit**, not denim | a real denim shirt (seed 42) and an open denim jacket over a grey tee (seed 43), the red jacket taken off during the act |
| ArcFace median | 0.651 / 0.650 | 0.651 / 0.636 |

- **The colour tracker's chest centre missed the acted jacket:** it is worn open, so the centre stays mustard. `look_track.py` now also reads the outer quarters of the torso.
- **Changes after this run:**
  - clothing only is acted out; scene changes keep the morph that works;
  - outerwear goes into the prompt over the innermost old layer ("wearing a red leather jacket over a chunky mustard-yellow knit sweater …"), so the prompt describes what she has on after the act;
  - the body re-anchors 2 chunks after the act (`act_settle_chunks`).

**Second version (`p4f_chg_act2`, seed 42; seeds 43/44 crashed on a bug in the run's own code, since fixed):**
- The jacket goes on and stays open over the sweater, and the park morph takes.
- **Two new problems:**
  - Over the following seconds the sweater turns grainy. The body tokens stayed dropped 2 chunks longer, and texture noise builds up then, as in Phase 2's always-dropped variant.
  - The denim shirt went on over the jacket and the sweater. The act prompt named the old outfit, sweater included, so the sweater stayed. In the first version it wasn't named, and the shirt replaced it cleanly.

**Third version, as built (`outfit_change` in `director.py`):**
- re-anchor at 6 chunks again;
- outerwear is acted in the old outfit, then "X over <the inner top>";
- a top that replaces (shirt, tee, dress) is acted with no outfit text, then "wearing X";
- an accessory is added to the outfit ("wearing a blue denim shirt and sunglasses"). Before, "wearing sunglasses" would have dropped the sweater from the prompt.

**Third version (`p4h_chg_act3`, 3 seeds, lively neutral):**
- **Jacket:** put on and worn open over the sweater in 3/3 seeds. The colour tracker's outer quarters still miss it, because it hangs at the frame's edge.
- **Denim shirt:** replaces the sweater cleanly, 3/3.
- **Grainy sweater:** under the open jacket the sweater turns grainy over ~20 s in every run with the layered outfit text (`p4f` and `p4h`, 3/3), never without it (`p4d`).
- **The park comes in pale.** The transition window ran exactly as in `p4d` (dropped for 6 chunks, then re-anchored), but the backdrop only turned a pale, misty green, and the park became vivid at the next clothing change.

**Fourth round (`p4i`, 3 seeds each). Layered vs plain outerwear text, and the calm stance during a scene change:**

| After "wearing a red leather jacket" (seen in the frames) | Jacket | Sweater front afterwards | Park (sent at 23 s) | Denim shirt |
|---|---|---|---|---|
| Morph (`p4d_chg_base`) | red **knit zip cardigan** | – | vivid foliage within ~3 s (2/2) | blue-purple **knit** |
| Acted, layered text (`p4i_chg_layer`, as `p4h`) | **real leather jacket, open** (3/3) | **grainy** within ~20 s (5/5 runs with this text) | pale misty green at first, vivid after the denim change | **real denim** (3/3) |
| Acted, plain "wearing a red leather jacket" (`p4i_chg_plain`) | leather sleeves | **hybrid**: the sweater front turns into a red-orange knit with a zip (3/3) | the same | real denim (3/3) |

- **The calm stance during the scene change made no difference** (pale park either way), so it was removed again.
- **Colour tracking misleads on both:** the open jacket hangs at the frame's edge, and a pale park barely moves the corner colours. These rows are judged from frame sheets (`scripts/wsl/p4k_sheets.sh`).
- **A replacing top works every time:** 9/9 real denim shirts across `p4h`/`p4i`.
- **Outerwear trades one artifact for another:** layered text gives a real open jacket over a grainy sweater; plain text gives a hybrid.
- **Next test:** whether the grain comes from the inner layer's texture words ("chunky … knit") or from the 6 unanchored chunks of motion during the act. Variants: layered text without texture words (`p4k_plaininner`), and that plus a 4-chunk act (`p4k_plaininner_short`).

**Fifth round (`p4k`, 3 seeds each), from the frame sheets:**
- **Without texture words** ("over a mustard-yellow sweater"): the jacket goes on, open, in 3/3, and the sweater still turns grainy in 3/3. The words aren't the cause.
- **With a 4-chunk act:** the jacket completes in only 1/3; twice it shows as red panels down the sides of the sweater. The sweater is still grainy.
- **Denim shirt:** real and clean in 6/6, 15/15 across rounds 3–5.
- **Remaining suspect:** re-anchoring the body on generated frames. Next: acted outerwear without dropping or re-anchoring the body tokens (`outerwear_keep_anchor`). The jacket would go on over the start image's anchored sweater.

**Sixth round: keep the anchor (`p4m_keep`, 3 seeds).**
- She puts the jacket on with the anchor in place.
- It **fades within ~5 s**: the original anchor pulls the look back to the start image.
- When the park change later drops the body tokens, the jacket **comes back, open over a clean sweater** (clean in 2/3).

So re-anchoring isn't what makes the sweater grainy. Re-anchoring right after the act is: those frames are mid-motion, with arms up and the jacket swinging.

**Seventh round (`p4n_keepdelay`, 3 seeds):** the anchor stays while she puts it on, and the transition window opens once the act ends. The re-anchor then lands on frames of her standing still in the jacket.
- **Jacket:** put on and **kept**, open over the sweater, 3/3.
- **Sweater:** clean through the jacket's own transition, 3/3.
- **Park:** vivid, 3/3 (pale in `p4i`/`p4k`).
- **Denim:** real, 3/3.
- **Left:** after the next transition (the park) the sweater under the jacket gains texture again in 2/3. Each drop-and-re-anchor on generated frames seems to cost a little texture.
- ArcFace median 0.612–0.636.

**Shipped as the plugin default** (`act_changes`, `outerwear_keep_anchor`), selectable in the UI as "Act out clothing changes":
- **Outerwear** is put on with the old anchor in place, then layered in the prompt ("wearing a red leather jacket over a mustard-yellow sweater …"). The transition window opens after the act.
- **A replacing top** is acted with no outfit text, then replaces the outfit.
- **An accessory** is added to the outfit.
- **Scene changes morph.**

| Clothing change, judged from frame sheets | Morph (Phase 2 → 3 plugin) | **Acted (Phase 4 default)** |
|---|---|---|
| "wearing a red leather jacket" | sweater → red knit zip cardigan, no movement | she **puts on a real leather jacket** and keeps it, open over the sweater (3/3) |
| "wearing a blue denim shirt" | blue-purple knit | **real denim shirt** (15/15 across rounds) |
| "in a sunny park" | foliage background (morph) | the same morph, vivid in the last round (3/3) |

### Grain after re-anchoring: head-only ACG (`p4p_acghead`, from the research report, item 12)

**Hypothesis** (the report's own; [review](../docs/research-report-review.md)): after a re-anchor, ACG's extrapolation amplifies the slightly hardened texture of the generated frames now in the body sink. The test was `acg_head_after_refresh=true`, which after the first re-anchor makes ACG boost only the start image's head + hair; the body tokens stay as plain context. Clothing timeline, 3 seeds, otherwise identical to `p4n_keepdelay`.

| Seen in the frame sheets | `p4n_keepdelay` (ACG on the whole sink) | `p4p_acghead` |
|---|---|---|
| Jacket put on and kept | 3/3 | 3/3 |
| Sweater after the park change | grainy in 2/3 | **grainy in 3/3**, and drifting toward green (the park's colour) |
| Denim shirt afterwards | real; yellow patches in 1/3 | real; **green** patches in 2/3 |
| ArcFace median | 0.624 / 0.636 / 0.612 | 0.620 / 0.635 / 0.602 |

**Rejected: the flag stays off.** ACG was holding the body's colour to the anchor, not amplifying the grain. The steady chunk ran 679–714 ms in this run, against ~600–630 ms earlier in the evening; desktop load, not the flag (same attention calls).

### Phase 4 exit check (plugin defaults as shipped: `p4o_shipped_act_s42`, `p4o_shipped_chg_s42`)

The shipped defaults were run with no overrides. The clothing run reproduces `p4n_keepdelay_s42` frame for frame (same seed and settings). The action run gives 9/10, onset 0.56 s, no lingering poses, ArcFace 0.631 / p5 0.509.

| Exit criterion | Result | |
|---|---|---|
| Action success ≥ 70% | **27/30 (90%)** typed commands, 3 seeds; 66/72 (92%) without nod over 10 min | ✔ |
| Action onset ≤ 1.5 s | the model's part: **0.56 s** median (p90 ~1.1 s); **end to end (send → visible, viewer's clock): 1.83 s** median | model ✔, end to end ✘ |
| Phase 3 speed held | ~19–21 fps steady headless; through Scope 18.1–18.4 fps generated, 31.1 received, 0 stalls, 0 dropped | ✔ |
| Identity held (median drop ≤ 0.03 vs the same protocol) | baseline 0.639 → library 0.633, + release 0.633, + lively neutral 0.618 (−0.021); 10 min flat (0.60–0.64 per minute, trend −0.013) | ✔ |
| Peak VRAM | 7.44–7.48 GiB allocated (unchanged; release re-caches stay at 3 frames) | ✔ |

**Not built in Phase 4:**
- the local LLM director (needs a model download; ask first);
- control-UI buttons;
- NDI output. **Stock LongLive doesn't nod either:** the Phase 1 runs without the identity layer (`p1a_mara_i2v_s42/43`, session captions, 4 steps) score nod 0/6. So it's the model at this framing, not the identity layer. Those stock runs score 30/52 (58%) overall: wave 6/6, nod 0/6, laugh 4/6, look 3/6, arms crossed 5/6, clap 5/6, point 3/4, shrug 1/4, drink 0/4, scratch head 3/4.

## Latency after Phase 4 (2026-12-01)

### CUDA graphs (2026-12-01)

**Which attention kernel can live in a graph** (`plugins/rtg-character/tests/graph_attn_check.py`). Each kernel is captured once, then replayed after new inputs are copied into its buffers, and compared with eager on those inputs. Shapes are the DiT's: 2160 queries; 2160 keys (the ACG anchor set = the sink), 6480 (the window) or 8640 (both); 12 heads × 128.

| Kernel | Replay = eager? | Eager ms (2160 / 6480 / 8640 keys) | Output vs flash-attn 2 |
|---|---|---|---|
| SageAttention 2.2 (what the DiT runs) | **no: ~138% error, no NaN, even on the capture's own inputs**; replay takes 0.03 ms, so the kernel isn't in the graph | 0.30 / 0.60–0.65 / 0.75–0.83 | 4.4–4.5% (8-bit QK) |
| flash-attn 2.8.3 | yes, bit-exact | 0.39 / 1.03 / 1.35 | — |
| PyTorch SDPA (flash backend) | yes, bit-exact | 0.37 / 1.02 / 1.35 | 0.005% |

So SageAttention #392 reproduces here. Moving the attention into the graph with flash-attn 2 would cost ~34 ms per chunk (estimate from these timings: 30 layers × 4 forwards × ~0.28 ms).

**The ceiling was lower than planned** (`tests/profile_chunk.py`, now with the unprofiled wall time and merged kernel intervals): a steady chunk took 609 ms and the GPU was busy 521 ms of it (**86%**). The 27% idle in the plan was measured on Phase 2 code, before Phase 3 removed the `.item()` syncs. Linear layers take 274 ms of the 521 (53%), SageAttention 62 ms, cross-attention (flash-attn 2) 10 ms; 16,918 GPU ops per chunk.

**What was built** (`rtg_character/graphs.py`, load param `cuda_graphs`):
- **Piecewise graphs:** one graph segment per transformer layer, with ACG's two SageAttention calls run eagerly between segments. The kernels are eager's, so the output can be bit-identical.
- **Per-call values come from buffers** the runner refills before each replay: latents, timestep, prompt, the chunk's RoPE table, the sink-follow rotation, the ACG weight. The KV cache's index tensors are written after the replay, and cross-attention K/V are recomputed inside the graph.
- **Three graphs, captured at load** (the warm-up runs 3 extra chunks): a chunk's first step (it rolls the window), the rewrite (later steps, the t=0 cache pass and the prompt-switch re-cache), and the rewrite before the sink starts shifting. Capture takes 0.6 s.
- **Eager fallback:** the first 4 chunks of a stream, VACE, clothing/scene transitions, anchors.
- **Memory:** each layer now writes its K/V into the cache right after its attention instead of after the last layer. Same output, and the graph pool shrank from 774 to **356 MiB**.

**Same sends, one process, interleaved** (`tests/graph_check.py`: 24 chunks with 4 sends and the automatic releases, 5 runs; no RIFE):

| Run | Output vs the first run | Steady chunk ms | Switch chunk ms | DiT forwards graphed |
|---|---|---|---|---|
| eager, LongLive's cache-write order | (reference) | 574.8 | 716.4 | 0 / 101 |
| graphs | **bit-identical, 24/24 chunks** | **517.2** | **641.5** | 88 / 101 |
| eager, per-layer cache write | bit-identical | 568.7 | 713.2 | 0 / 101 |
| graphs | bit-identical | 527.4 | 657.5 | 88 / 101 |
| eager, LongLive's order | bit-identical | 576.9 | 726.0 | 0 / 101 |

- **Steady chunk −8.9%** (574 → 522 ms, means of the runs above), **switch chunk −9.6%** (719 → 650 ms). Two earlier rounds (before the per-layer cache write): −8.3% / −9.3% and −8.6% / −9.8%. So about −8.6% steady and −9.6% switch.
- **No capture during the stream:** the re-cache reuses the rewrite graph. Its timestep is int64 where the denoiser's is float32, so the graph reads it as float64; and its latents differ only in a size-1 stride.
- `tests/kv_update_check.py`: the plugin's KV-cache update matches Scope's `_apply_cache_updates` exactly (roll, insert, recompute, protected sink, empty write).
- `tests/check_identity.py --equiv-only`, stock LongLive vs the identity layer with nothing active:
  - with `fast_rope` off: **max 0.0000**, so the index mirror, lean K/V and the per-layer cache write are exact;
  - with `fast_rope` on (the default since Phase 3): max 0.22, mean 0.003, its known rounding.

**Gate, the plugin headless with `cuda_graphs=true`** (`scripts/wsl/p5_graph_gate.sh`, `p5_graph_gate2.sh`), against the shipped defaults' eager runs. Their videos are compared byte for byte; identical videos mean identical identity and action scores:

| Run (graphs) | Eager run (shipped defaults) | Video |
|---|---|---|
| `p5a_graph_act_s42` (action timeline, 75 s) | `p4o_shipped_act_s42` | **byte-identical** |
| `p5b_graph_chg_s42/43/44` (clothing/scene timeline, 62 s; transitions run eager) | `p4n_keepdelay_s42/43/44` | **byte-identical, 3/3** |

- A first clothing/scene round at 75 s (`p5a_graph_chg_*`) differed in bytes only because the shipped runs are 62 s long. Decoded, the frames are identical up to frames 954–958 of 993. Past that point the encoder's 40-frame lookahead sees the longer run's extra frames.
- **VRAM** (`_vram.json`): reserved 8.17 → **8.54 GiB** (+0.37, the graph pool); peak allocated 7.44–7.47 → 7.46–7.50 GiB.
- Steady chunks in these runs: 522–536 ms (graphs) against ~580 ms in the Phase 4 runs. That's a cross-run comparison, so only indicative.

**End to end through Scope's server** (`scripts/wsl/p5_e2e_ab.sh`: the Phase 4 action protocol, a fresh server per session, eager and graphs alternating, 2 rounds).

The first A/B broke playback with graphs:

| `e2e_p5_*` | Received fps | Stalls > 150 ms | Onset median |
|---|---|---|---|
| eager r1 / r2 | 31.11 / 31.09 | 0 / 1 | 1.84 / 1.77 s |
| graphs r1 / r2 | **21.31 / 18.41** | **82 / 72** (one of 3.5 s) | ~3.0 / 3.08 s |

- **Cause: Scope's frame sender.** `frame_processor.get_packet()` calls `frame.cpu()` on each queued CUDA frame, from the WebRTC thread, on the default CUDA stream. That copy waits for everything already queued on the stream. Eager, the CPU stays only a little ahead of the GPU, so the wait was short. With graphs it queues up to a whole forward (~120 ms) at once, so each frame waited. Delivery fell to ~20 fps, and the plugin, seeing a full queue, held generation back.
- **Fix (`host_output`, default on):** inside Scope the plugin does Scope's own uint8 conversion itself (`(x * 255).clamp(0, 255).to(uint8)`, the same bytes) and copies the chunk to page-locked host memory in one transfer. Scope skips its conversion for uint8, and the sender's `.cpu()` is a no-op. Headless callers still get float frames on the GPU.

With the fix in both arms (`e2e_p5h_*`):

| | eager r1 | graphs r1 | eager r2 | graphs r2 |
|---|---|---|---|---|
| Received fps / stalls | 31.15 / 0 | 31.16 / 0 | 31.19 / 0 | 31.19 / 0 |
| Generated in the server (RIFE included) | 16.7–17.0 fps | **17.8–18.5 fps** | 16.6–17.0 fps | **18.4–18.8 fps** |
| VRAM, this process (allocated / reserved) | 7.37 / 8.06 GiB | 7.40 / 8.36 GiB | 7.37 / 8.06 GiB | 7.40 / 8.36 GiB |
| Actions | 9/10 | 9/10 | 9/10 | 9/10 |
| Onset median | 1.85 s | 2.09 s | 1.75 s | 1.94 s |

Onset per action, send → visible movement (s):

| | wave | laugh | look | arms crossed | clap | point | shrug | drink |
|---|---|---|---|---|---|---|---|---|
| eager r1 / r2 | 1.80 / 1.71 | 1.39 / 1.28 | 1.58 / 1.44 | 1.63 / 1.54 | 2.31 / 2.22 | 2.10 / 1.99 | 2.89 / 2.87 | 1.90 / 1.78 |
| graphs r1 / r2 | 1.74 / 1.73 | 1.29 / 1.29 | 1.45 / 1.43 | **2.14 / 2.05** | 2.33 / 2.25 | 2.09 / 1.94 | 2.97 / 2.74 | 1.85 / 1.72 |

- **Graphs give the server ~9% more generation speed (16.8 → 18.4 fps), but they don't shorten the onset.** Paired by action, 7 of 8 are within ±0.1 s, and graphs average 0.03 s faster over those 7. Crossed arms took 0.5 s longer with graphs in both rounds: a send landing at a different chunk position gets a different sample, and that one alone moves the median.
- **Why, and a correction to the Phase 4 decomposition.** With pacing, a command waits for all content already committed ahead of it before its switch chunk can show: the queued frames, the cushion, and the chunk in progress (~0.8–1.5 s). A faster switch chunk lands earlier but finds more frames ahead of it, so the two cancel. Phase 3 saw the same: re-caching 3 instead of 12 frames cut the switch chunk by 0.45 s with the same onset.
- **So the onset lever is the committed content, not chunk speed.** Trimming the queued frames when a switch chunk lands would play it right away. Onset would then be about the remaining in-flight chunk + the switch chunk + the model's onset: ~1.5 s with graphs (estimate). The cost is a visible skip in the neutral motion at each command. Only with that trim does chunk speed (graphs) shorten the onset.

**Shipped (2026-12-01):**
- `cuda_graphs` and `host_output` are on by default. Identical output, +9% generated fps through Scope, +0.30–0.37 GiB VRAM.
- `cuda_graphs=false` restores eager.

**Trimming the queue on commands: rejected by the user.** It would have taken the onset to ~1.5 s (estimate), but the cut would show as the motion jumping backwards, like the jerky playback of Phase 3.

## Phase 4 follow-up (2026-12-01): the open items

### Pointing (`bench/timeline_p4_point.json`: 6 points per run, 7 s apart; 3 seeds; `bench/point_angle.py`)

The complaint: "point to the left" points up at the frame's edge.
- `point_angle.py` measures the pointing forearm's elevation while a hand is out to the side: 0° is level, 90° is straight up.
- The scorer's success spec only checks that the hand is out to the side.
- Variants came from `library_overrides` (load param; a JSON file per variant in `bench/overrides/`).

| Caption (point_left; point_right mirrored) | Points scored | Forearm elevation, median | Up (> 60°) / level (< 30°) | ArcFace median |
|---|---|---|---|---|
| shipped: "raises her right arm and points with her index finger to the left side of the frame, looking where **her** points" | 2/18 | 80° | 8 / 7 of 15 | 0.613–0.639 |
| grammar fixed: "… looking where **the finger** points" | 4/18 | 84° | 9 / 6 of 15 | 0.611–0.650 |
| "stretches her right arm straight out to the side at shoulder height … arm level" | **0/18** | −86° (arms down) | 0 / 11 | 0.609–0.656 |
| "points to the left … at chest height, elbow bent and forearm level" | **0/18** | −85° (arms down) | 0 / 13 | 0.594–0.639 |

- **"Raises" is what moves the arm, and at this framing the raised arm points up.** The two phrasings that describe a level arm left the arms hanging.
- The shipped caption also had a pronoun bug: `{p}` stands for "her" in "where her points". The grammar fix ships (`director.py`). It's correct English; the change in scores is within noise.
- Pointing stays a framing limit, like the nod: in a 320 px wide frame a level arm would leave the picture.

### Sweater grain after re-anchoring, round 1: re-anchor from a re-encoded frame (`p4r_*`)

`refresh_mode=reencode` (`identity.reencode_body_sink`): at the end of a transition, the newest decoded frame goes through the pipeline's VAE encoder and a clean t=0 pass in a throwaway cache. Its body/background K/V then replace the sink's, instead of copying the newest frames' K/V from the cache. Clothing timeline, 62 s, 3 seeds, against the shipped `p4n_keepdelay` (which `p5b_graph_chg` reproduces byte for byte).

| | shipped (cache copy) | re-encode | re-encode + blur 1 px |
|---|---|---|---|
| Sweater after the park change (frame sheets, 30–41 s) | grainy in 3/3; green tint + green patches into the denim (s43) | **clean knit in 3/3** | clean in 3/3 |
| The park | develops in 3/3 | develops in s42; **pale until ~48 s in s43 and s44** | never shows (s43) |
| Torso texture (`bench/texture_track.py`) after the park re-anchor | 0.98–1.16 | 0.56–0.72 | 0.45–0.61 |
| Actions (wave, laugh, cross arms) | 7/9 | 8/9 | 7/9 |
| ArcFace median | 0.612–0.636 | 0.615–0.631 | 0.578–0.638 |

- **The re-encode removes the grain, but it locks the background to the frame it anchors on**, which mid-morph is still the old backdrop.
- The texture number tracks the garment (knit ~1.0, denim ~0.4) more than the grain, so the frame sheets decide.
- **Why the grain:** a scene change drops all non-head sink tokens, the body's included, for 6 chunks. The sweater has no anchor for that long, and its texture hardens. So round 2 splits the sink by the start image's person mask (`anchors/source_tokens.npy`: 95 head, 283 body and 342 background tokens per frame). A scene change then drops and re-anchors only the background (`scene_tokens=background`).

### Sweater grain, round 2: a scene change leaves the body anchored (`p4s_*`, the same protocol)

| | shipped (`p4n_keepdelay`) | **split** (`scene_tokens=background`) | split + clothing re-encoded |
|---|---|---|---|
| Sweater after the park change (30–41 s) | grainy in 3/3 | **clean in 3/3** | clean in 3/3 (smoothest) |
| The park | develops in 3/3 | develops on time in 2/3; s43 pale until ~41 s, in by 48 s | weak in s44 (pale until 41 s) |
| Jacket kept | 3/3 | 3/3 | 3/3 |
| Actions (wave, laugh, cross arms) | 7/9 | 7/9 | 6/9 |
| ArcFace median per seed | 0.624 / 0.636 / 0.612 | 0.621 / 0.638 / 0.601 | 0.637 / 0.621 / **0.571** |

- **Shipped: `scene_tokens=background`** (load param; "all" = before). The median of the per-seed medians drops 0.003 (gate ≤ 0.03), and actions are the same.
- **A confound in this round:** the LLM director, then on by default, had also rewritten the stream's starting prompt ("stands relaxed, arms at her sides, head tilted slightly to the side, …"). It no longer rewrites the first two chunks.

**Clean re-run (`p4t_*`, the defaults as shipped):**
- The control (`p4t_all_s42`, `scene_tokens=all`) is **byte-identical to `p4n_keepdelay_s42`**, so the split is the only difference.
- With the split: ArcFace **0.614 / 0.643 / 0.599** (shipped 0.624 / 0.636 / 0.612; median of medians −0.010, gate ≤ 0.03); actions **9/9** (shipped 7/9).
- Steady chunks in this batch were ~600 ms, against 502–505 ms an hour earlier. That's desktop load (GPU 12% busy while idle); the live server log of the same hour shows the DiT forwards graphed and 18.5 fps generated.
- A clothing change still drops all non-head tokens (the silhouette changes) and re-anchors from the cache. The re-encode (`refresh_mode=reencode`) stays an option: smoothest fabric, but it held a seed's background back and that seed's identity fell to 0.571.

### Live through Scope: control page, LLM director, NDI (`scripts/wsl/p4_live_extras.sh`)

| Session | Result |
|---|---|
| `e2e_p4x_ctl`: the action protocol sent by POSTs to the control page (`--control-url`) | received 31.18 fps, gap max 57 ms, **0 stalls**. **9/10 actions** (all but nod), onset median 1.56 s. The prompt box's four sessions: 1.75–2.09 s. It's the same path into the director, so the difference is one session's content, not latency |
| `e2e_p4x_llm`: free text through the prompt box | received 31.21 fps, 0 stalls. **Captions 0.58–0.78 s after the send**: "do a little dance" → "dances lightly, arms swing back and forth, head moves from side to side"; "you're freezing" → "wraps her arms around herself and shivers…"; "give a thumbs up" → "raises her right hand and gives a thumbs up, palm facing the camera". The repeated "do a little dance" came from the cache |
| NDI, first try (generic `output_sinks` parameter) | the sender came up, but **0 frames**: in graph mode Scope only feeds a sink *node* (`sink_mode: ndi`), not the generic output sinks |

**NDI, round by round** (`tests/ndi_recv.py` in WSL: a receiver connected to the plugin's NDI source for 60 s of the control-page session; unicast discovery to 127.0.0.1):

| Run | What changed | NDI received | Gaps > 100 ms | Browser (WebRTC) |
|---|---|---|---|---|
| `e2e_p4y_ctl` | an NDI sink node in the graph | offer refused (HTTP 500): Scope sends every sink node a WebRTC track and needs a recvonly transceiver for each (the browser offers one; the test client didn't) | – | – |
| `e2e_p4z_ctl` | a second transceiver in the client | **0 frames**: Scope 0.2.5 replaces the graph's 30-frame queues on the first 24-frame chunk, and the NDI thread kept polling the old one | – | 31.18 fps, 0 stalls |
| `e2e_p4n_ctl` | sink loop re-reads its queue (`ndi_out.py`) | 31.25 fps, gap median 31.2 ms, **max 210 ms** | **7** | 31.14 fps, 0 stalls |
| `e2e_p4j_ctl` | jitter buffer, 12-frame target | 31.05 fps, max 194 ms, 3 underruns | 3 | 31.07 fps, 0 stalls |
| **`e2e_p4k_ctl`** | **jitter buffer, 24-frame target** | **31.17 fps, gap median 32.0 / p95 33.8 / max 57.6 ms, 0 underruns** | **0** | 31.12 fps, 0 stalls |

- **Why a buffer at all:** a graph sink node gets each chunk's 24 frames in one burst. With nothing queued ahead, a chunk that lands late (a prompt switch) left a gap.
- **Why 24 frames:** the queue swings by a chunk between bursts, so the target must be about a chunk to keep a cushion at its low point.
- **Latency:** the NDI feed runs ~0.75 s behind the generator, close to the browser queue's own ~0.6 s.
- **What's left on the Windows side:** OBS with DistroAV, and NDI Access Manager with 127.0.0.1 as a remote source. Seeing the source in OBS is the user's check.
- The control-page sessions in these runs each gave **9/10 actions**, onset median 1.56–2.02 s, the same range as the prompt box.

`tests/llm_check.py` (no GPU): 14/14 free-text commands get a usable caption, median 0.44 s on 4 CPU threads. The rule-based rewrite left "do a little dance", "you're freezing" and "act like you just won the lottery" unchanged.

## Character quality

| Date | Character | Pipeline + identity layers | Res (W×H) | Steps / precision | ID median | ID p5 | ID trend | Responsiveness | Action success (mid-point frames) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 | mara | LongLive + VACE extension (start image only) | 320×576 | 4 / BF16 | 0.26–0.30 | 0.09–0.12 | −0.11 to −0.19 | 1.17–1.32 | 6/6 | identity lost after ~60 s |
| 2026-11-29 | mara | + R2V reference every 4th chunk | 320×576 | 4 / BF16 | 0.43 | 0.29 | −0.04 | 1.36 | 4/6 | wave suppressed, floating mug |
| 2026-11-29 | mara | + R2V reference every chunk | 320×576 | 4 / BF16 | 0.53 | 0.47 | −0.01 | 1.04 | 0/6 | frozen, washed out, 11 fps |
| 2026-11-30 | mara | LongLive + VACE extension + **sink RoPE follow + ACG on the sink (also in cache passes)** (`sink_acg_cache`) | 320×576 | 4 / BF16 | 0.567 (3 seeds), 0.579 (10 min) | 0.437 / 0.448 | −0.004 over 10 min | 1.48 / 1.50 | 5/6 + scratch head, held at minute 9 | +9% per chunk; plugin default |
| 2026-11-30 | mara | same + Phase 3 speed (fast RoPE, index mirror, lean KV, 3-frame re-cache) | 320×576 | **3** / BF16 | 0.588 (3 seeds), 0.587 (10 min) | 0.451 / 0.459 | minutes 2–9 flat (start 0.617) | 1.55 / 1.63 | 19/27 clear mid-point frames (4 steps: 17/27) | 20.7 fps steady; plugin default |
| 2026-12-01 | mara | same + Phase 4 action layer (action library, release, lively neutral, acted clothing changes) | 320×576 | 3 / BF16 | 0.618 (3 seeds, typed-command protocol), 0.628 (10 min) | 0.46–0.51 / 0.479 | flat (0.60–0.64 per minute) | action motion 0.11–0.18 S/s (was 0.05–0.06) | **27/30 typed commands** (pose scorer; was 12/30), 92% without nod over 10 min | ~20 fps headless; onset 0.56 s model / 1.83 s end to end; plugin default |

### Plugin end-to-end (`plugins/rtg-character/tests/run_plugin.py`)

- **Setup:** the Scope pipeline `rtg-character`, built the way Scope's server builds plugin pipelines (schema defaults + load params), driven with action-only prompts like the UI sends. 60 s, six actions of 4.5 s each.
- **Identity:** median 0.588, p5 0.482, face found in 81/81 chunks.
- **Speed:** steady 13.6 fps.
- **Actions:** idle, wave, smile and drink happen. After "arms crossed" the arms stay crossed through the following clap, so the Phase 4 idle fallback is needed.
- **Encoder swaps:** each new prompt moves the text encoder onto the GPU (0.4–0.8 s on that chunk, a 12.3 GiB allocation peak). The plugin therefore pre-encodes the session vocabulary at load and caches embeddings on disk (`characters/<id>/embeds/`). The second load needed no swaps (peak 11.0 GiB, at load).
- **UI:** Scope's graph UI lists and loads the pipeline (Pipeline → RTG Character → Sink). The in-app browser pane could not complete WebRTC to the WSL server (ICE failed), so the live view needs a normal Windows browser.
