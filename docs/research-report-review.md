# Review of the LongLive 1.3B research report (2026-12-01)

The report ([longlive_1_3b_research_report.md](longlive_1_3b_research_report.md), 17 items, 83 sources) was checked against this project's measurements and against its own key sources. The verdict:
- **It confirmed the next speed step:** CUDA graphs, with one hard constraint the project hadn't recorded. Built since: faster chunks, but the onset didn't move.
- **Its one cheap quality idea was tested and rejected:** head-only ACG after a re-anchor doesn't remove the sweater grain (below).
- **Its headline latency number was too high, but its queue-flush idea was the right lever.** This review first dismissed it; the CUDA-graph measurements reversed that (corrected below).

## Checked against the sources

| Claim | Source | Status | Consequence here |
|---|---|---|---|
| SageAttention's sm_120 kernel gives silently wrong output when captured in a CUDA graph and replayed with new inputs (91.6–119.3% error, no NaN) | SageAttention #392 [1] | **Confirmed as a user report** (two users); no maintainer reply, no fix | **Our DiT runs SageAttention 2.2:** Scope's `attention()` picks it when installed, and the identity hook calls the same dispatcher. CUDA-graph work must use flash-attn 2 or SDPA inside the captured region, or keep attention outside it |
| SageAttention breaks `torch.compile` graphs (`_fused` kernels not registered) | SageAttention #337 [11] | Confirmed (open; a fork registers all kernels) | The same: compile around it, or swap the kernel |
| flash-attn 2 is CUDA-graph safe on sm_120 | vLLM #49547 [14] | **Not shown:** the issue is about vLLM's graph-mode selection; one user on an RTX 5090 reports FA2 keeps full graphs | Must be tested here (one layer, capture + replay with new inputs, compare to eager) |
| CUDA graph trees allocate from a separate memory pool; `.item()` (`aten._local_scalar_dense`) can't be captured; dynamic shapes re-record | PyTorch docs [8] | Confirmed | `reduce-overhead` costs VRAM on top of eager; the `.item()` calls left in Scope's `causal_model.py` (frame_seqlen, KV indices) and in `refresh_body_sink` must be mirrored or kept outside graphs |
| ACG: `z_ext = z+ + (κ−1)(z+ − z−)`, blended with α, κ = 4, α = 0.25, τ = 2.5 | Custom Forcing [30] | Confirmed | Matches `identity.py` |
| ACG amplifies drift in refreshed body tokens → sweater grain (item 12) | attributed to Custom Forcing [30] | **Not in the source:** Custom Forcing writes its anchors once and never refreshes them | The report's own hypothesis; tested here (below) |
| "Texture hardening": cache errors freeze into over-sharpened, repeating texture in static regions | Steady-Forcing [29] | Confirmed | It names the grain we see after re-anchoring on generated frames. Their fix is a periodic cache flush to a clean sink plus recent frames |
| Sink placed just before the temporal window | Rolling Forcing [23] | Confirmed (Sec. 3.3) | Same as our Phase 2 "follow" sink |
| LongLive-2.0: Wan2.2-TI2V-5B, NVFP4, 2-step LoRA, async VAE, shot sinks; "12.6 fps on an RTX 5090" | LongLive-2.0 [26] | Exists. Numbers only on a GB200 at 1280×720 (29.7–45.7 fps); **no consumer-GPU numbers**; the async VAE is a separate GPU; weights not stated | Phase 5 candidate as before; the 5090 figure is unsupported |

## Where the report's numbers don't match our measurements

- **The queue (item 6). Corrected 2026-12-01 after measuring CUDA graphs end to end: the report's direction was right.**
  - The report models Scope's 48-frame queue as adding 0.50 s and projects −620 ms from flushing it on a switch.
  - Measured here: the plugin's pacing keeps 3–9 of 48 frames queued, and ~6 frames (~0.19 s) remain when a switch chunk lands. The 2.15 s onset the report starts from predates moving the pacing into `prepare()` (now 1.83 s).
  - **First assessment (wrong):** a flush saves only those ~0.06–0.1 s, and faster chunks (CUDA graphs) are the lever.
  - **Measured since:** graphs made the switch chunk ~10% faster and left the onset unchanged ([results](../bench/results.md#cuda-graphs-2026-12-01)). With pacing, a command waits for all content committed ahead of it: the queue, the cushion, and the chunk in progress (~0.8–1.5 s). A faster switch chunk lands earlier but finds more frames ahead.
  - **So trimming what is queued when the switch chunk lands is the onset lever.** Estimate: ~1.5 s with graphs, still well short of the report's −620 ms because the queue is rarely full. **The user rejected it** (2026-12-01): the cut would look like the motion jumping backwards.
- **The projected 1.28 s onset** also counts +25–38% from CUDA graphs. Measured: −8.6% per steady chunk headless and +9% generated fps through Scope, because the GPU was already busy 86% of a chunk (the 27% idle was Phase 2 code, before the syncs were removed). The onset didn't change (above).
- **The old onset decomposition** (`e2e_p4_prepare`, 1.83 s median): in-flight chunk ~0.33 s + switch chunk ~0.8 s + queue ~0.19 s + model onset ~0.5 s + network ~0.05 s. The terms aren't independent. Under pacing the in-flight and switch-chunk times are absorbed by the queue, so this split suggested chunk speed would help when it doesn't.

## Decisions per item

| # | Item | Decision | Why |
|---|---|---|---|
| 4 | CUDA graphs | **Built, on by default** (2026-12-01) | Piecewise around SageAttention, bit-identical. +9% generated fps through Scope (busy-desktop headroom). The onset is unchanged, see item 6 |
| 6 | Queue, preemption, side streams | **Queue trim: rejected by the user** (2026-12-01) | Trimming what's queued when a switch chunk lands is the onset lever (~1.5 s with graphs, estimate), but the cut would show as a backward jump in the motion. The user keeps continuous playback. Preemption would likely freeze playback (estimate). Side-stream decode/RIFE has nothing to overlap now the GPU is busy throughout |
| 12 | Grain after re-anchoring | **Tested, rejected** (`acg_head_after_refresh`, off by default) | Head-only ACG after a re-anchor left the grain in 3/3 seeds and let the sweater drift green (below) |
| 9 | SLERP between prompt embeddings | Defer | Transitions are not a reported problem. The director owns prompts and drops Scope's embedding blends. Our prompts don't share a fixed-length prefix (the action sits mid-prompt), so the four-zone scheme would need rework |
| 7 | Nod LoRA | Defer (Phase 5) | Its explanation fits our data: a 60–80 px face is ~4–5 tokens tall, and the measured pitch range stays at the idle 2–6°. Needs nod clips plus training, and LoRA transfer to the distilled model is unproven (README risk 5) |
| 8 | Action-vs-neutral cross-attention contrast | Candidate | Could strengthen "point" and "look" for ~1–4% (the report's estimate). Actions are already at 90% |
| 11 | Local VLM judge (Qwen2.5-VL-7B-AWQ) | Worth it; **needs a ~6 GB download, ask first** | Colour tracking failed on clothing and scenes (an open jacket at the frame edge, a pale park). Those were judged from frame sheets by eye |
| 13 | MKL colour transfer | Not now | The burgundy drift came with the morph; acted changes don't show it |
| 14 | Sink design | Keep | Matches the confirmed Rolling Forcing placement |
| 15 | Matting for scene changes | Out of scope for now | It composites rather than generates; revisit if scene changes must be instant |
| 16 | Blink/gaze audit | Later | A few lines in the scorer (MediaPipe blendshapes are already tracked) |
| 17 | Viewer-side upscaling | Optional, display side | Outside the pipeline |
| 5b | 1-latent-frame switch chunk | Defer | ~0.2 s (estimate), but it runs a chunk size the model wasn't trained on, and needs frame-level KV bookkeeping |
| 1, 2, 3, 5a, 10 | Step caching, sparse attention, 8-bit KV, frame-0 decode, text-to-motion | Agree: no-go | The same conclusions as Phase 3 |

## Test: head-only ACG after re-anchoring (item 12): rejected

**Setup:** the clothing timeline, 3 seeds, `acg_head_after_refresh=true` (`p4p_acghead`) against the same settings without it (`p4n_keepdelay`). Judged from frame sheets.

**Result:**
- **The grain stays:** the sweater under the jacket still turns grainy after the park change, in 3/3 seeds.
- **New colour drift:** it also drifts toward green, picking up the park's colour, and green patches carry into the denim shirt (worst in seed 42).
- **Identity:** about the same, ArcFace 0.602–0.635 vs 0.612–0.636.

**Conclusion:**
- ACG wasn't amplifying the grain. It was holding the body's colour to the anchor.
- The flag stays off (default).
- The better-supported explanation is texture hardening in the generated frames used for the re-anchor (Steady-Forcing [29]).

**Next candidate:** re-anchor the body from a lightly filtered decoded frame, re-encoded through the VAE (the report's rank-2 option). It would bring the sink back to clean texture, much as Steady-Forcing's flush does.
