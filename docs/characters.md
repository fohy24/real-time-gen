# Characters: the single-image contract

**The pipeline's input is one image of the character.** Everything the runtime needs is derived from that image. Extra material (a synthesized multi-view gallery, a character LoRA) is optional, and is itself generated from the same one image. So the path that works for the test character today is the same path a single photo of a real person will take later.

## Package layout (`characters/<id>/`)

| File | Required? | Made by | Used for |
|---|---|---|---|
| `source.png` | **yes: the one input image** | you (or `tools/make_test_character.py` for the synthetic test character) | everything below |
| `ref_320x576.png` | derived | `tools/onboard_character.py`: face-aware 5:9 crop, LANCZOS resize | stream start frame (VACE extension now; direct KV prefill in Phase 2) |
| `ref_face.npy` | derived | `onboard_character.py`: ArcFace embedding of the largest face in the source | identity scoring (`bench/identity.py --ref`); drift guard reference (Phase 2) |
| `char.txt` | derived | written by hand for the test character; **auto-captioned by a VLM for a real photo** (Phase 2, Qwen3-VL 8B is installed in ComfyUI) | `{CHAR}` text anchor that leads every prompt |
| `scene.txt` | derived / default | `onboard_character.py` | `{SCENE}` block (background, framing, camera) |
| `gallery/*.png` + `gallery_qc.csv` | optional | `onboard_character.py --gallery`: 24 Qwen-Image 2.1 edits of the source, each scored with ArcFace against `ref_face.npy` | character-LoRA dataset (Phase 2), multi-view identity reference |
| `anchors/<name>.png` + `<name>_tokens.npy` + `anchors.json` + `_masks.png` | derived (`source`) / optional (gallery views) | `onboard_character.py --anchors source[,v01_three_quarter_left,...]`: stream-sized image + GrabCut subject weight per DiT token (16×16 px) | Phase 2 identity anchors (KV) and the DVA subject mask. `source` is the start frame itself, so one image is always enough |
| `face_ref_320x576.png` | derived | `onboard_character.py --face-ref`: head region of the start frame on the backdrop colour | face-crop VACE R2V comparison (Phase 2; rejected) |
| `head_tokens.npy` + `_head_mask.png` | derived | `onboard_character.py --head-mask`: head + hair weight per DiT token (person mask above the chin, plus hair-coloured pixels to the shoulders) | enables clothing/scene changes in the plugin: the transition window releases and re-anchors only the non-head tokens. Also used by the head-only presets. Without it the stream still runs, but clothing/scene prompts won't take |
| `embeds/*.pt` | cache | the `rtg-character` plugin: UMT5 embedding of each `{CHAR}` + action + `{SCENE}` prompt it has encoded (~4 MB each) | fast plugin loads; no text-encoder swap onto the GPU for known actions. Safe to delete |
| `lora/` | optional | ai-toolkit on the gallery (Phase 2) | identity baked into the weights |
| `character.json` | derived | `onboard_character.py` | manifest: what exists, sizes, provenance (prompts, seeds, models, timings) |

**Rule for the runtime:** it must start and run from `source.png` → `ref_320x576.png` + `char.txt` + `scene.txt` alone. Gallery, LoRA and drift-guard data improve identity when present, but nothing may *require* them.

## Onboarding commands (WSL, identity-harness env)

```bash
cd /mnt/c/git/projects/real-time-gen
PY=~/src/rtg-bench/.venv/bin/python
# one image in -> package (no GPU generation needed)
$PY tools/onboard_character.py --id <id> --source /path/to/one_image.png --char-text "A realistic video of ..."
# optional: synthesize the multi-view gallery (needs scripts/comfy_headless.ps1 running; ~30 s per view)
$PY tools/onboard_character.py --id <id> --gallery
# identity anchors for the Phase 2 identity layer ('source' only = single-image contract)
$PY tools/onboard_character.py --id <id> --anchors source
# head + hair mask for the plugin's default identity anchoring (needed for clothing/scene changes)
$PY tools/onboard_character.py --id <id> --head-mask
```

## Guidance for a real photo (later)

- **Use only photos of yourself, or of someone who has agreed to it.**
- Best input: a frontal, neutral expression, even light, plain background, framed waist-up. That frames like the start of the stream, and a neutral pose reduces "snap-back" to the start pose.
- A selfie or head-and-shoulders photo still works: the face-aware crop gives a chest-up start frame. Hand actions (wave, clap) will then partly leave the frame, so the action vocabulary should adapt.
- Face height at stream resolution matters for identity. `character.json` records `face_height_px_in_ref`. The test character's is 118 px at 320×576; aim for ≥ 90 px.

## Test character: `mara`

Synthetic, generated for this project (no real person). Made with Qwen-Image 2.1 text-to-image (int8, 30 steps, euler/simple, cfg 1) at 960×1728, exactly 3× the stream frame. The prompt and seeds are in `characters/mara/candidates/candidates.json`.

- **v1 prompt** (seeds 101–104) was rejected: mid-thigh framing (face ~60 px at stream size), a window in frame, and dark-brown hair instead of auburn.
- **v2 prompt** (seeds 201–204): tighter framing, a seamless grey backdrop, copper-auburn hair, prominent freckles. **Seed 203** was chosen as `source.png`: the most frontal and neutral, with every distinctive feature visible.
- `{CHAR}`: "A realistic video of a woman in her late 20s with shoulder-length wavy copper-auburn hair, prominent freckles, bright green eyes, wearing a chunky mustard-yellow knit sweater and small gold hoop earrings". This is the same person as the Phase 0 text-only baseline, with the hair colour made explicit.
