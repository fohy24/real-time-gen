"""Generate source-image candidates for the synthetic test character with Qwen-Image 2.1 (text-to-image).

This step exists only because the test character is synthetic. For a real person the pipeline starts
at tools/onboard_character.py with their one photo.

Runs in the identity-harness env (WSL), needs the headless ComfyUI on 127.0.0.1:8189:
  ~/src/rtg-bench/.venv/bin/python tools/make_test_character.py --id mara --seeds 101 102 103 104
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comfy_client as cc  # noqa: E402

CHARS = Path(__file__).resolve().parents[1] / "characters"

# Same character as the Phase 0 text-only baseline (bench/scope_bench.py CHAR), so the two are comparable.
# v2 (2026-11-29): v1 framed mid-thigh (face ~60 px at 320x576), put a window in frame and drifted to
# dark-brown hair. v2 tightens framing, uses a seamless backdrop and off-camera light, and pushes the
# distinctive features (copper-auburn hair, prominent freckles) that make identity measurable.
MARA = (
    "A vertical realistic photograph of a woman in her late twenties in a photo studio, standing in front of "
    "a seamless plain light-grey paper backdrop that fills the entire background. The frame is cut at her "
    "waist: her head and shoulders fill the upper half of the image, with a little headroom above her hair. "
    "She faces the camera directly, centred, with a calm neutral expression, mouth closed, arms relaxed at "
    "her sides. She has shoulder-length wavy copper-auburn red hair with a soft side part, fair skin with "
    "prominent natural freckles across her nose and cheeks, bright green eyes and straight auburn eyebrows. "
    "She wears a chunky mustard-yellow knit crew-neck sweater and small gold hoop earrings. Lighting is soft "
    "and even from a large softbox to the left of the camera, out of frame, with gentle shadows on the right "
    "side of her face. There are no windows, objects, text or patterns anywhere. The overall composition is "
    "simple and symmetrical with a calm, natural mood, like a casting reference photo."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="mara")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104])
    ap.add_argument("--width", type=int, default=960)   # 960x1728 = exactly 3x the 320x576 stream frame
    ap.add_argument("--height", type=int, default=1728)
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()

    out = CHARS / args.id / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    log = {"prompt": MARA, "model": cc.UNET, "text_encoder": cc.CLIP, "width": args.width,
           "height": args.height, "steps": args.steps, "seeds": {}}
    for s in args.seeds:
        t0 = time.time()
        paths = cc.run(cc.t2i_graph(MARA, args.width, args.height, s, f"{args.id}/candidates/_tmp_s{s}", args.steps), CHARS)
        dst = out / f"source_s{s}.png"
        shutil.move(str(paths[0]), dst)
        log["seeds"][s] = {"file": dst.name, "secs": round(time.time() - t0, 1)}
        print(f"[t2i] seed {s}: {time.time() - t0:.1f}s -> {dst}", flush=True)
    (out / "candidates.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
