"""Single-image character onboarding: ONE source image -> a character package.

    characters/<id>/
      source.png          the one input image (required; copied as-is)
      ref_320x576.png     stream start frame, face-aware 5:9 crop of the source (derived)
      ref_face.npy        ArcFace embedding of the source face (derived; identity scoring + drift guard)
      char.txt            {CHAR} text block (given with --char-text, or written later)
      scene.txt           {SCENE} text block (given with --scene-text, or default)
      gallery/*.png       optional: views synthesized from the source with Qwen-Image 2.1 edit
      gallery_qc.csv      optional: ArcFace similarity + yaw of each gallery view vs the source
      character.json      manifest (what exists, provenance)

Everything except source.png is derived, so the same command works for a generated test character
and, later, for a single photo of a real person. The gallery is optional: the runtime must work
from source.png + ref_320x576.png alone.

Runs in the identity-harness env (WSL):
  ~/src/rtg-bench/.venv/bin/python tools/onboard_character.py --id mara --source path/to/img.png \
      --char-text "..." [--gallery] [--gallery-only a01_wave,e01_smile]
The --gallery step needs the headless ComfyUI (scripts/comfy_headless.ps1) on 127.0.0.1:8189.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

PROJECT = Path(__file__).resolve().parents[1]
CHARS = PROJECT / "characters"
STREAM_W, STREAM_H = 320, 576
DEFAULT_SCENE = "in a bright minimal studio with a plain light-grey wall, waist-up shot, static camera, soft daylight"

KEEP = (
    " Keep exactly the same person: same face, facial features, skin details, hairstyle and hair colour, "
    "same clothes and accessories, same plain background and same lighting. Photorealistic."
)
KEEP_NO_LIGHT = (
    " Keep exactly the same person: same face, facial features, skin details, hairstyle and hair colour, "
    "same clothes and accessories, same plain background. Photorealistic."
)
# Character-agnostic edit prompts ("the person"), so the same set works for any single input image.
GALLERY: dict[str, str] = {
    # head pose / view
    "v01_three_quarter_left": "Turn the person's head and shoulders so the face is seen in a three-quarter view, facing towards the left side of the image." + KEEP,
    "v02_three_quarter_right": "Turn the person's head and shoulders so the face is seen in a three-quarter view, facing towards the right side of the image." + KEEP,
    "v03_profile_left": "Show the person in side profile, facing the left edge of the image." + KEEP,
    "v04_profile_right": "Show the person in side profile, facing the right edge of the image." + KEEP,
    "v05_look_up": "The person tilts their head slightly up, looking just above the camera." + KEEP,
    "v06_look_down": "The person tilts their head slightly down, looking at the floor in front of them." + KEEP,
    # expressions
    "e01_smile_teeth": "The person gives a broad, warm smile showing their teeth, looking at the camera." + KEEP,
    "e02_laugh": "The person laughs heartily, eyes squinting, head tilted back slightly." + KEEP,
    "e03_surprised": "The person looks surprised, eyebrows raised and mouth slightly open." + KEEP,
    "e04_frown": "The person has a serious frown with furrowed brows." + KEEP,
    "e05_talking": "The person is talking mid-sentence, mouth open as if speaking to the camera." + KEEP,
    "e06_eyes_closed": "The person closes their eyes with a calm, relaxed expression." + KEEP,
    # actions (Phase 1 vocabulary)
    "a01_wave": "The person waves at the camera with their right hand raised to shoulder height, smiling." + KEEP,
    "a02_arms_crossed": "The person crosses their arms over their chest." + KEEP,
    "a03_clap": "The person claps their hands together in front of their chest." + KEEP,
    "a04_point": "The person points towards the left side of the image with their right hand, looking where they point." + KEEP,
    "a05_hands_on_hips": "The person puts both hands on their hips with a confident expression." + KEEP,
    "a06_nod": "The person nods, chin lowered slightly, with a small smile." + KEEP,
    "a07_over_shoulder": "The person turns their body away from the camera and looks back over their left shoulder towards the camera." + KEEP,
    "a08_drink": "The person holds a white ceramic mug with both hands and takes a sip." + KEEP,
    # framing / light
    "f01_close_up": "Zoom in to a close-up head-and-shoulders portrait of the person." + KEEP,
    "f02_full_body": "Zoom out to show the person's full body standing, wearing blue jeans and white sneakers." + KEEP,
    "f03_warm_light": "Change the lighting to warm golden late-afternoon sunlight coming from the right side." + KEEP_NO_LIGHT,
    "f04_sitting": "The person sits on a simple wooden stool, shown from the waist up." + KEEP,
}


def face_aware_crop(img: Image.Image, face_box: tuple[float, float, float, float] | None) -> tuple[Image.Image, float]:
    """Largest STREAM_W:STREAM_H crop that puts the face centred horizontally and at ~1/3 height.
    Returns the resized crop and the source->stream scale factor."""
    W, H = img.size
    target = STREAM_W / STREAM_H
    cw, ch = (W, int(round(W / target))) if W / H < target else (int(round(H * target)), H)
    cw, ch = min(cw, W), min(ch, H)
    if face_box is not None:
        cx = (face_box[0] + face_box[2]) / 2
        cy = (face_box[1] + face_box[3]) / 2
        x0 = int(round(min(max(cx - cw / 2, 0), W - cw)))
        y0 = int(round(min(max(cy - ch / 3, 0), H - ch)))
    else:
        x0, y0 = (W - cw) // 2, (H - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((STREAM_W, STREAM_H), Image.LANCZOS), STREAM_H / ch


TOKEN_PX = 16  # one DiT token = 2x2 latent pixels = 16x16 image pixels


def subject_mask(rgb: np.ndarray, face_box) -> np.ndarray:
    """Person mask (bool HxW) by GrabCut seeded from the face box: the inner face is sure foreground,
    head + torso widening to the frame bottom is probable foreground, the top border is sure background.
    Needs no extra model, so it works the same for a real photo."""
    import cv2

    H, W = rgb.shape[:2]
    m = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if face_box is not None:
        x0, y0, x1, y1 = (float(v) for v in face_box)
        fw, fh, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
        # probable person: head ellipse (with hair) + torso trapezoid widening to the frame bottom
        head = ((xx - cx) / (1.15 * fw)) ** 2 + ((yy - (cy - 0.12 * fh)) / (0.95 * fh)) ** 2 <= 1.0
        shoulder = y1 + 0.25 * fh
        t = np.clip((yy - shoulder) / max(1.0, H - shoulder), 0, 1)
        half = (1.5 + 0.8 * t) * fw
        torso = (yy >= y1 - 0.1 * fh) & (np.abs(xx - cx) <= np.where(yy < shoulder, 0.55 * fw, half))
        m[head | torso] = cv2.GC_PR_FGD
        m[int(y0 + 0.15 * fh) : int(y1 - 0.1 * fh), int(x0 + 0.2 * fw) : int(x1 - 0.2 * fw)] = cv2.GC_FGD
        top = int(max(0, y0 - 0.9 * fh))
    else:
        m[H // 8 :, W // 6 : W - W // 6] = cv2.GC_PR_FGD
        top = H // 8
    b = max(2, W // 64)
    m[:b, :] = cv2.GC_BGD
    m[:top, :b] = cv2.GC_BGD
    m[:top, W - b :] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(np.ascontiguousarray(rgb[:, :, ::-1]), m, None, bgd, fgd, 8, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    # keep the component that holds the face; drop stray background islands
    n, lab = cv2.connectedComponents(fg)
    if n > 2 and face_box is not None:
        keep = lab[int(cy), int(cx)]
        if keep > 0:
            fg = (lab == keep).astype(np.uint8)
    return fg.astype(bool)


def token_weights(mask: np.ndarray) -> np.ndarray:
    """Fraction of subject pixels per DiT token, shape [H/16, W/16] (row-major = the model's token order)."""
    H, W = mask.shape
    return mask.reshape(H // TOKEN_PX, TOKEN_PX, W // TOKEN_PX, TOKEN_PX).mean(axis=(1, 3)).astype(np.float32)


def build_anchors(root: Path, names: list[str], embed, ref_emb) -> dict:
    """characters/<id>/anchors/<name>.png (stream-sized) + <name>_tokens.npy (subject weight per token).
    'source' is the package's own start frame, so one image is always enough; gallery keys are optional."""
    out_dir = root / "anchors"
    out_dir.mkdir(exist_ok=True)
    meta = {}
    tiles = []
    for name in names:
        if name == "source":
            img = Image.open(root / f"ref_{STREAM_W}x{STREAM_H}.png").convert("RGB")
        else:
            src = Image.open(root / "gallery" / f"{name}.png").convert("RGB")
            faces = embed.app.get(np.asarray(src)[:, :, ::-1])
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None
            img, _ = face_aware_crop(src, tuple(face.bbox) if face is not None else None)
        rgb = np.asarray(img)
        faces = embed.app.get(rgb[:, :, ::-1])
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None
        mask = subject_mask(rgb, face.bbox if face is not None else None)
        tw = token_weights(mask)
        img.save(out_dir / f"{name}.png")
        np.save(out_dir / f"{name}_tokens.npy", tw)
        sim = float(np.dot(ref_emb, face.normed_embedding / np.linalg.norm(face.normed_embedding))) \
            if (face is not None and ref_emb is not None) else None
        yaw = float(face.pose[1]) if face is not None and getattr(face, "pose", None) is not None else None
        meta[name] = {
            "image": f"{name}.png",
            "tokens": f"{name}_tokens.npy",
            "reference": True,
            "sim_to_source": None if sim is None else round(sim, 4),
            "yaw": None if yaw is None else round(yaw, 1),
            "subject_fraction": round(float(mask.mean()), 3),
            "subject_tokens": int((tw > 0.5).sum()),
        }
        over = rgb.copy()
        over[~mask] = (over[~mask] * 0.25).astype(np.uint8)
        tiles.append(Image.fromarray(np.concatenate([rgb, over], axis=1)))
        print(f"[anchors] {name:26s} sim={meta[name]['sim_to_source']} yaw={meta[name]['yaw']} "
              f"subject={meta[name]['subject_fraction']:.2f} tokens={meta[name]['subject_tokens']}")
    (out_dir / "anchors.json").write_text(json.dumps(meta, indent=2))
    if tiles:
        sheet = Image.new("RGB", (tiles[0].width * len(tiles), tiles[0].height))
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * t.width, 0))
        sheet.save(out_dir / "_masks.png")
    return meta


def build_head_mask(root: Path, embed) -> Path:
    """head_tokens.npy: weight per DiT token of the head + hair region in the stream reference (the person
    mask above the shoulder line, within ~1.6 face widths of the face centre). The Phase 2 'head' sink
    region anchors only these tokens, leaving body, clothing and background free to follow prompts."""
    img = Image.open(root / f"ref_{STREAM_W}x{STREAM_H}.png").convert("RGB")
    rgb = np.asarray(img)
    faces = embed.app.get(rgb[:, :, ::-1])
    if not faces:
        raise SystemExit("no face in the stream reference")
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    x0, y0, x1, y1 = (float(v) for v in f.bbox)
    fw, fh, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
    person = subject_mask(rgb, f.bbox)
    yy, xx = np.mgrid[0 : rgb.shape[0], 0 : rgb.shape[1]]
    near = np.abs(xx - cx) <= 1.6 * fw
    head = person & near & (yy <= y1 + 0.4 * fh)  # face, chin, top of the neck, upper hair
    # below the chin keep only hair-coloured pixels (hair ends, not the clothing at the shoulders)
    top = person & (yy >= y0 - 0.35 * fh) & (yy <= y0 + 0.05 * fh) & near
    if top.any():
        hair = np.median(rgb[top].astype(np.float32), axis=0)
        dist = np.linalg.norm(rgb.astype(np.float32) - hair, axis=-1)
        band = person & near & (yy > y1 + 0.4 * fh) & (yy <= y1 + 1.0 * fh) & (dist < 45)
        head |= band
    tw = token_weights(head)
    np.save(root / "head_tokens.npy", tw)
    over = rgb.copy()
    over[~head] = (over[~head] * 0.25).astype(np.uint8)
    Image.fromarray(np.concatenate([rgb, over], axis=1)).save(root / "_head_mask.png")
    print(f"[head] head_tokens.npy: {int((tw > 0.5).sum())} of {tw.size} tokens ({head.mean():.2f} of pixels)")
    return root / "head_tokens.npy"


def build_face_ref(root: Path, embed) -> Path:
    """face_ref_<W>x<H>.png: the head region of the stream reference (same position and scale), everything
    else filled with the backdrop colour. For the Phase 2 face-crop R2V comparison: reference conditioning
    on the face only, so it can't pull the body back to the start pose."""
    img = Image.open(root / f"ref_{STREAM_W}x{STREAM_H}.png").convert("RGB")
    rgb = np.asarray(img).copy()
    faces = embed.app.get(rgb[:, :, ::-1])
    if not faces:
        raise SystemExit("no face in the stream reference")
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    x0, y0, x1, y1 = (float(v) for v in f.bbox)
    fw, fh, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
    yy, xx = np.mgrid[0 : rgb.shape[0], 0 : rgb.shape[1]]
    head = ((xx - cx) / (0.95 * fw)) ** 2 + ((yy - (cy - 0.12 * fh)) / (0.85 * fh)) ** 2 <= 1.0
    backdrop = np.median(rgb[:8].reshape(-1, 3), axis=0).astype(np.uint8)
    rgb[~head] = backdrop
    out = root / f"face_ref_{STREAM_W}x{STREAM_H}.png"
    Image.fromarray(rgb).save(out)
    print(f"[face_ref] {out.name}: head ellipse {int(1.9 * fw)}x{int(1.7 * fh)} px, backdrop {backdrop.tolist()}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--source", type=Path, help="the one input image (omit to reuse characters/<id>/source.png)")
    ap.add_argument("--char-text", help="{CHAR} block; for user photos this will come from a captioner later")
    ap.add_argument("--scene-text", default=DEFAULT_SCENE)
    ap.add_argument("--gallery", action="store_true", help="synthesize gallery views via ComfyUI (Qwen-Image edit)")
    ap.add_argument("--gallery-only", help="comma-separated subset of gallery keys")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--anchors", help="comma-separated identity anchors to build: 'source' and/or gallery keys "
                    "(Phase 2 KV anchors; 'source' alone keeps the single-image contract)")
    ap.add_argument("--face-ref", action="store_true", help="build face_ref_<W>x<H>.png (face-crop R2V test)")
    ap.add_argument("--head-mask", action="store_true", help="build head_tokens.npy (head+hair-only identity anchoring)")
    args = ap.parse_args()

    from identity import ArcFaceEmbedder  # bench/identity.py

    root = CHARS / args.id
    root.mkdir(parents=True, exist_ok=True)
    src_path = root / "source.png"
    if args.source and args.source.resolve() != src_path.resolve():
        Image.open(args.source).convert("RGB").save(src_path)
    if not src_path.exists():
        raise SystemExit(f"no source image: {src_path}")
    src = Image.open(src_path).convert("RGB")

    embed = ArcFaceEmbedder()
    faces = embed.app.get(np.asarray(src)[:, :, ::-1])
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None
    if face is None:
        print("[onboard] WARNING: no face found in source; centre crop, no ref_face.npy")
    else:
        np.save(root / "ref_face.npy", face.normed_embedding / np.linalg.norm(face.normed_embedding))
    ref, scale = face_aware_crop(src, tuple(face.bbox) if face is not None else None)
    ref.save(root / f"ref_{STREAM_W}x{STREAM_H}.png")
    ref_face_px = round(float(face.bbox[3] - face.bbox[1]) * scale) if face is not None else None
    if args.char_text:
        (root / "char.txt").write_text(args.char_text.strip() + "\n")
    if not (root / "scene.txt").exists() or args.scene_text != DEFAULT_SCENE:
        (root / "scene.txt").write_text(args.scene_text.strip() + "\n")

    manifest_path = root / "character.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(
        {
            "id": args.id,
            "source": "source.png",
            "source_size": list(src.size),
            "ref": f"ref_{STREAM_W}x{STREAM_H}.png",
            "ref_face": "ref_face.npy" if face is not None else None,
            "face_height_px_in_ref": ref_face_px,
            "char_text": "char.txt" if (root / "char.txt").exists() else None,
            "scene_text": "scene.txt",
        }
    )

    if args.gallery:
        import comfy_client as cc

        keys = args.gallery_only.split(",") if args.gallery_only else list(GALLERY)
        uploaded = cc.upload_image(src_path, name=f"{args.id}_source.png")
        (root / "gallery").mkdir(exist_ok=True)
        log = manifest.setdefault("gallery", {})
        for k in keys:
            t0 = time.time()
            prefix = f"{args.id}/gallery/_tmp_{k}"
            outs = cc.run(cc.edit_graph([uploaded], GALLERY[k], seed=args.seed, prefix=prefix, steps=args.steps), CHARS)
            dst = root / "gallery" / f"{k}.png"
            shutil.move(str(outs[0]), dst)
            log[k] = {"prompt": GALLERY[k], "seed": args.seed, "steps": args.steps, "model": cc.UNET, "secs": round(time.time() - t0, 1)}
            print(f"[onboard] gallery {k}: {time.time() - t0:.1f}s -> {dst.name}", flush=True)
        # Score every gallery view against the source face.
        ref_emb = np.load(root / "ref_face.npy") if (root / "ref_face.npy").exists() else None
        rows = []
        for p in sorted((root / "gallery").glob("*.png")):
            img = np.asarray(Image.open(p).convert("RGB"))
            emb = embed(img)
            sim = float(np.dot(ref_emb, emb)) if (emb is not None and ref_emb is not None) else float("nan")
            rows.append({"view": p.stem, "sim": round(sim, 4), "yaw": round(embed.last_yaw, 1), "face": emb is not None})
        with (root / "gallery_qc.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["view", "sim", "yaw", "face"])
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"[qc] {r['view']:26s} sim={r['sim']:.3f} yaw={r['yaw']:6.1f} face={r['face']}")

    if args.face_ref:
        manifest["face_ref"] = build_face_ref(root, embed).name
    if args.head_mask:
        manifest["head_tokens"] = build_head_mask(root, embed).name
    if args.anchors:
        ref_emb = np.load(root / "ref_face.npy") if (root / "ref_face.npy").exists() else None
        manifest["anchors"] = build_anchors(root, [a.strip() for a in args.anchors.split(",") if a.strip()],
                                            embed, ref_emb)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[onboard] wrote {root}")


if __name__ == "__main__":
    main()
