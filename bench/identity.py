"""Identity harness: per-chunk similarity of a generated stream to a character reference.

Inputs: a reference image, plus generated frames given as a video file or a directory of images.
Output: a CSV with one row per chunk, and a summary (median, p5, trend) printed and returned.

Metrics:
  arcface: cosine similarity of ArcFace embeddings (insightface buffalo_l: SCRFD detector +
           ArcFace R100). Use for photoreal faces. A chunk with no detected face scores NaN and
           is counted separately ("face_missing").
  dino:    cosine similarity of DINOv2 CLS embeddings on the whole frame, or on a crop if given.
           Use for stylised characters, where ArcFace is unreliable.

Usage:
  python bench/identity.py --ref characters/alice/ref_576x320.png --frames out/run1.mp4 \
      --metric arcface --chunk 12 --fps 16 --csv bench/runs/run1_identity.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# --------------------------------------------------------------------------- frame input


def iter_frames(src: Path):
    """Yield RGB uint8 frames (H, W, 3) from a video file or an image directory."""
    if src.is_dir():
        from PIL import Image

        for p in sorted(x for x in src.iterdir() if x.suffix.lower() in IMAGE_EXTS):
            yield np.asarray(Image.open(p).convert("RGB"))
        return
    import av  # PyAV

    with av.open(str(src)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def load_image(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


# --------------------------------------------------------------------------- embedders


class ArcFaceEmbedder:
    """Largest face in the frame -> L2-normalised 512-d ArcFace embedding."""

    def __init__(self, det_size: int = 640, gpu: bool = True):
        if gpu:
            import torch  # noqa: F401  (loads CUDA libs from the venv before onnxruntime)
            import onnxruntime

            onnxruntime.preload_dlls()
        from insightface.app import FaceAnalysis

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
        # landmark_3d_68 gives head pose (pitch, yaw, roll): ArcFace similarity drops with yaw even for
        # the same person, so we record it and also report a frontal-only median.
        self.app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition", "landmark_3d_68"],
            providers=providers,
        )
        self.app.prepare(ctx_id=0 if gpu else -1, det_size=(det_size, det_size))
        self.last_yaw = math.nan

    def __call__(self, rgb: np.ndarray) -> np.ndarray | None:
        faces = self.app.get(rgb[:, :, ::-1])  # insightface expects BGR
        if not faces:
            self.last_yaw = math.nan
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        pose = getattr(face, "pose", None)
        self.last_yaw = float(pose[1]) if pose is not None else math.nan
        emb = face.normed_embedding
        return emb / np.linalg.norm(emb)


class DinoEmbedder:
    """DINOv2 CLS embedding of the frame (or a fixed crop), L2-normalised."""

    def __init__(self, model: str = "facebook/dinov2-small", crop: tuple[int, int, int, int] | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        self.crop = crop  # (x0, y0, x1, y1) in pixels

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if self.crop:
            x0, y0, x1, y1 = self.crop
            rgb = rgb[y0:y1, x0:x1]
        with self.torch.no_grad():
            inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
            cls = self.model(**inputs).last_hidden_state[:, 0]
        emb = cls[0].float().cpu().numpy()
        return emb / np.linalg.norm(emb)


# --------------------------------------------------------------------------- scoring


@dataclass
class Summary:
    chunks: int
    scored: int
    face_missing: int
    median: float
    p5: float
    median_frontal: float  # chunks whose mean |yaw| <= FRONTAL_YAW
    frontal_chunks: int
    trend: float  # median of last minute minus median of first minute (NaN if < 2 min)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


FRONTAL_YAW = 25.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def score_stream(
    ref: np.ndarray,
    frames,
    embed,
    chunk: int = 12,
    fps: float = 16.0,
    per_chunk: int = 3,
) -> tuple[list[dict], Summary]:
    """Score `per_chunk` evenly spaced frames per chunk against the reference; one row per chunk
    with the mean similarity and mean yaw of the frames where a face was found."""
    ref_emb = embed(ref)
    if ref_emb is None:
        raise SystemExit("No face found in the reference image; use --metric dino for this character.")
    step = max(1, chunk // per_chunk)
    offsets = {step // 2 + k * step for k in range(per_chunk)}

    rows: list[dict] = []
    cur: dict | None = None

    def flush(c: dict | None) -> None:
        if c is None:
            return
        sims, yaws = c.pop("_sims"), c.pop("_yaws")
        c["sim"] = float(np.mean(sims)) if sims else math.nan
        c["yaw"] = float(np.nanmean(yaws)) if yaws and not all(math.isnan(y) for y in yaws) else math.nan
        c["faces"] = len(sims)
        rows.append(c)

    for i, frame in enumerate(frames):
        if i % chunk not in offsets:
            continue
        idx = i // chunk
        if cur is None or cur["chunk"] != idx:
            flush(cur)
            cur = {"chunk": idx, "t_s": round(idx * chunk / fps, 3), "_sims": [], "_yaws": []}
        emb = embed(frame)
        if emb is not None:
            cur["_sims"].append(float(np.dot(ref_emb, emb)))
            cur["_yaws"].append(getattr(embed, "last_yaw", math.nan))
    flush(cur)

    scored = [r["sim"] for r in rows if not math.isnan(r["sim"])]
    frontal = [r["sim"] for r in rows if not math.isnan(r["sim"]) and abs(r.get("yaw", math.nan)) <= FRONTAL_YAW]
    per_min = int(round(60 * fps / chunk))
    first = [r["sim"] for r in rows[:per_min] if not math.isnan(r["sim"])]
    last = [r["sim"] for r in rows[-per_min:] if not math.isnan(r["sim"])]
    trend = (
        statistics.median(last) - statistics.median(first)
        if len(rows) >= 2 * per_min and first and last
        else math.nan
    )
    summary = Summary(
        chunks=len(rows),
        scored=len(scored),
        face_missing=len(rows) - len(scored),
        median=statistics.median(scored) if scored else math.nan,
        p5=percentile(scored, 0.05),
        median_frontal=statistics.median(frontal) if frontal else math.nan,
        frontal_chunks=len(frontal),
        trend=trend,
    )
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, help="reference image (omit to use --ref-frame from the stream)")
    ap.add_argument("--ref-frame", type=int, default=6,
                    help="without --ref: use this frame of the stream as the reference (self-consistency)")
    ap.add_argument("--frames", type=Path, required=True, help="video file or directory of frames")
    ap.add_argument("--metric", choices=["arcface", "dino"], default="arcface")
    ap.add_argument("--chunk", type=int, default=12, help="frames per generated chunk")
    ap.add_argument("--fps", type=float, default=16.0, help="content frame rate (before interpolation)")
    ap.add_argument("--per-chunk", type=int, default=3, help="frames scored per chunk (averaged)")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="dino only")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()

    embed = ArcFaceEmbedder(gpu=not args.cpu) if args.metric == "arcface" else DinoEmbedder(crop=args.crop)
    if args.ref:
        ref = load_image(args.ref)
    else:
        ref = next(f for i, f in enumerate(iter_frames(args.frames)) if i == args.ref_frame)
    rows, summary = score_stream(ref, iter_frames(args.frames), embed, args.chunk, args.fps, args.per_chunk)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["chunk", "t_s", "sim", "yaw", "faces"])
            w.writeheader()
            w.writerows(rows)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.as_dict().items()})


if __name__ == "__main__":
    main()
