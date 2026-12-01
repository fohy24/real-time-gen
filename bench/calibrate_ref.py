"""Identity ceiling at stream resolution: ArcFace similarity of the source face vs the same image
downscaled to the stream frame (and vs a few gallery views downscaled the same way).

  ~/src/rtg-bench/.venv/bin/python bench/calibrate_ref.py characters/mara
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from identity import ArcFaceEmbedder  # noqa: E402

root = Path(sys.argv[1])
emb = ArcFaceEmbedder()
src = np.asarray(Image.open(root / "source.png").convert("RGB"))
ref_src = emb(src)


def at_stream_res(p: Path) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    return np.asarray(im.resize((320, round(im.height * 320 / im.width)), Image.LANCZOS))


rows = [("ref_320x576 (downscaled source)", np.asarray(Image.open(root / "ref_320x576.png").convert("RGB")))]
for name in ["e01_smile_teeth", "e02_laugh", "a01_wave", "v02_three_quarter_right"]:
    p = root / "gallery" / f"{name}.png"
    if p.exists():
        rows.append((f"{name} @320w", at_stream_res(p)))
for label, img in rows:
    e = emb(img)
    print(f"{label:40s} sim_to_source={float(np.dot(ref_src, e)) if e is not None else float('nan'):.3f}")
