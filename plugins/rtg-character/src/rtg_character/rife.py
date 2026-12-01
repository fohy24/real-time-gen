"""RIFE x2 frame interpolation inside the plugin: 16 generated fps -> 32 displayed fps.

Uses Scope's RIFE HDv3 model (Practical-RIFE v4.25 weights, `~/.daydream-scope/models/RIFE/flownet.pkl`, the
artifact of Scope's `rife` pipeline) directly rather than as a graph postprocessor, because Scope's postprocessor
(a) interpolates only inside a chunk (12 -> 23 frames: one in-between frame missing at every chunk boundary) and
(b) plays at its measured output rate (playback speed would follow generation speed). Here each chunk becomes
exactly 2x: [mid(prev_last, f0), f0, mid(f0, f1), f1, ..., mid(f10, f11), f11], one batched pass, all on the GPU,
and the plugin reports frame_rate x 2 and paces on the real playback queue.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def rife_weights_dir() -> Path | None:
    try:
        from scope.server.models_config import get_models_dir

        candidates = [get_models_dir() / "RIFE"]
    except Exception:
        candidates = []
    candidates.append(Path.home() / ".daydream-scope" / "models" / "RIFE")
    for d in candidates:
        if (d / "flownet.pkl").exists():
            return d
    return None


class ChunkInterpolator:
    def __init__(self, weights_dir: Path, device: torch.device | str = "cuda"):
        from scope.core.pipelines.rife.modules.RIFE_HDv3 import Model

        self.device = torch.device(device)
        self.model = Model()
        self.model.load_model(str(weights_dir), -1)
        self.model.eval()
        self.model.flownet.to(self.device)
        self.prev: torch.Tensor | None = None  # last frame of the previous chunk, [1, C, H, W]
        # pairs per IFNet pass. All 12 at once: 24.0 ms per chunk, 1.7 GB of activations at 320x576; 6: 25.7 ms,
        # 0.95 GB; 4 keeps RIFE's transient below the DiT's own per-chunk transient (~1.4 GiB)
        self.max_batch = 4
        self.last_s = 0.0

    def reset(self) -> None:
        self.prev = None

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """[T, H, W, C] float in [0, 1] (the pipeline's output) -> [2T, H, W, C], same device and dtype."""
        T, H, W, C = frames.shape
        x = frames.permute(0, 3, 1, 2).to(self.device, torch.float32)  # [T, C, H, W]
        prev = self.prev if (self.prev is not None and self.prev.shape[1:] == x.shape[1:]) else x[:1]
        left = torch.cat([prev, x[:-1]], 0)
        ph, pw = (-H) % 32, (-W) % 32  # IFNet works on multiples of 32
        pad = (0, pw, 0, ph)
        parts = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, T, self.max_batch):
                a, b = F.pad(left[i : i + self.max_batch], pad), F.pad(x[i : i + self.max_batch], pad)
                parts.append(self.model.inference(a, b, timestep=0.5, scale=1.0)[:, :, :H, :W].float())
        mid = torch.cat(parts).clamp(0, 1)
        out = torch.stack([mid, x], dim=1).reshape(2 * T, C, H, W)  # mid0, f0, mid1, f1, ...
        self.prev = x[-1:].clone()
        return out.permute(0, 2, 3, 1).to(frames.dtype)


def load_interpolator(device: torch.device | str = "cuda") -> ChunkInterpolator | None:
    d = rife_weights_dir()
    if d is None:
        logger.warning("rtg-character: RIFE weights not found (~/.daydream-scope/models/RIFE/flownet.pkl); "
                       "interpolation off. Download them with scripts/wsl/download_rife.sh")
        return None
    try:
        return ChunkInterpolator(d, device)
    except Exception as e:  # never fail the pipeline load over the display add-on
        logger.warning(f"rtg-character: RIFE failed to load ({e}); interpolation off")
        return None
