#!/usr/bin/env bash
# Run as your normal WSL user. Creates ~/src/rtg-bench/.venv for the identity harness
# (insightface ArcFace + DINOv2), kept separate from Scope's pinned environment.
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

mkdir -p "$HOME/src/rtg-bench" && cd "$HOME/src/rtg-bench"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch==2.9.1" "numpy<2.3" pillow av transformers insightface onnxruntime-gpu opencv-python-headless

# insightface depends on the CPU-only "onnxruntime", which shadows onnxruntime-gpu. Swap it out.
uv pip uninstall --python .venv/bin/python onnxruntime onnxruntime-gpu || true
# onnxruntime-gpu targets CUDA 13; the extras pull the matching cuBLAS/cuDNN wheels (torch here is cu128).
uv pip install --python .venv/bin/python "onnxruntime-gpu[cuda,cudnn]"

.venv/bin/python - <<'PY'
import torch  # loads the CUDA/cuDNN libs from the venv first, so onnxruntime-gpu can find them
import onnxruntime as ort, insightface
ort.preload_dlls()
print("onnxruntime", ort.__version__, ort.get_available_providers())
print("torch", torch.__version__, torch.cuda.is_available())
print("insightface", insightface.__version__)
PY
