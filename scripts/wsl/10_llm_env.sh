#!/usr/bin/env bash
# LLM director runtime (Phase 4, optional): a separate venv with llama-cpp-python (CPU), kept out of Scope's pinned
# environment like the ArcFace sidecar. The model comes from 08_ndi_llm_downloads.sh (~/models/llm).
#   tr -d "\r" < scripts/wsl/10_llm_env.sh > ~/llm_env.sh && bash ~/llm_env.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
D="$HOME/src/rtg-llm"
mkdir -p "$D"
cd "$D"
[ -d .venv ] || uv venv --python 3.12 .venv
# prebuilt CPU wheels (no compiler needed); falls back to a source build if no wheel matches
uv pip install --python .venv/bin/python "llama-cpp-python>=0.3.8" \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -c "import llama_cpp, sys; print('llama_cpp', llama_cpp.__version__, sys.version.split()[0])"
echo "=== llm env done"
