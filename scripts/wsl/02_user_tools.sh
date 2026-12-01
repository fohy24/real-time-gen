#!/usr/bin/env bash
# Run as your normal WSL user (not root). Installs uv and sets up ~/src.
set -euo pipefail

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

mkdir -p "$HOME/src" "$HOME/models"
git lfs install --skip-repo >/dev/null
echo "ok: uv installed, ~/src and ~/models ready"
