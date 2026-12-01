#!/usr/bin/env bash
# Run as your normal WSL user. Downloads Scope model files for the given pipelines.
# Usage: bash 04_download_models.sh longlive memflow reward-forcing
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$HOME/src/scope"
for p in "$@"; do
  echo "=== downloading models for $p"
  uv run download_models --pipeline "$p"
done
du -sh "$HOME/.daydream-scope/models" 2>/dev/null || true
df -h "$HOME" | tail -1
