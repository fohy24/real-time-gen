#!/usr/bin/env bash
# Run as your normal WSL user. Installs Node 24 LTS into ~/.local/node (no root) and builds Scope's frontend.
set -euo pipefail
export PATH="$HOME/.local/node/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

if ! command -v node >/dev/null 2>&1 || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 20 ]; then
  base="https://nodejs.org/dist/latest-v24.x"
  tmp="$(mktemp -d)"
  curl -fsSL "$base/SHASUMS256.txt" -o "$tmp/SHASUMS256.txt"
  file="$(grep -o 'node-v[0-9.]*-linux-x64.tar.xz' "$tmp/SHASUMS256.txt" | head -1)"
  curl -fsSL "$base/$file" -o "$tmp/$file"
  (cd "$tmp" && grep " $file\$" SHASUMS256.txt | sha256sum -c -)
  rm -rf "$HOME/.local/node" && mkdir -p "$HOME/.local/node"
  tar -xJf "$tmp/$file" -C "$HOME/.local/node" --strip-components=1
  rm -rf "$tmp"
fi
node --version && npm --version

cd "$HOME/src/scope/frontend"
npm ci --no-audit --no-fund --loglevel=error
npm run build
ls -la dist | head -5
