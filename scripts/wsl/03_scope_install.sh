#!/usr/bin/env bash
# Run as your normal WSL user. Clones (if needed) and installs Daydream Scope into ~/src/scope.
# Log: ~/src/scope-uv-sync.log
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

cd "$HOME/src"
if [ ! -d scope ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/daydreamlive/scope
fi
cd scope
git log -1 --format="scope @ %h %cd %s"

uv sync --group dev > "$HOME/src/scope-uv-sync.log" 2>&1 || { echo "uv sync failed"; tail -40 "$HOME/src/scope-uv-sync.log"; exit 1; }
tail -5 "$HOME/src/scope-uv-sync.log"

uv run python - <<'PY'
import importlib.util as u, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch list", torch.cuda.get_arch_list())
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
for m in ["flash_attn", "sageattention", "triton", "torchao", "peft"]:
    print(m, bool(u.find_spec(m)))
PY
