#!/usr/bin/env bash
# Scope's own RIFE artifact (pipeline "rife"): config.json + flownet.pkl (Practical-RIFE v4.25) from the
# Hugging Face repo daydreamlive/RIFE into ~/.daydream-scope/models/RIFE.
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$HOME/src/scope"
# the node registry is only filled inside a running server, so hand the artifact to Scope's downloader directly
uv run --no-sync python -c "
from scope.core.pipelines.rife.schema import RIFEConfig
from scope.server.download_models import download_artifact, ensure_models_dir
for a in RIFEConfig.artifacts:
    download_artifact(a, ensure_models_dir(), 'rife')
"
ls -la "$HOME/.daydream-scope/models/RIFE"
sha256sum "$HOME/.daydream-scope/models/RIFE/flownet.pkl"
