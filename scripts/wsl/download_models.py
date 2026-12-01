"""Download Scope model artifacts for one or more pipelines.

Workaround for Scope v0.2.5: `uv run download_models -p <id>` reports "No artifacts defined"
because the standalone CLI never imports the pipeline registry. Importing it first fixes that.

Usage (WSL):  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/scripts/wsl/download_models.py longlive memflow
"""

import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import scope.core.pipelines.registry  # noqa: E402,F401  (populates the node registry)
from scope.server.artifact_registry import get_artifacts_for_pipeline  # noqa: E402
from scope.server.download_models import download_models  # noqa: E402

for pid in sys.argv[1:]:
    arts = get_artifacts_for_pipeline(pid)
    print(f"=== {pid}: {len(arts)} artifacts")
    for a in arts:
        print("   ", getattr(a, "repo_id", a), getattr(a, "files", ""))
    download_models(pid)
