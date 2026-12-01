"""Host-RAM check for the plugin: RSS after load, after each text-encoder swap, and over chunks.

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/mem_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import psutil
import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

PROC = psutil.Process()


def rss() -> str:
    m = PROC.memory_info()
    return f"rss {m.rss / 2**30:5.2f} GiB"


def main() -> None:
    from rtg_character.pipeline import RTGCharacterConfig, RTGCharacterPipeline

    params = {n: f.default for n, f in RTGCharacterConfig.model_fields.items() if f.default is not None}
    params.update({"height": 576, "width": 320})
    pipe = RTGCharacterPipeline(**params)
    print(f"[mem] loaded: {rss()}  (pinned in place: {getattr(pipe.bank._stream, 'registered', 0)} tensors)", flush=True)
    pipe.bank.cache_dir = None  # force real encodes below
    tag = int(time.time()) % 100000
    for i in range(4):
        t0 = time.perf_counter()
        pipe.bank.precompute([pipe.director.compose(f"holds up {i + 2} fingers and smiles (take {tag})")])
        print(f"[mem] encode {i}: {rss()}  ({time.perf_counter() - t0:.2f} s)", flush=True)
    prompts = None
    for c in range(24):
        if c % 6 == 0:
            act = ["waves", "nods", "claps her hands", "laughs"][c // 6]
            prompts = [{"text": f"{act} (take {tag})", "weight": 100.0}]
        pipe(prompts=prompts, input_mode="text", manage_cache=True)
        if c % 6 == 5:
            print(f"[mem] chunk {c}: {rss()}  swaps={pipe.bank.swaps} streamed encodes={pipe.bank.encodes} "
                  f"last {pipe.bank.encode_s[-1] if pipe.bank.encode_s else 0:.2f}s  "
                  f"vram peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
