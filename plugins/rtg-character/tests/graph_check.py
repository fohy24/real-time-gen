"""CUDA graphs (graphs.py) against eager in one process: the same sends from a fresh stream, graphs off and on,
interleaved. Checks the generated frames are bit-identical to the first eager run and times the chunks.

  cd ~/src/scope && uv run --no-sync python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/graph_check.py
"""

from __future__ import annotations

import argparse
import copy
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

# chunk -> command, as the stream page sends them (the first sets `prompts`, later ones are transitions):
# re-cached user sends, automatic release/neutral returns (soft) and a release re-cache
SENDS = {0: "stands relaxed and looks at the camera", 7: "wave", 12: "cross your arms", 17: "stop", 20: "laugh"}


def reset_stream(pipe, director0) -> None:
    """Back to a fresh stream, as after load (what the warm-up leaves behind)."""
    pipe.first_call, pipe.last_mode = True, None
    clear = getattr(pipe.components.vae, "clear_cache", None)
    if callable(clear):
        clear()
    pipe.director = copy.deepcopy(director0)
    pipe._chunk = 0
    pipe.trace = []
    pipe._last_prompts_obj = pipe._last_transition_obj = pipe._last_sent = None
    pipe._last_phase = "neutral"
    pipe._transition_until, pipe._transition_from = None, 0
    pipe._gen_ema = None
    pipe.frame_rate = None


def run(pipe, chunks: int):
    frames, times, switched = [], [], []
    prompts_obj = None
    for i in range(chunks):
        kw = {"input_mode": "text", "manage_cache": True, "vace_context_scale": 1.0}
        text = SENDS.get(i)
        if text is not None:
            if prompts_obj is None:
                prompts_obj = [{"text": text, "weight": 100.0}]
            else:
                kw["transition"] = {"target_prompts": [{"text": text, "weight": 100.0}], "num_steps": 4,
                                    "temporal_interpolation_method": "linear"}
        kw["prompts"] = prompts_obj
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = pipe(**kw)["video"]
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        frames.append(out.float().cpu())
        tr = pipe.trace
        switched.append(i == 0 or tr[-1]["prompt"] != tr[-2]["prompt"])
    return frames, times, switched


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=24)
    # eager_deferred: eager with LongLive's own order of cache writes (all layers after the last one)
    ap.add_argument("--runs", default="eager_deferred,graph,eager,graph,eager_deferred")
    a = ap.parse_args()
    from rtg_character.pipeline import RTGCharacterConfig, RTGCharacterPipeline

    params = {n: f.default for n, f in RTGCharacterConfig.model_fields.items() if f.default is not None}
    params.update({"height": 576, "width": 320, "interpolation": False, "cuda_graphs": True})
    t0 = time.time()
    pipe = RTGCharacterPipeline(**params)
    runner = pipe.graphs
    print(f"[graph] loaded in {time.time() - t0:.1f}s (warm-up {pipe.warmup_s or 0:.1f}s); graphs {runner.summary()}; "
          f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB", flush=True)
    director0 = copy.deepcopy(pipe.director)
    ref = None
    rows = []
    for r, mode in enumerate(a.runs.split(",")):
        runner.enabled = mode == "graph"
        pipe.identity.state.kv_write_now = mode != "eager_deferred"
        reset_stream(pipe, director0)
        s0 = dict(runner.stats)
        torch.cuda.reset_peak_memory_stats()
        frames, times, switched = run(pipe, a.chunks)
        replays = runner.stats["replays"] - s0["replays"]
        eager = runner.stats["eager"] - s0["eager"]
        if ref is None:
            ref = frames
        exact = sum(bool(torch.equal(f, g)) for f, g in zip(frames, ref))
        maxdiff = max(float((f - g).abs().max()) for f, g in zip(frames, ref))
        first_bad = next((i for i, (f, g) in enumerate(zip(frames, ref)) if not torch.equal(f, g)), None)
        steady = [t for i, (t, s) in enumerate(zip(times, switched)) if i >= 6 and not s]
        sw = [t for i, (t, s) in enumerate(zip(times, switched)) if i >= 6 and s]
        row = {
            "run": r, "mode": mode, "exact_chunks": f"{exact}/{len(frames)}", "max_abs_diff": round(maxdiff, 6),
            "first_diff_chunk": first_bad,
            "steady_ms": round(1000 * statistics.median(steady), 1) if steady else None,
            "switch_ms": round(1000 * statistics.median(sw), 1) if sw else None,
            "forwards_graphed": replays, "forwards_eager": eager,
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        }
        rows.append(row)
        print(f"[graph] {row}", flush=True)
        print(f"[graph]   chunk ms: {[round(1000 * t) for t in times]}", flush=True)
    print(f"[graph] runner {runner.summary()}", flush=True)
    for key, cap in runner.graphs.items():
        print(f"[graph] key {key} replays {cap.replays}", flush=True)
    ok = all(row["exact_chunks"].split("/")[0] == row["exact_chunks"].split("/")[1] for row in rows)
    print(f"[graph] {'BIT-IDENTICAL' if ok else 'DIFFERENT'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
