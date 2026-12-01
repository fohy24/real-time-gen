"""Phase 3 profile of the plugin pipeline: time per pipeline block (steady vs prompt-switch chunks), and GPU
busy vs wall time for one steady chunk (torch.profiler). Block timings sync around each block, so their sum
is a little above the free-running chunk time.

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/profile_chunk.py
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))


class Timed:
    def __init__(self, name, blk, acc):
        self.name, self.blk, self.acc = name, blk, acc
        self.enabled = False

    def __call__(self, components, state):
        if not self.enabled:
            return self.blk(components, state)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = self.blk(components, state)
        torch.cuda.synchronize()
        self.acc[self.name].append(time.perf_counter() - t0)
        return r

    def __getattr__(self, n):
        return getattr(self.blk, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None)
    a = ap.parse_args()
    from rtg_character.pipeline import RTGCharacterConfig, RTGCharacterPipeline

    params = {n: f.default for n, f in RTGCharacterConfig.model_fields.items() if f.default is not None}
    params.update({"height": 576, "width": 320})
    if a.preset:
        params["identity_preset"] = a.preset
    pipe = RTGCharacterPipeline(**params)
    steady_acc: dict[str, list[float]] = defaultdict(list)
    switch_acc: dict[str, list[float]] = defaultdict(list)
    wrappers = {}
    for name, blk in list(pipe.blocks.sub_blocks.items()):
        w = Timed(name, blk, steady_acc)
        pipe.blocks.sub_blocks[name] = w
        wrappers[name] = w

    def call(prompts_obj, transition=None):
        kw = {"input_mode": "text", "prompts": prompts_obj, "manage_cache": True}
        if transition:
            kw["transition"] = transition
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pipe(**kw)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    base = [{"text": "stands relaxed and looks at the camera", "weight": 100.0}]
    for _ in range(8):  # warm-up (compile/autotune, ACG ramp)
        call(base)
    for w in wrappers.values():
        w.enabled = True
    steady = [call(base) for _ in range(10)]
    # prompt switches: send a new action every 2nd chunk (hard switch = KV re-cache)
    switch = []
    for i, act in enumerate(["waves at the camera", "nods slowly", "claps her hands", "laughs"]):
        for w in wrappers.values():
            w.acc = switch_acc
        switch.append(call(base, {"target_prompts": [{"text": act, "weight": 100.0}], "num_steps": 4}))
        for w in wrappers.values():
            w.acc = steady_acc
        call(base)
    for w in wrappers.values():
        w.enabled = False

    print(f"[prof] steady chunk {1000 * statistics.median(steady):.0f} ms, switch chunk "
          f"{1000 * statistics.median(switch):.0f} ms (with per-block syncs)", flush=True)
    print(f"[prof] {'block':36s} {'steady ms':>9s} {'switch ms':>9s}")
    for name in pipe.blocks.sub_blocks:
        s = steady_acc.get(name)
        w = switch_acc.get(name)
        print(f"[prof] {name:36s} {1000 * statistics.median(s) if s else 0:9.1f} {1000 * statistics.median(w) if w else 0:9.1f}")

    # GPU busy vs wall for one steady chunk, free-running (no per-block syncs). The profiler slows the CPU side,
    # so the wall time comes from unprofiled chunks and the kernel time (merged intervals) from a profiled one.
    from torch.profiler import ProfilerActivity, profile

    free = [call(base) for _ in range(6)]
    wall_free = statistics.median(free)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pipe(input_mode="text", prompts=base, manage_cache=True)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    events = [e for e in prof.events() if e.device_type.name == "CUDA"]
    busy = sum(e.device_time for e in events) / 1e6  # us -> s (kernel + memcpy time; overlaps not merged)
    spans = sorted((e.time_range.start, e.time_range.end) for e in events)
    merged, cur = 0.0, None
    for s0, s1 in spans:
        if cur is None or s0 > cur[1]:
            if cur is not None:
                merged += cur[1] - cur[0]
            cur = [s0, s1]
        else:
            cur[1] = max(cur[1], s1)
    if cur is not None:
        merged += cur[1] - cur[0]
    merged /= 1e6
    attn = defaultdict(float)
    for e in events:
        n = e.name.lower()
        k = ("sage" if ("qk_int" in n or "sage" in n or "quant" in n) else
             "flash" if "flash" in n else None)
        if k:
            attn[k] += e.device_time / 1e6
    print(f"[prof] free-running steady chunk {1000 * wall_free:.0f} ms (unprofiled median); profiled {1000 * wall:.0f} ms; "
          f"GPU busy {1000 * merged:.0f} ms merged ({100 * merged / wall_free:.0f}% of the unprofiled wall), "
          f"kernel sum {1000 * busy:.0f} ms; {len(events)} GPU ops; attention kernels: "
          + ", ".join(f"{k} {1000 * v:.0f} ms" for k, v in attn.items()), flush=True)
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=18)
    for line in table.splitlines():
        print("[top] " + line[:200])
    syncs = [e for e in prof.events() if e.name in ("aten::item", "aten::_local_scalar_dense")]
    print(f"[prof] .item()/scalar reads per chunk: {len(syncs)}", flush=True)


if __name__ == "__main__":
    main()
