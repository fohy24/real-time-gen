"""Headless end-to-end check of the Scope plugin pipeline `rtg-character`, built exactly the way Scope's
server builds plugin pipelines (schema defaults merged with load params), driven by a timeline of prompt
*sends* the way the UI drives it: Scope passes the same `prompts` list object every chunk until the next
Send, so this harness does the same. Writes bench/runs/<tag>.mp4 / .csv / _director.json.

  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/run_plugin.py \
      [--timeline file.json] [--seconds 60] [--tag name] [--hard-switch]
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

# (seconds, text sent from the UI). Exercises one-shot actions, repeat cues, stop, and persistent
# clothing / scene changes.
DEFAULT_TIMELINE = [
    (0.0, "stands relaxed and looks at the camera"),
    (3.0, "waves at the camera with her right hand and smiles"),
    (9.0, "nods twice"),
    (14.0, "keeps waving"),
    (20.0, "stop"),
    (23.0, "wearing a red leather jacket"),
    (29.0, "laughs"),
    (35.0, "in a sunny park"),
    (41.0, "claps her hands"),
    (47.0, "crosses her arms"),
    (53.0, "waves at the camera with her right hand and smiles"),
]


def smi_used_mib() -> int | None:
    """Whole-GPU memory in use (the Windows desktop included), as nvidia-smi reports it."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      text=True, timeout=10)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


class SmiPeak(threading.Thread):
    """Samples nvidia-smi once a second for the whole run, load included (the allocator keeps what it reserved,
    so short spikes stay visible to a slow sampler)."""

    def __init__(self, every: float = 1.0):
        super().__init__(daemon=True)
        self.every, self.peak, self.done = every, 0, threading.Event()

    def run(self) -> None:
        while not self.done.is_set():
            self.peak = max(self.peak, smi_used_mib() or 0)
            self.done.wait(self.every)


def gib(n: int) -> float:
    return round(n / 2**30, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--timeline", type=Path)
    ap.add_argument("--tag", default="p2g_plugin_director_s42")
    ap.add_argument("--hard-switch", action="store_true", help="always KV re-cache on prompt changes")
    ap.add_argument("--switch-mode", choices=["auto", "soft", "hard"], help="plugin switch_mode")
    ap.add_argument("--recache-frames", type=int, help="frames re-cached on a hard switch (0 = stock 12)")
    ap.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")],
                    help="denoising steps sent like the UI does (default: the plugin's own)")
    ap.add_argument("--ui", choices=["graph", "stream"], default="stream",
                    help="graph: each send is a new `prompts` list (graph editor); stream: each send after the first "
                         "is a one-chunk `transition` with target_prompts and `prompts` stays unchanged (stream page)")
    ap.add_argument("--preset", help="identity preset override")
    ap.add_argument("--no-warmup", action="store_true", help="skip the plugin's warm-up chunk at load (cold first chunk)")
    ap.add_argument("--no-smi", action="store_true", help="don't sample nvidia-smi during the run")
    ap.add_argument("--interpolation", action="store_true",
                    help="RIFE x2 on (the plugin's default in Scope; off here so runs compare with earlier ones)")
    ap.add_argument("--seed", type=int, help="base_seed (default: the plugin's, 42)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra load param, e.g. --set neutral=lively (JSON values are parsed)")
    a = ap.parse_args()

    from rtg_character.pipeline import RTGCharacterConfig, RTGCharacterPipeline

    timeline = [tuple(x) for x in json.loads(a.timeline.read_text())] if a.timeline else DEFAULT_TIMELINE
    params = {n: f.default for n, f in RTGCharacterConfig.model_fields.items() if f.default is not None}
    params.update({"height": 576, "width": 320, "vace_enabled": False, "vace_context_scale": 1})
    if a.preset:
        params["identity_preset"] = a.preset
    params["soft_switch"] = not a.hard_switch
    if a.switch_mode:
        params["switch_mode"] = a.switch_mode
    if a.recache_frames is not None:
        params["recache_frames"] = a.recache_frames
    params["warmup"] = not a.no_warmup
    params["interpolation"] = a.interpolation
    if a.seed is not None:
        params["base_seed"] = a.seed
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            params[k] = json.loads(v)
        except json.JSONDecodeError:
            params[k] = v
    smi_before = smi_used_mib()
    sampler = SmiPeak()
    if not a.no_smi:
        sampler.start()
    t0 = time.time()
    pipe = RTGCharacterPipeline(**params)
    torch.cuda.synchronize()
    mem = {"smi_before_mib": smi_before, "load_peak_alloc_gib": gib(torch.cuda.max_memory_allocated()),
           "load_peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
           "loaded_alloc_gib": gib(torch.cuda.memory_allocated()), "loaded_reserved_gib": gib(torch.cuda.memory_reserved()),
           "smi_loaded_mib": smi_used_mib(), "smi_load_peak_mib": sampler.peak}
    st5 = pipe.bank._stream
    if st5 is not None:
        mem["te_page_locked"] = f"{st5.registered}/{sum(len(v) for v in st5._pinned.values())} registered in place"
    try:
        import psutil

        mem["rss_gib"] = gib(psutil.Process().memory_info().rss)
    except Exception:
        pass
    torch.cuda.reset_peak_memory_stats()
    print(f"[plugin] loaded in {time.time() - t0:.1f}s (warm-up {pipe.warmup_s or 0:.1f}s); preset "
          f"{pipe.identity.cfg.anchor_names() or ''} acg={pipe.identity.cfg.acg} soft_switch={pipe.soft_switch}", flush=True)
    print(f"[plugin] vram after load: {mem}", flush=True)

    rows, frames, produced, i = [], [], 0, 0
    sends = list(timeline)
    prompts_obj = None
    transition_obj = None
    sent_label = ""
    target = int(a.seconds * 16)
    while produced < target:
        t_now = produced / 16
        while sends and sends[0][0] <= t_now:
            _, text = sends.pop(0)
            if a.ui == "stream" and prompts_obj is not None:
                # the stream page's prompt box: a transition; Scope's processor drops it after one chunk
                transition_obj = {"target_prompts": [{"text": text, "weight": 100.0}], "num_steps": 4,
                                  "temporal_interpolation_method": "linear"}
            else:
                prompts_obj = [{"text": text, "weight": 100.0}]  # a new object, like a graph-editor Send
            sent_label = text
        kw = {
            "input_mode": "text",
            "prompts": prompts_obj,
            "manage_cache": True,
            "vace_context_scale": 1.0,
        }
        if a.steps:
            kw["denoising_step_list"] = a.steps
        if transition_obj is not None:
            kw["transition"] = transition_obj
            transition_obj = None
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = pipe(**kw)["video"]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        n = out.shape[0] // (2 if pipe.interp is not None else 1)  # generated frames (RIFE doubles what's delivered)
        produced += n
        if i > 4 * target // 12:  # safety net: never run away
            raise RuntimeError(f"no progress: {produced} frames after {i} chunks")
        tr = pipe.trace[-1]
        frames.append((out.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())
        rows.append({"chunk": i, "frames": n, "latency_ms": round(dt * 1000, 1), "fps": round(n / dt, 2),
                     "t_s": round(t_now, 2), "sent": sent_label, "phase": tr["phase"], "soft": int(tr["soft"]),
                     "transition": tr.get("transition", ""),
                     "action": tr["phase"] if tr["phase"] != "neutral" else "idle",
                     "switched": int(i > 0 and tr["prompt"] != pipe.trace[-2]["prompt"]),
                     "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 3)})
        if rows[-1]["switched"] or i < 2:
            print(f"[plugin] chunk {i:3d} t={t_now:5.1f}s {dt * 1000:5.0f} ms  {tr['phase']:7s} soft={tr['soft']}  "
                  f"sent={sent_label!r}", flush=True)
        i += 1

    out_dir = PROJECT / "bench" / "runs"
    with (out_dir / f"{a.tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"{a.tag}_director.json").write_text(json.dumps({"log": pipe.director.log, "trace": pipe.trace}, indent=1))
    import imageio.v2 as imageio

    out_fps = 32 if pipe.interp is not None else 16
    with imageio.get_writer(str(out_dir / f"{a.tag}.mp4"), fps=out_fps, codec="libx264", quality=8, macro_block_size=16) as w:
        for chunk in frames:
            for fr in chunk:
                w.append_data(fr)
    print(f"[plugin] director received {len(pipe.director.log)} commands of {len(timeline)} sends ({a.ui} UI): "
          + "; ".join(f"{e['chunk']}:{e['kind']}" for e in pipe.director.log), flush=True)
    steady = [r["latency_ms"] for r in rows[3:] if not r["switched"]]
    sw = [r["latency_ms"] for r in rows[1:] if r["switched"]]
    soft = [r["latency_ms"] for r in rows[1:] if r["switched"] and r["soft"]]
    hard = [r["latency_ms"] for r in rows[1:] if r["switched"] and not r["soft"]]
    print(f"[plugin] {len(rows)} chunks; steady median {np.median(steady):.0f} ms ({12000 / np.median(steady):.1f} fps); "
          f"switch chunks: hard {np.median(hard) if hard else float('nan'):.0f} ms (n={len(hard)}), "
          f"soft {np.median(soft) if soft else float('nan'):.0f} ms (n={len(soft)}); "
          f"encoder swaps {pipe.bank.swaps}, streamed encodes {pipe.bank.encodes} "
          f"(median {np.median(pipe.bank.encode_s) if pipe.bank.encode_s else float('nan'):.2f} s); "
          f"peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    sampler.done.set()
    mem.update({"stream_peak_alloc_gib": gib(torch.cuda.max_memory_allocated()),
                "stream_peak_reserved_gib": gib(torch.cuda.max_memory_reserved()),
                "end_reserved_gib": gib(torch.cuda.memory_reserved()), "smi_run_peak_mib": sampler.peak})
    mem["smi_peak_minus_before_mib"] = (sampler.peak - smi_before) if (smi_before and sampler.peak) else None
    mem["first_chunk_ms"] = rows[0]["latency_ms"]
    mem["warmup_s"] = round(pipe.warmup_s, 2) if pipe.warmup_s else None
    frames_after_first = sum(r["frames"] for r in rows[1:])
    mem["avg_fps_after_first"] = round(frames_after_first / (sum(r["latency_ms"] for r in rows[1:]) / 1000), 2)
    (out_dir / f"{a.tag}_vram.json").write_text(json.dumps(mem, indent=1))
    print(f"[plugin] vram: {mem}", flush=True)


if __name__ == "__main__":
    main()
