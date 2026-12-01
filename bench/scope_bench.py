"""Headless chunk-loop benchmark for Scope's autoregressive pipelines.

Builds the pipeline through Scope's own PipelineManager (same model paths, VACE, quantization and
VAE handling as the app), then calls it chunk by chunk with a scripted prompt sequence, timing
every chunk. Writes a per-chunk CSV, a JSON summary and the generated video.

Run inside Scope's environment (WSL):
  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/bench/scope_bench.py \
      --pipeline longlive --width 576 --height 320 --vae lighttae --seconds 60 --tag ll_576x320

Metrics (see bench/results.md):
  gen_fps       frames / wall time over steady-state chunks (first `--warmup` chunks excluded)
  chunk p50/p95 per-chunk latency in ms over steady-state chunks, prompt-switch chunks excluded
  ttff_cold_s   latency of the very first chunk after load (includes kernel autotune etc.)
  ttff_warm_s   latency of the first chunk after a cache reset on the already-warm pipeline
  switch_ms     median latency of chunks on which the prompt changed (includes encode + re-cache)
  peak VRAM     torch max_memory_allocated / reserved, plus nvidia-smi used (whole GPU)
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

from rtg_character.embedding_bank import (  # noqa: E402
    EmbeddingBankEncoder,
    install_embedding_bank,
    text_encoder_on_cpu,
)

# A neutral test character (no LoRA, no reference image) for the text-to-video baseline.
CHAR = (
    "A realistic video of a woman in her late 20s with shoulder-length wavy auburn hair, freckles, "
    "green eyes, wearing a mustard-yellow knit sweater and small gold hoop earrings"
)
SCENE = "in a bright minimal studio with a plain light-grey wall, medium shot, static camera, soft daylight"
ACTIONS = [
    "stands relaxed and looks at the camera with a calm expression, breathing gently",
    "waves at the camera with her right hand and smiles",
    "laughs and tilts her head back slightly",
    "turns her head to look to her left, then back at the camera",
    "nods slowly in agreement",
    "crosses her arms and raises one eyebrow",
]


def default_prompts() -> list[str]:
    return [f"{CHAR}, {a}, {SCENE}." for a in ACTIONS]


def mem_snapshot(label: str) -> dict:
    torch.cuda.synchronize()
    snap = {
        "stage": label,
        "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
        "smi_used_mib": nvidia_smi_used_mib(),
    }
    print(f"[mem] {snap}", flush=True)
    return snap


def nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values), q * 100))


def build_pipeline(args):
    from scope.core.pipelines.enums import Quantization
    from scope.server.pipeline_manager import PipelineManager

    load_params = {
        "height": args.height,
        "width": args.width,
        "vae_type": args.vae,
        "base_seed": args.seed,
        "vace_enabled": bool(args.first_frame) or args.vace,
    }
    if args.quant == "fp8":
        load_params["quantization"] = Quantization.FP8_E4M3FN
    if args.lora:
        load_params["loras"] = [{"path": args.lora, "scale": args.lora_scale}]
    t0 = time.time()
    pipe = PipelineManager()._load_pipeline_implementation(args.pipeline, load_params)
    torch.cuda.synchronize()
    return pipe, time.time() - t0, load_params


def to_uint8(video: torch.Tensor) -> np.ndarray:
    # video: T H W C float in [0, 1]
    return (video.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def write_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=16) as w:
        for chunk in frames:
            for f in chunk:
                w.append_data(f)


def first_frame_kwargs(path: str | None) -> dict:
    """VACE extension ("I2V"): Scope loads the image itself from a *path* and makes it frame 0."""
    if not path:
        return {}
    return {"first_frame_image": str(Path(path).resolve()), "extension_mode": "firstframe"}


def character_prompts(char_id: str, actions: list[str] | None = None) -> tuple[list[str], Path]:
    """Prompts and start frame from a character package made by tools/onboard_character.py."""
    root = PROJECT / "characters" / char_id
    char = (root / "char.txt").read_text().strip()
    scene = (root / "scene.txt").read_text().strip()
    return [f"{char}, {a}, {scene}." for a in (actions or ACTIONS)], root / "ref_320x576.png"


def load_session(path: str, frames_per_chunk: int = 12, fps: int = 16) -> tuple[list[str], list[str], list[int], bool]:
    """Session JSON -> (action texts, step names, chunks per step, loop)."""
    s = json.loads(Path(path).read_text())
    texts = [st["action"] for st in s["steps"]]
    names = [st["name"] for st in s["steps"]]
    chunks = [max(1, round(st["seconds"] * fps / frames_per_chunk)) for st in s["steps"]]
    return texts, names, chunks, bool(s.get("loop", True))


def build_identity(args, pipe, bank, prompts):
    """Phase 2 identity layer (plugins/rtg-character/src/rtg_character/identity.py), or None."""
    if not (args.id_preset or args.id_set):
        return None
    from rtg_character.identity import IdentityConfig, IdentityLayer

    cfg = IdentityConfig.build(args.id_preset, args.id_set)
    char_root = PROJECT / "characters" / args.character if args.character else None
    monitor = None
    if cfg.enabled and (cfg.dva or args.drift_log):
        from rtg_character.drift import ArcFaceDriftMonitor

        ref = char_root / "ref_face.npy"
        monitor = ArcFaceDriftMonitor(ref, log_path=PROJECT / "bench" / "runs" / f"{args.tag}_drift.log")
        ok = monitor.wait_ready()
        print(f"[bench] drift monitor ready={ok}", flush=True)
    if bank is None:
        raise SystemExit("--id-preset needs --te-mode bank (prompt embeddings for the anchor prefill)")
    t0 = time.time()
    ident = IdentityLayer(pipe, cfg, char_root, bank.embeds(prompts[0]), args.width, args.height, monitor)
    torch.cuda.synchronize()
    print(f"[bench] identity layer {args.id_preset} {args.id_set or ''} in {time.time() - t0:.1f}s: "
          f"{json.dumps(ident.summary()['anchors'])} anchor_mib={ident.summary()['anchor_mib']}", flush=True)
    return ident


def run(args) -> dict:
    prompts = default_prompts()
    step_names: list[str] | None = None
    schedule: list[int] | None = None  # chunk index -> step index, built from --session
    session_actions = None
    if args.session:
        session_actions, step_names, step_chunks, _ = load_session(args.session)
        prompts = [f"{CHAR}, {a}, {SCENE}." for a in session_actions]
        schedule = [i for i, n in enumerate(step_chunks) for _ in range(n)]
    if args.character:
        prompts, ref = character_prompts(args.character, session_actions)
        if not args.text_only and not args.first_frame:
            args.first_frame = str(ref)
    if args.prompts:
        prompts = [line.strip() for line in Path(args.prompts).read_text().splitlines() if line.strip()]

    smi_before = nvidia_smi_used_mib()
    torch.cuda.reset_peak_memory_stats()
    if args.te_mode == "bank":  # the bank streams the encoder; never load it onto the GPU (Phase 3)
        with text_encoder_on_cpu():
            pipe, load_s, load_params = build_pipeline(args)
    else:
        pipe, load_s, load_params = build_pipeline(args)
    if args.merge_builtin_lora:
        gen = pipe.components.generator
        if hasattr(gen.model, "merge_and_unload"):
            t0 = time.time()
            gen.model = gen.model.merge_and_unload()
            torch.cuda.empty_cache()
            print(f"[bench] merged built-in LoRA into base weights in {time.time() - t0:.1f}s", flush=True)
        else:
            print("[bench] no PEFT-wrapped generator; nothing to merge", flush=True)
    mem = [mem_snapshot("loaded")]
    print(f"[bench] loaded {args.pipeline} in {load_s:.1f}s  load_params={load_params}", flush=True)
    bank = None
    if args.te_mode == "bank":
        bank = install_embedding_bank(pipe, prompts)
        mem.append(mem_snapshot("text_encoder_parked"))
    ident = build_identity(args, pipe, bank, prompts)
    if ident is not None:
        mem.append(mem_snapshot("identity_installed"))
    torch.cuda.reset_peak_memory_stats()
    smi_loaded = nvidia_smi_used_mib()

    rows: list[dict] = []
    id_rows: list[dict] = []
    frames_out: list[np.ndarray] = []
    target_frames = int(args.seconds * args.content_fps)
    produced = 0
    chunk_idx = 0
    prompt_idx = 0
    smi_peak = smi_loaded or 0

    while produced < target_frames:
        if schedule is not None:
            new_idx = schedule[chunk_idx % len(schedule)]
            switched = chunk_idx > 0 and new_idx != prompt_idx
            prompt_idx = new_idx
        elif chunk_idx > 0 and args.switch_every > 0 and chunk_idx % args.switch_every == 0:
            prompt_idx = (prompt_idx + 1) % len(prompts)
            switched = True
        else:
            switched = False
        kwargs = {"prompts": [{"text": prompts[prompt_idx], "weight": 100}], "init_cache": chunk_idx == 0}
        if args.steps:
            kwargs["denoising_step_list"] = args.steps
        if chunk_idx == 0:
            kwargs.update(first_frame_kwargs(args.first_frame))
        if args.r2v_every and chunk_idx % args.r2v_every == 0:
            # VACE reference-to-video: condition this chunk on the reference image (not shown in output).
            kwargs["vace_ref_images"] = [str(Path(args.r2v or args.first_frame).resolve())]

        if chunk_idx == 0 and ident is not None:
            ident.on_reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = pipe(**kwargs)["video"]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if ident is not None:
            id_rows.append(ident.after_chunk(out))

        n = out.shape[0]
        produced += n
        frames_out.append(to_uint8(out))
        if chunk_idx % 8 == 0:
            smi_peak = max(smi_peak, nvidia_smi_used_mib() or 0)
        rows.append(
            {
                "chunk": chunk_idx,
                "frames": n,
                "latency_ms": round(dt * 1000, 2),
                "fps": round(n / dt, 2),
                "prompt_idx": prompt_idx,
                "action": step_names[prompt_idx] if step_names else "",
                "switched": int(switched),
                "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
            }
        )
        if chunk_idx < 3 or chunk_idx % 20 == 0:
            print(f"[bench] chunk {chunk_idx}: {n} frames in {dt*1000:.0f} ms ({n/dt:.1f} fps)", flush=True)
        if chunk_idx == 0:
            mem.append(mem_snapshot("after_first_chunk"))
        if args.max_chunk_s and chunk_idx >= 1 and dt > args.max_chunk_s:
            print(f"[bench] ABORT: chunk took {dt:.1f}s > --max-chunk-s (likely VRAM oversubscription)", flush=True)
            aborted = True
            break
        chunk_idx += 1
    else:
        aborted = False

    # Warm time-to-first-frame: reset the cache on the already-warm pipeline.
    ttff_warm = float("nan")
    if not aborted:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        warm_kwargs = {"prompts": [{"text": prompts[0], "weight": 100}], "init_cache": True}
        warm_kwargs.update(first_frame_kwargs(args.first_frame))
        pipe(**warm_kwargs)
        torch.cuda.synchronize()
        ttff_warm = time.perf_counter() - t0

    warm = args.warmup if len(rows) > args.warmup else 0
    steady_all = rows[warm:]
    steady = [r for r in steady_all if not r["switched"]] or steady_all
    switch_rows = [r for r in rows if r["switched"]]
    summary = {
        "tag": args.tag,
        "aborted": aborted,
        "pipeline": args.pipeline,
        "width": args.width,
        "height": args.height,
        "vae": args.vae,
        "quant": args.quant,
        "steps": args.steps or "default",
        "vace": load_params["vace_enabled"],
        "first_frame": args.first_frame,
        "character": args.character,
        "session": Path(args.session).stem if args.session else None,
        "r2v_every": args.r2v_every,
        "seed": args.seed,
        "lora": args.lora,
        "merge_builtin_lora": args.merge_builtin_lora,
        "chunks": len(rows),
        "frames": produced,
        "frames_per_chunk": rows[1]["frames"] if len(rows) > 1 else rows[0]["frames"],
        "gen_fps": round(sum(r["frames"] for r in steady_all) / (sum(r["latency_ms"] for r in steady_all) / 1000), 2),
        "chunk_p50_ms": round(pct([r["latency_ms"] for r in steady], 0.5), 1),
        "chunk_p95_ms": round(pct([r["latency_ms"] for r in steady], 0.95), 1),
        "ttff_cold_s": round(rows[0]["latency_ms"] / 1000, 3),
        "ttff_warm_s": round(ttff_warm, 3),
        "switch_ms_median": round(statistics.median([r["latency_ms"] for r in switch_rows]), 1) if switch_rows else None,
        "load_s": round(load_s, 1),
        "torch_peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "torch_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "smi_used_before_mib": smi_before,
        "smi_used_loaded_mib": smi_loaded,
        "smi_used_peak_mib": smi_peak,
        "te_mode": args.te_mode,
        "te_swaps": bank.swaps if bank else None,
        "te_swap_s_median": round(statistics.median(bank.swap_s), 3) if bank and bank.swap_s else None,
        "mem_stages": mem,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "id_preset": args.id_preset,
        "id_set": args.id_set,
    }
    if ident is not None:
        summary["identity"] = ident.summary()
        Gs = [r["dva_G"] for r in id_rows if r.get("dva_G") is not None]
        summary["dva_G_mean"] = round(float(np.mean(Gs)), 3) if Gs else None
        summary["dva_G_max"] = round(float(np.max(Gs)), 3) if Gs else None
        if ident.drift.monitor is not None:
            summary["drift_monitor"] = ident.drift.monitor.stats()
        ident.close()

    out_dir = PROJECT / "bench" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{args.tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if id_rows:
        keys = sorted({k for r in id_rows for k in r}, key=lambda k: (k != "chunk", k))
        with (out_dir / f"{args.tag}_dva.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(id_rows)
    (out_dir / f"{args.tag}.json").write_text(json.dumps(summary, indent=2))
    if not args.no_video:
        write_video(frames_out, out_dir / f"{args.tag}.mp4", fps=args.content_fps)
    print("[bench] summary " + json.dumps(summary), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", default="longlive", choices=["longlive", "memflow", "reward-forcing"])
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--vae", default="wan", choices=["wan", "lightvae", "tae", "lighttae"])
    ap.add_argument("--quant", default="none", choices=["none", "fp8"])
    ap.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")], help="e.g. 1000,750,500,250")
    ap.add_argument("--seconds", type=float, default=60.0, help="content seconds to generate")
    ap.add_argument("--content-fps", type=int, default=16)
    ap.add_argument("--switch-every", type=int, default=6, help="chunks between prompt switches (0 = never)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--prompts", help="text file, one prompt per line (default: built-in character set)")
    ap.add_argument("--session", help="session JSON (e.g. bench/session_v1.json): actions + durations, "
                    "overrides --switch-every")
    ap.add_argument("--first-frame", help="start image for VACE extension (I2V) mode")
    ap.add_argument("--character", help="character package id under characters/: prompts from char.txt/scene.txt, "
                    "start frame from ref_320x576.png")
    ap.add_argument("--text-only", action="store_true", help="with --character: use its text but no start image")
    ap.add_argument("--r2v-every", type=int, default=0,
                    help="send the reference image as VACE R2V conditioning every N chunks (0 = never, 1 = every chunk)")
    ap.add_argument("--r2v", help="reference image for --r2v-every (default: the start frame)")
    ap.add_argument("--vace", action="store_true", help="load VACE even without a first frame")
    ap.add_argument("--lora", help="path to a Wan2.1-T2V-1.3B LoRA (.safetensors)")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge-builtin-lora", action="store_true",
                    help="merge the pipeline's own PEFT LoRA (LongLive/MemFlow rank-256) into the base weights")
    ap.add_argument("--te-mode", default="bank", choices=["bank", "resident"],
                    help="bank: precompute prompt embeddings, park the text encoder in CPU RAM")
    ap.add_argument("--id-preset", help="Phase 2 identity layer preset (rtg_character.identity.PRESETS), "
                    "e.g. sink_follow, anchor1_follow, anchor1_dva_acg")
    ap.add_argument("--id-set", action="append", default=[], metavar="KEY=VALUE",
                    help="identity option override (repeatable), e.g. --id-set dva_alpha=10")
    ap.add_argument("--drift-log", action="store_true",
                    help="run the ArcFace drift monitor even without DVA (logs online similarity)")
    ap.add_argument("--max-chunk-s", type=float, default=10.0, help="abort if a chunk exceeds this (0 = never)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    sys.exit(main())
