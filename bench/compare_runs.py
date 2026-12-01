"""Phase 2 comparison table: speed, identity over time and motion, one row per run (markdown).

  python bench/compare_runs.py <tag> [<tag> ...]
  python bench/compare_runs.py --group <tag-with-{seed}> --seeds 42,43,44 ...   (mean over seeds)

Reads bench/runs/<tag>.json/.csv (bench), <tag>_identity.csv (identity_batch.sh), <tag>_motion.csv
(motion.py) and, if present, <tag>_dva.csv (identity layer trace). Stdlib only.

Columns:
  steady fps   12 frames / median latency of non-switch chunks;  avg fps = including switch chunks
  ID med/p5    ArcFace vs characters/<id>/source.png over all chunks; 0-30 .. 90-120 = medians per 30 s
  pose dev     median z-normalised body difference from frame 0 (~0.33 = frozen, 0.46-0.58 = acting)
  resp         motion during actions / motion during idle (~1.0 = frozen, stock 1.2-1.3)
  G            mean DVA subject gain (1 = off)
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def rd(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open())) if p.exists() else []


def f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def med(v) -> float:
    v = [x for x in v if not math.isnan(x)]
    return statistics.median(v) if v else math.nan


def pct(v, q) -> float:
    v = sorted(x for x in v if not math.isnan(x))
    if not v:
        return math.nan
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] if lo == hi else v[lo] + (v[hi] - v[lo]) * (k - lo)


def metrics(tag: str) -> dict | None:
    js = RUNS / f"{tag}.json"
    if not js.exists():
        return None
    s = json.loads(js.read_text())
    timing = {int(r["chunk"]): r for r in rd(RUNS / f"{tag}.csv")}
    ident = rd(RUNS / f"{tag}_identity.csv")
    motion = rd(RUNS / f"{tag}_motion.csv")
    dva = rd(RUNS / f"{tag}_dva.csv")
    sims = [f(r["sim"]) for r in ident]
    win = defaultdict(list)
    for r in ident:
        win[int(f(r["t_s"]) // 30)].append(f(r["sim"]))
    by_action = defaultdict(list)
    for r in motion[1:]:
        a = timing.get(int(r["chunk"]), {}).get("action") or "all"
        by_action[a].append(f(r["motion"]))
    idle = by_action.get("idle")
    acts = [m for a, v in by_action.items() if a != "idle" for m in v]
    resp = med(acts) / med(idle) if idle and acts else math.nan
    out = {
        "tag": tag,
        "steady_fps": 12000 / s["chunk_p50_ms"] if s.get("chunk_p50_ms") else math.nan,
        "avg_fps": s.get("gen_fps", math.nan),
        "id_med": med(sims),
        "id_p5": pct(sims, 0.05),
        "pose_dev": med([f(r["pose_dev"]) for r in motion[1:]]),
        "resp": resp,
        "G": med([f(r.get("dva_G")) for r in dva]) if dva else math.nan,
        "peak_gib": s.get("torch_peak_alloc_gib", math.nan),
    }
    for w in range(4):
        out[f"w{w}"] = med(win.get(w, []))
    return out


COLS = [("steady_fps", "steady fps", 1), ("avg_fps", "avg fps", 1), ("id_med", "ID med", 3), ("id_p5", "p5", 3),
        ("w0", "0-30 s", 2), ("w1", "30-60", 2), ("w2", "60-90", 2), ("w3", "90-120", 2),
        ("pose_dev", "pose dev", 3), ("resp", "resp", 2), ("G", "G", 2), ("peak_gib", "peak GiB", 2)]


def fmt(v, nd) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def main() -> None:
    args = sys.argv[1:]
    seeds = None
    if "--seeds" in args:
        i = args.index("--seeds")
        seeds = args[i + 1].split(",")
        del args[i : i + 2]
    group = "--group" in args
    if group:
        args.remove("--group")
    print("| run | " + " | ".join(h for _, h, _ in COLS) + " |")
    print("|---|" + "---|" * len(COLS))
    for tag in args:
        if group and seeds:
            ms = [m for m in (metrics(tag.replace("{seed}", s)) for s in seeds) if m]
            if not ms:
                continue
            row = {k: statistics.mean([m[k] for m in ms if not math.isnan(m[k])] or [math.nan]) for k, _, _ in COLS}
            name = f"{tag.replace('_s{seed}', '').replace('{seed}', '*')} (n={len(ms)})"
        else:
            row = metrics(tag)
            if row is None:
                continue
            name = tag
        print(f"| {name} | " + " | ".join(fmt(row[k], nd) for k, _, nd in COLS) + " |")


if __name__ == "__main__":
    main()
