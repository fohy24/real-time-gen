"""Join a run's per-chunk timing CSV with its identity CSV and summarise identity per action and over time.

  python bench/analyze_run.py <tag> [<tag> ...]          (reads bench/runs/<tag>.csv and <tag>_identity.csv)

Prints, per run: identity median/p5 overall, per action (session runs), per 30 s window (drift),
and timing for switch vs steady chunks. Stdlib only (runs on Windows or WSL).
"""

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def pct(vals, q):
    if not vals:
        return math.nan
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(v):
    return "  nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


for tag in sys.argv[1:]:
    timing = {int(r["chunk"]): r for r in csv.DictReader((RUNS / f"{tag}.csv").open())}
    ident = {int(r["chunk"]): r for r in csv.DictReader((RUNS / f"{tag}_identity.csv").open())}
    rows = []
    for c, t in sorted(timing.items()):
        i = ident.get(c)
        sim = float(i["sim"]) if i and i["sim"] not in ("", "nan") else math.nan
        rows.append({"chunk": c, "action": t.get("action") or f"p{t['prompt_idx']}", "sim": sim,
                     "lat": float(t["latency_ms"]), "switched": t["switched"] == "1",
                     "t": c * 12 / 16})
    sims = [r["sim"] for r in rows[1:] if not math.isnan(r["sim"])]  # chunk 0 holds the start image
    print(f"\n=== {tag}: {len(rows)} chunks, identity median {fmt(statistics.median(sims))} p5 {fmt(pct(sims, .05))}")

    by_action = defaultdict(list)
    for r in rows[1:]:
        if not math.isnan(r["sim"]):
            by_action[r["action"]].append(r["sim"])
    print("  per action:  " + "  ".join(f"{a}={fmt(statistics.median(v))}" for a, v in by_action.items()))

    windows = defaultdict(list)
    for r in rows[1:]:
        if not math.isnan(r["sim"]):
            windows[int(r["t"] // 30)].append(r["sim"])
    print("  per 30 s:    " + "  ".join(f"{w*30:>3}s={fmt(statistics.median(v))}" for w, v in sorted(windows.items())))

    steady = [r["lat"] for r in rows[3:] if not r["switched"]]
    sw = [r["lat"] for r in rows if r["switched"]]
    print(f"  timing:      steady p50 {statistics.median(steady):.0f} ms ({12000/statistics.median(steady):.1f} fps), "
          f"switch p50 {statistics.median(sw):.0f} ms over {len(sw)} switches" if sw and steady else "  timing: n/a")
