"""Head-motion prompt following per session step: how far does the head actually turn?

  python bench/head_turn.py <tag> [<tag> ...]

Joins <tag>.csv (bench: chunk -> action) with <tag>_identity.csv (per chunk: mean yaw of the scored frames,
from insightface landmark_3d_68; NaN when no face was found). A step's window includes the 2 chunks after it,
because the response lags the prompt switch. Stdlib only.
"""

from __future__ import annotations

import csv
import math
import statistics
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def main() -> None:
    for tag in sys.argv[1:]:
        timing = list(csv.DictReader((RUNS / f"{tag}.csv").open()))
        ident = {int(r["chunk"]): r for r in csv.DictReader((RUNS / f"{tag}_identity.csv").open())}
        segs = []
        for i, r in enumerate(timing):
            a = r["action"]
            if segs and segs[-1][0] == a and segs[-1][2] == i - 1:
                segs[-1][2] = i
            else:
                segs.append([a, i, i])
        print(f"=== {tag}")
        print(f"  {'step':20s} {'max|yaw|':>8s} {'med yaw':>8s} {'no-face':>7s}  ID med")
        idle_max = []
        for a, c0, c1 in segs:
            win = range(c0, min(c1 + 3, len(timing)))
            yaws = [f(ident[c]["yaw"]) for c in win if c in ident]
            sims = [f(ident[c]["sim"]) for c in win if c in ident]
            valid = [y for y in yaws if not math.isnan(y)]
            nf = sum(1 for y in yaws if math.isnan(y))
            mx = max((abs(y) for y in valid), default=math.nan)
            md = statistics.median(valid) if valid else math.nan
            sm = statistics.median([s for s in sims if not math.isnan(s)]) if any(not math.isnan(s) for s in sims) else math.nan
            if a == "idle":
                idle_max.append(mx)
                continue
            print(f"  {a:20s} {mx:8.1f} {md:8.1f} {nf:7d}  {sm:.3f}")
        if idle_max:
            print(f"  {'idle (max of steps)':20s} {max(x for x in idle_max if not math.isnan(x)):8.1f}")


if __name__ == "__main__":
    main()
