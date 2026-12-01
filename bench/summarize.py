"""Print a markdown table of benchmark runs (bench/runs/*.json), for pasting into bench/results.md.

Usage:  python bench/summarize.py [glob]      (default glob: p0_*.json)
"""

import glob
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
pattern = sys.argv[1] if len(sys.argv) > 1 else "p0_*.json"

cols = [
    ("tag", "Run"),
    ("pipeline", "Pipeline"),
    ("res", "Res (W×H)"),
    ("vae", "Decoder"),
    ("quant", "Precision"),
    ("gen_fps", "Gen fps"),
    ("chunk", "Chunk p50/p95 ms"),
    ("ttff", "TTFF cold/warm s"),
    ("switch_ms_median", "Switch chunk ms"),
    ("vram", "Peak VRAM GiB (torch alloc/reserved)"),
    ("smi_used_peak_mib", "GPU used peak MiB"),
]

print("| " + " | ".join(h for _, h in cols) + " |")
print("|" + "---|" * len(cols))
for p in sorted(glob.glob(str(RUNS / pattern))):
    s = json.loads(Path(p).read_text())
    s["res"] = f"{s['width']}×{s['height']}"
    s["quant"] = "FP8" if s.get("quant") == "fp8" else "BF16"
    s["chunk"] = f"{s['chunk_p50_ms']:.0f} / {s['chunk_p95_ms']:.0f}"
    s["ttff"] = f"{s['ttff_cold_s']:.2f} / {s['ttff_warm_s']:.2f}"
    s["vram"] = f"{s['torch_peak_alloc_gib']:.2f} / {s['torch_peak_reserved_gib']:.2f}"
    if s.get("aborted"):
        s["tag"] += " (aborted)"
    print("| " + " | ".join(str(s.get(k, "")) for k, _ in cols) + " |")
