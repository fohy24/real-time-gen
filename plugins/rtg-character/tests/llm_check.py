"""LLM director check (no GPU): start the worker the plugin uses, rewrite free-text commands, report latency and the
captions, and what the director does with each (wants_rewrite: free-text actions only).

  cd ~/src/scope && uv run --no-sync python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/llm_check.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

from rtg_character.director import CharacterText, Director, apply_overrides, to_caption  # noqa: E402
from rtg_character.llm import LLMDirector, valid_caption  # noqa: E402

COMMANDS = [
    "do a little dance", "look surprised", "you're freezing", "act like you just won the lottery", "yawn",
    "give a thumbs up", "look confused", "fix your hair", "check your watch", "pretend to take a photo of me",
    "rub your eyes like you're tired", "make a heart with your hands", "salute", "look at your phone and laugh",
    # not rewritten (library, clothing, scene, stop): the director handles these itself
    "wave", "wearing a red leather jacket", "in a sunny park", "stop",
]


def main() -> int:
    char = (PROJECT / "characters" / "mara" / "char.txt").read_text()
    scene = (PROJECT / "characters" / "mara" / "scene.txt").read_text()
    d = Director(CharacterText.from_package(char, scene), library=True, release=True, actions=apply_overrides(None))
    t0 = time.perf_counter()
    llm = LLMDirector(d.pron, threads=4)
    while not llm.ready and time.perf_counter() - t0 < 120:
        time.sleep(0.05)
    print(f"[llm] ready in {time.perf_counter() - t0:.1f} s (load + warm-up)", flush=True)
    ms, ok = [], 0
    for text in COMMANDS:
        if not d.wants_rewrite(text):
            print(f"[llm] {text!r:45} -> (director: not a free-text action)")
            continue
        t1 = time.perf_counter()
        rid = llm.request(text)
        cap = None
        while cap is None and time.perf_counter() - t1 < 15:
            cap = llm.result(rid, text)
            time.sleep(0.005)
        dt = (time.perf_counter() - t1) * 1000
        ms.append(dt)
        ok += bool(cap)
        print(f"[llm] {text!r:45} {dt:6.0f} ms  {cap!r}", flush=True)
        print(f"[llm] {'':45} rules: {to_caption(text, d.pron)!r}", flush=True)
    if ms:
        print(f"[llm] {ok}/{len(ms)} usable; latency median {statistics.median(ms):.0f} ms, max {max(ms):.0f} ms")
    llm.close()
    assert valid_caption("waves at the camera with her right hand raised to shoulder height and smiles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
