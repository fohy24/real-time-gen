"""LLM director worker (runs in its own venv, ~/src/rtg-llm/.venv, with llama-cpp-python on the CPU).

Protocol: JSON lines. In: {"id": n, "text": "<command>"}. Out: {"ready": true} once loaded and warmed up, then
{"id": n, "caption": "<phrase>", "ms": ...} per request. The system prompt and the examples are a fixed prefix, so
llama.cpp keeps their KV cache between calls and only the new command is processed.

  ~/src/rtg-llm/.venv/bin/python llm_worker.py --model ~/models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf --pron her
"""

from __future__ import annotations

import argparse
import json
import sys
import time

SYSTEM = (
    "You turn a short instruction for a person in a video into a caption describing what the person does. The video "
    "is a waist-up shot of one person standing and facing the camera. Answer with one present-tense phrase in the "
    "third person that starts with a verb, 6 to 22 words, using '{p}' as the possessive pronoun. Describe only "
    "visible movement of the face, head, arms and hands. Never mention the camera framing, clothing, the background, "
    "names, speech or sound. Output only the phrase."
)
# (command, caption) pairs: library captions measured to work (director.LIBRARY) plus free-text examples
EXAMPLES = [
    ("wave", "waves at the camera with {p} right hand raised to shoulder height and smiles"),
    ("cross your arms", "crosses {p} arms over {p} chest and raises one eyebrow"),
    ("look surprised", "looks surprised, eyebrows raised high and mouth falling open, leaning back slightly"),
    ("do a little dance", "dances happily on the spot, swaying {p} shoulders and moving {p} arms to a rhythm"),
    ("you're cold", "hugs {p} arms around {p} body and shivers, shoulders hunched up as if cold"),
    ("think about it", "rests {p} chin on {p} hand and looks up to the side thoughtfully"),
    ("blow a kiss", "kisses {p} fingertips and blows a kiss towards the camera, smiling"),
]


def build_messages(pron: str, text: str) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM.format(p=pron)}]
    for cmd, cap in EXAMPLES:
        msgs.append({"role": "user", "content": cmd})
        msgs.append({"role": "assistant", "content": cap.format(p=pron)})
    msgs.append({"role": "user", "content": text})
    return msgs


def clean(out: str) -> str:
    s = out.strip().splitlines()[0] if out.strip() else ""
    s = s.strip().strip('"').strip("'").strip()
    return s.rstrip(".").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pron", default="their")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    a = ap.parse_args()
    from llama_cpp import Llama

    llm = Llama(model_path=a.model, n_ctx=a.ctx, n_threads=a.threads, n_threads_batch=a.threads, verbose=False)

    def rewrite(text: str) -> str:
        r = llm.create_chat_completion(messages=build_messages(a.pron, text), temperature=0.0, top_p=1.0,
                                       max_tokens=48, stop=["\n"])
        return clean(r["choices"][0]["message"]["content"])

    rewrite("nod")  # warm-up: evaluates and caches the fixed prefix
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        t0 = time.perf_counter()
        try:
            cap = rewrite(str(msg.get("text", ""))[:300])
            err = None
        except Exception as e:  # keep serving
            cap, err = "", f"{type(e).__name__}: {e}"
        print(json.dumps({"id": msg.get("id"), "caption": cap, "ms": round((time.perf_counter() - t0) * 1000, 1),
                          "error": err}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
