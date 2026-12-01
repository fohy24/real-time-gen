"""LLM director: free-text commands the action library doesn't cover ("do a little dance", "look surprised") are
rewritten into captions the model follows, by a small local LLM on the CPU (Qwen2.5-1.5B-Instruct Q4_K_M via
llama-cpp-python).

llama-cpp-python lives in its own venv (~/src/rtg-llm/.venv, scripts/wsl/10_llm_env.sh), not in Scope's pinned
environment, so the model runs in a sidecar process (`llm_worker.py`), like the ArcFace drift monitor. Requests never
block the stream: the pipeline keeps playing what's on until the caption arrives (or `llm_timeout_s` passes, then the
rule-based caption is used). Captions are cached per character (characters/<id>/llm_captions.json), so a repeated
command starts at once.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger("rtg_character.llm")
DEFAULT_PYTHON = os.environ.get("RTG_LLM_PYTHON", str(Path.home() / "src" / "rtg-llm" / ".venv" / "bin" / "python"))
DEFAULT_MODEL = os.environ.get("RTG_LLM_MODEL", str(Path.home() / "models" / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
WORKER = Path(__file__).with_name("llm_worker.py")
_BANNED = re.compile(r"\b(camera angle|shot|framing|background|wearing|outfit|speaks?|sings?|music|sound|voice)\b",
                     re.I)


def valid_caption(cap: str) -> bool:
    """A caption the director can use: a short third-person phrase starting with a word, no off-limits content."""
    words = cap.split()
    return 3 <= len(words) <= 30 and cap[:1].isalpha() and not _BANNED.search(cap) and "\n" not in cap


class LLMDirector:
    def __init__(self, pron: str, model: str = DEFAULT_MODEL, python: str = DEFAULT_PYTHON, threads: int = 4,
                 cache_path: Path | None = None, log_path: Path | None = None):
        if not Path(python).exists():
            raise FileNotFoundError(f"LLM python not found: {python} (scripts/wsl/10_llm_env.sh, or RTG_LLM_PYTHON)")
        if not Path(model).exists():
            raise FileNotFoundError(f"LLM model not found: {model} (scripts/wsl/08_ndi_llm_downloads.sh)")
        self.pron = pron
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path is not None and cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text())
            except (OSError, json.JSONDecodeError):
                self.cache = {}
        self._log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [python, "-u", str(WORKER), "--model", model, "--pron", pron, "--threads", str(threads)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
        )
        self._ready = threading.Event()
        self._results: dict[int, dict] = {}
        self._lock = threading.Lock()
        self._next = 0
        self._sent_at: dict[int, float] = {}
        self.ms: list[float] = []
        threading.Thread(target=self._recv_loop, name="rtg-llm", daemon=True).start()

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(text.lower().split())

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def cached(self, text: str) -> str | None:
        return self.cache.get(self._key(text))

    def request(self, text: str) -> int | None:
        """Ask for a caption; returns a request id, or None if the worker isn't up."""
        if not self.ready or self.proc.poll() is not None:
            return None
        with self._lock:
            rid = self._next
            self._next += 1
            self._sent_at[rid] = time.perf_counter()
        try:
            self.proc.stdin.write((json.dumps({"id": rid, "text": text}) + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            return None
        return rid

    def done(self, rid: int) -> bool:
        with self._lock:
            return rid in self._results

    def result(self, rid: int, text: str) -> str | None:
        """The caption for request `rid` if it has arrived and is usable ("" if it arrived unusable), else None."""
        with self._lock:
            msg = self._results.pop(rid, None)
        if msg is None:
            return None
        cap = (msg.get("caption") or "").strip()
        if not valid_caption(cap):
            logger.info(f"rtg-character: LLM caption for {text!r} rejected: {cap!r} {msg.get('error') or ''}")
            return ""
        self.cache[self._key(text)] = cap
        if self.cache_path is not None:
            try:
                self.cache_path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False))
            except OSError:
                pass
        return cap

    def _recv_loop(self) -> None:
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("ready"):
                self._ready.set()
                logger.info("rtg-character: LLM director ready")
                continue
            rid = msg.get("id")
            with self._lock:
                t0 = self._sent_at.pop(rid, None)
                if t0 is not None:
                    msg["round_trip_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    self.ms.append(msg["round_trip_ms"])
                self._results[rid] = msg

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
        except Exception:
            pass

    def __del__(self):  # a reloaded pipeline shouldn't leave its worker behind
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            self.close()
