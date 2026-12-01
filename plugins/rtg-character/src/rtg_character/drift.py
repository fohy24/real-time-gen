"""ArcFace drift monitor for DVA.

insightface + onnxruntime live in the identity-harness venv (~/src/rtg-bench/.venv), not in Scope's
pinned environment, so the measurement runs in a sidecar process (`drift_worker.py`) on the CPU. The
stream sends one decoded frame per chunk without blocking; results come back a chunk or two later,
which is fine because DVA is EMA-smoothed and acts on the next chunk anyway.
"""

from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

DEFAULT_PYTHON = os.environ.get("RTG_BENCH_PYTHON", str(Path.home() / "src" / "rtg-bench" / ".venv" / "bin" / "python"))
WORKER = Path(__file__).with_name("drift_worker.py")


class ArcFaceDriftMonitor:
    def __init__(self, ref_npy: Path, python: str = DEFAULT_PYTHON, threads: int = 4, det: int = 640,
                 log_path: Path | None = None):
        if not Path(python).exists():
            raise FileNotFoundError(f"drift monitor python not found: {python} (set RTG_BENCH_PYTHON)")
        self._log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [python, "-u", str(WORKER), "--ref", str(ref_npy), "--threads", str(threads), "--det", str(det)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
        )
        self._q: queue.Queue = queue.Queue(maxsize=2)
        self._res: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self.sent = self.dropped = self.received = 0
        self.latency_ms: list[float] = []
        self.worker_ms: list[float] = []
        self._t_sent: dict[int, float] = {}
        threading.Thread(target=self._send_loop, daemon=True).start()
        threading.Thread(target=self._recv_loop, daemon=True).start()

    def wait_ready(self, timeout: float = 180.0) -> bool:
        return self._ready.wait(timeout)

    def submit(self, chunk: int, frames: np.ndarray) -> None:
        """frames: [n, H, W, 3] uint8 RGB. Never blocks; drops the oldest pending item if busy."""
        item = (chunk, np.ascontiguousarray(frames))
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self._q.put_nowait(item)

    def _send_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                break
            chunk, frames = item
            n, h, w, _ = frames.shape
            hdr = json.dumps({"id": chunk, "n": n, "h": h, "w": w}).encode() + b"\n"
            try:
                self._t_sent[chunk] = time.perf_counter()
                self.proc.stdin.write(hdr)
                self.proc.stdin.write(frames.tobytes())
                self.proc.stdin.flush()
                self.sent += 1
            except (BrokenPipeError, OSError, ValueError):
                break

    def _recv_loop(self) -> None:
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("ready"):
                self._ready.set()
                continue
            t0 = self._t_sent.pop(msg.get("id"), None)
            if t0 is not None:
                self.latency_ms.append((time.perf_counter() - t0) * 1000)
            if "ms" in msg:
                self.worker_ms.append(msg["ms"])
            self.received += 1
            self._res.put(msg)

    def poll(self) -> list[tuple[int, float | None, float | None]]:
        out = []
        while True:
            try:
                msg = self._res.get_nowait()
            except queue.Empty:
                break
            sims = [s for s in msg.get("sims", []) if s is not None]
            yaws = [y for y in msg.get("yaws", []) if y is not None]
            out.append(
                (
                    int(msg["id"]),
                    float(np.mean(sims)) if sims else None,
                    float(np.mean(yaws)) if yaws else None,
                )
            )
        return out

    def stats(self) -> dict:
        lat = sorted(self.latency_ms)
        return {
            "sent": self.sent,
            "received": self.received,
            "dropped": self.dropped,
            "latency_ms_p50": round(lat[len(lat) // 2], 1) if lat else None,
            "worker_ms_p50": round(sorted(self.worker_ms)[len(self.worker_ms) // 2], 1) if self.worker_ms else None,
        }

    def close(self) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()


def nan_to_none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x
