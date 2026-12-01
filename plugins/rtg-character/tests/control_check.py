"""Control page check without Scope or a GPU: serve the page for a stand-in pipeline on a spare port, then GET the page
and /status and POST commands (JSON, plain text, oversized), and check what reaches the queue.

  python plugins/rtg-character/tests/control_check.py      (any Python 3.10+; stdlib only)
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

from rtg_character import control  # noqa: E402


class FakePipeline:
    def __init__(self):
        self.queued: list[str] = []

    def queue_command(self, text: str) -> None:
        self.queued.append(text)

    def control_status(self) -> dict:
        return {"loaded": True, "chunk": 7, "phase": "neutral", "action": "", "outfit": "", "scene": "",
                "frame_rate": 32.0, "recent": [], "pending": len(self.queued), "llm": "off"}


def req(url: str, data: bytes | None = None, ctype: str = "application/json") -> tuple[int, str]:
    r = urllib.request.Request(url, data=data, headers={"Content-Type": ctype}, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(r, timeout=3) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def main() -> int:
    fake = FakePipeline()
    port = control.attach(fake, 8099)
    base = f"http://127.0.0.1:{port}"
    ok = True
    code, body = req(base + "/")
    ok &= code == 200 and "Character control" in body and 'data-cmd="cross your arms"' in body
    code, body = req(base + "/status")
    ok &= code == 200 and json.loads(body)["chunk"] == 7
    ok &= req(base + "/command", json.dumps({"text": "wave"}).encode())[0] == 200
    ok &= req(base + "/command", b"look   to the\nleft", "text/plain")[0] == 200
    ok &= req(base + "/command", json.dumps({"text": "x" * 1000}).encode())[0] == 200
    ok &= req(base + "/nope")[0] == 404
    ok &= fake.queued[:2] == ["wave", "look to the left"] and len(fake.queued[2]) == 300
    control.detach(fake)
    ok &= req(base + "/command", json.dumps({"text": "wave"}).encode())[0] == 503
    print(f"queued: {[q[:20] for q in fake.queued]}")
    print("control page: " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
