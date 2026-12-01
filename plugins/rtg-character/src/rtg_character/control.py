"""Control page for the character stream: action buttons, a text box and keyboard shortcuts (Phase 4).

Scope's plugin API registers pipelines and nodes only, so the page is served by a small HTTP server inside the plugin's
process, bound to 127.0.0.1 (default port 8090, load param `control_port`, 0 = off). With WSL's mirrored networking
the Windows browser opens it at http://localhost:8090. A command goes straight into the pipeline's command queue and
is handled exactly like a send from Scope's prompt box (`Director.send`), picked up before the next chunk:
`prepare()` lets a waiting command through within ~10 ms.

  GET  /         the page
  GET  /status   JSON: chunk, phase, the playing action, outfit, scene, fps, recent commands
  POST /command  {"text": "wave"}  (also scriptable: curl -d '{"text":"wave"}' localhost:8090/command)
"""

from __future__ import annotations

import html
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logger = logging.getLogger("rtg_character.control")

_server: ThreadingHTTPServer | None = None
_target = None  # the pipeline commands go to (the last one loaded)
_lock = threading.Lock()

# (label, command, key) per row; the commands are what a user would type, so the director's action library maps them
ACTIONS = [
    ("Wave", "wave", "1"), ("Nod", "nod", "2"), ("Laugh", "laugh", "3"), ("Look left", "look to the left", "4"),
    ("Look right", "look to the right", "5"), ("Cross arms", "cross your arms", "6"), ("Clap", "clap your hands", "7"),
    ("Point left", "point to the left", "8"), ("Point right", "point to the right", "9"), ("Shrug", "shrug", "0"),
    ("Drink", "drink some coffee", "d"), ("Scratch head", "scratch your head", "h"),
    ("Keep waving", "keep waving", "w"),
]
LOOKS = [
    ("Leather jacket", "wearing a red leather jacket", "j"), ("Denim shirt", "wearing a blue denim shirt", "s"),
    ("Sunglasses", "wearing sunglasses", "g"), ("Sunny park", "in a sunny park", "p"),
    ("Beach at sunset", "on a beach at sunset", "b"),
]
STOP = ("Stop", "stop", "Escape")


def _button(label: str, cmd: str, key: str, cls: str = "") -> str:
    k = "Esc" if key == "Escape" else key.upper()
    return (f'<button class="{cls}" data-cmd="{html.escape(cmd)}" data-key="{html.escape(key)}">'
            f'{html.escape(label)}<kbd>{html.escape(k)}</kbd></button>')


def page() -> str:
    acts = "".join(_button(*a) for a in ACTIONS)
    looks = "".join(_button(*a) for a in LOOKS)
    stop = _button(*STOP, cls="stop")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Character control</title>
<style>
:root {{ --bg:#111317; --panel:#1b1e24; --fg:#e8e8ea; --mute:#9aa0aa; --acc:#4c8dff; --stop:#d9534f; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.4 system-ui, sans-serif; }}
main {{ max-width:880px; margin:0 auto; padding:16px; }}
h1 {{ font-size:18px; font-weight:600; margin:4px 0 12px; }}
h2 {{ font-size:13px; font-weight:600; color:var(--mute); text-transform:uppercase; letter-spacing:.04em;
      margin:18px 0 8px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr)); gap:8px; }}
button {{ display:flex; justify-content:space-between; align-items:center; gap:8px; padding:12px 14px;
         background:var(--panel); color:var(--fg); border:1px solid #2a2f38; border-radius:8px; font:inherit;
         cursor:pointer; text-align:left; }}
button:hover {{ border-color:var(--acc); }}
button.sent {{ background:#22324f; border-color:var(--acc); }}
button.stop {{ border-color:#5a2a29; }} button.stop:hover {{ border-color:var(--stop); }}
kbd {{ font:12px ui-monospace, monospace; color:var(--mute); border:1px solid #333944; border-radius:4px;
       padding:1px 5px; }}
form {{ display:flex; gap:8px; }}
input {{ flex:1; min-width:0; padding:12px; background:var(--panel); color:var(--fg); border:1px solid #2a2f38;
         border-radius:8px; font:inherit; }}
#status {{ background:var(--panel); border-radius:8px; padding:10px 12px; color:var(--mute); font-size:13px;
           min-height:3.6em; white-space:pre-wrap; }}
</style></head><body><main>
<h1>Character control</h1>
<div id="status">connecting…</div>
<h2>Actions</h2><div class="grid">{acts}{stop}</div>
<h2>Clothing and scene</h2><div class="grid">{looks}</div>
<h2>Free text</h2>
<form id="f"><input id="t" placeholder="Type a command and press Enter (e.g. look surprised)" autocomplete="off">
<button type="submit">Send<kbd>↵</kbd></button></form>
</main><script>
const st = document.getElementById('status');
async function send(text, btn) {{
  try {{
    const r = await fetch('/command', {{method:'POST', headers:{{'Content-Type':'application/json'}},
                                       body: JSON.stringify({{text}})}});
    if (btn) {{ btn.classList.add('sent'); setTimeout(() => btn.classList.remove('sent'), 600); }}
    if (!r.ok) st.textContent = 'not sent: ' + (await r.text());
  }} catch (e) {{ st.textContent = 'not sent: the pipeline is not reachable'; }}
}}
document.querySelectorAll('button[data-cmd]').forEach(b => b.addEventListener('click', () => send(b.dataset.cmd, b)));
document.getElementById('f').addEventListener('submit', e => {{
  e.preventDefault(); const t = document.getElementById('t');
  if (t.value.trim()) {{ send(t.value.trim()); t.value = ''; }}
}});
document.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT' || e.ctrlKey || e.metaKey || e.altKey) return;
  const b = [...document.querySelectorAll('button[data-key]')].find(x => x.dataset.key === e.key ||
      x.dataset.key === e.key.toLowerCase());
  if (b) {{ e.preventDefault(); send(b.dataset.cmd, b); }}
}});
async function poll() {{
  try {{
    const s = await (await fetch('/status')).json();
    if (!s.loaded) st.textContent = 'waiting for the rtg-character pipeline to load in Scope…';
    else st.textContent = `chunk ${{s.chunk}} · ${{s.phase}}${{s.action ? ': ' + s.action : ''}}\\n` +
      `outfit: ${{s.outfit || '(as in the image)'}} · scene: ${{s.scene || '(as in the image)'}}\\n` +
      `playback ${{s.frame_rate ?? '–'}} fps · last: ${{s.recent.slice(-3).join(' → ') || '–'}}` +
      (s.pending ? ` · queued: ${{s.pending}}` : '');
  }} catch (e) {{ st.textContent = 'Scope is not running (or the pipeline was unloaded)'; }}
  setTimeout(poll, 700);
}}
poll();
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet: Scope's log is busy enough
        pass

    def _send(self, code: int, body: str, ctype: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, page(), "text/html")
        elif self.path.startswith("/status"):
            t = _target
            self._send(200, json.dumps(t.control_status() if t is not None else {"loaded": False}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):  # noqa: N802
        if not self.path.startswith("/command"):
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            n = min(int(self.headers.get("Content-Length") or 0), 4096)
            raw = self.rfile.read(n).decode("utf-8", errors="replace")
            text = json.loads(raw).get("text", "") if raw.strip().startswith("{") else raw
        except (ValueError, AttributeError):
            self._send(400, json.dumps({"error": "send JSON like {\"text\": \"wave\"}"}))
            return
        text = " ".join(str(text).split())[:300]
        t = _target
        if t is None:
            self._send(503, json.dumps({"error": "the rtg-character pipeline is not loaded"}))
            return
        t.queue_command(text)
        self._send(200, json.dumps({"queued": text}))


def attach(pipeline, port: int) -> int | None:
    """Serve the page (once per process) and send its commands to `pipeline`. Returns the port, or None."""
    global _server, _target
    with _lock:
        _target = pipeline
        if _server is not None:
            return _server.server_address[1]
        if port <= 0:
            return None
        try:
            _server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        except OSError as e:
            logger.warning(f"rtg-character: control page not started (port {port}: {e})")
            return None
        _server.daemon_threads = True
        threading.Thread(target=_server.serve_forever, name="rtg-control", daemon=True).start()
        logger.info(f"rtg-character: control page at http://localhost:{port}")
        return port


def detach(pipeline) -> None:
    global _target
    with _lock:
        if _target is pipeline:
            _target = None
