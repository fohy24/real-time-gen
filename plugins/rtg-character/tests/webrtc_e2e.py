"""End-to-end stream test through Scope's server, the way the browser does it: load the pipeline over the REST
API, open a WebRTC session (VP8, a `parameters` data channel), send prompts like the stream page's prompt box
(a `transition` per send), and time every frame that arrives. This measures what a viewer gets, including
Scope's queueing, pacing and VP8 encoding, which the headless harness (run_plugin.py) leaves out.

  (Scope running on 127.0.0.1:8000; scripts/wsl/e2e_stream.sh starts and stops it)
  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/webrtc_e2e.py \
      --tag e2e_x --seconds 60 --timeline bench/timeline_4s.json [--steps 1000,750,500,250] [--set rtg_pacing=false]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
BASE = "http://127.0.0.1:8000"


def http(method: str, path: str, body=None, timeout: float = 30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode()
    return json.loads(raw) if raw else None


def parse_value(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def control_send(base: str, text: str) -> bool:
    """POST one command to the plugin's control page; True if it was queued."""
    import urllib.request

    req = urllib.request.Request(base.rstrip("/") + "/command", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            return r.status == 200
    except Exception as e:
        print(f"[e2e] control page send failed: {e}", flush=True)
        return False


async def ensure_loaded(load_params: dict, force: bool = False) -> float:
    st = http("GET", "/api/v1/pipeline/status")
    if not force and st and st.get("status") == "loaded" and st.get("pipeline_id") == "rtg-character":
        return 0.0
    t0 = time.time()
    http("POST", "/api/v1/pipeline/load", {"pipelines": [
        {"node_id": "rtg-character", "pipeline_id": "rtg-character", "load_params": load_params}]})
    while True:
        await asyncio.sleep(1.0)
        st = http("GET", "/api/v1/pipeline/status") or {}
        if st.get("status") == "loaded":
            return time.time() - t0
        if st.get("status") == "error":
            raise RuntimeError(f"pipeline load failed: {st}")
        if time.time() - t0 > 600:
            raise TimeoutError("pipeline load took over 10 min")


async def run(a) -> dict:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.rtcrtpsender import RTCRtpSender

    load_params = {"height": 576, "width": 320, "vace_enabled": False, "vace_context_scale": 1}
    for kv in a.load or []:
        k, v = kv.split("=", 1)
        load_params[k] = parse_value(v)
    load_s = await ensure_loaded(load_params, force=bool(a.load))
    print(f"[e2e] pipeline loaded ({load_s:.0f} s)", flush=True)

    timeline = json.loads(Path(a.timeline).read_text()) if a.timeline else [[0, "stands relaxed and looks at the camera"]]
    pc = RTCPeerConnection()
    dc = pc.createDataChannel("parameters", ordered=True)
    vt = pc.addTransceiver("video", direction="sendrecv")  # like the browser for a no-input pipeline
    pc.addTransceiver("audio", direction="recvonly")
    vp8 = [c for c in RTCRtpSender.getCapabilities("video").codecs if c.mimeType.lower() == "video/vp8"]
    vt.setCodecPreferences(vp8)
    if a.ndi_sink:
        # Scope sends a WebRTC track for every sink node, the NDI one too, on a recvonly transceiver the client offers
        # (its addTrack fallback breaks aiortc's answer: "None is not in list"). Only the first track is measured.
        pc.addTransceiver("video", direction="recvonly").setCodecPreferences(vp8)

    arrivals: list[float] = []
    frames: list = []
    done = asyncio.Event()

    async def consume(track):
        while not done.is_set():
            try:
                fr = await track.recv()
            except Exception:
                break
            arrivals.append(time.perf_counter())
            if a.save:
                frames.append(fr.to_ndarray(format="rgb24"))

    video_tracks = []

    @pc.on("track")
    def on_track(track):
        if track.kind == "video":
            video_tracks.append(track)
            if len(video_tracks) == 1:  # the main sink's track; an NDI sink node's copy is ignored
                asyncio.ensure_future(consume(track))

    await pc.setLocalDescription(await pc.createOffer())
    while pc.iceGatheringState != "complete":
        await asyncio.sleep(0.05)
    params = {
        "input_mode": "text",
        "prompts": [{"text": timeline[0][1], "weight": 100.0}],
        "prompt_interpolation_method": "linear",
        "manage_cache": True,
        "vace_enabled": True,
        "vace_context_scale": 1.0,
        "pipeline_ids": ["rtg-character"],
        "graph": {"nodes": [
            {"id": "rtg-character", "type": "pipeline", "pipeline_id": "rtg-character",
             "source_flip_vertical": False, "tempo_sync": False},
            {"id": "output", "type": "sink", "source_flip_vertical": False, "tempo_sync": False}],
            "edges": [{"from_node": "rtg-character", "from_port": "video", "to_node": "output",
                       "to_port": "video", "kind": "stream"}]},
        "recording": False,
        "produces_video": True,
        "produces_audio": False,
    }
    if a.steps:
        params["denoising_step_list"] = a.steps
    if a.ndi_sink:  # a second sink node, as the graph editor makes it: Sink -> mode NDI
        params["graph"]["nodes"].append({"id": "ndi_out", "type": "sink", "sink_mode": "ndi", "sink_name": a.ndi_sink,
                                         "source_flip_vertical": False, "tempo_sync": False})
        params["graph"]["edges"].append({"from_node": "rtg-character", "from_port": "video", "to_node": "ndi_out",
                                         "to_port": "video", "kind": "stream"})
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        params[k] = parse_value(v)
    t_offer = time.perf_counter()
    ans = http("POST", "/api/v1/webrtc/offer", {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type,
                                               "initialParameters": params}, timeout=120)
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
    while not arrivals:
        if time.perf_counter() - t_offer > 60:
            raise TimeoutError("no frame within 60 s")
        await asyncio.sleep(0.005)
    t_first = arrivals[0]
    ttff = t_first - t_offer
    print(f"[e2e] first frame {ttff:.2f} s after the offer", flush=True)

    sends = 0
    send_log = [[0.0, timeline[0][1]]]  # (seconds after the first frame, text): the action scorer's segments
    for t_rel, text in timeline[1:]:
        if t_rel >= a.seconds:
            break
        await asyncio.sleep(max(0.0, t_first + t_rel - time.perf_counter()))
        if a.control_url:  # the plugin's control page (control.py) instead of Scope's prompt box
            ok = await asyncio.to_thread(control_send, a.control_url, text)
            if ok:
                send_log.append([round(time.perf_counter() - t_first, 4), text])
                sends += 1
        elif dc.readyState == "open":
            dc.send(json.dumps({"transition": {"target_prompts": [{"text": text, "weight": 100.0}],
                                               "num_steps": 4, "temporal_interpolation_method": "linear"}}))
            send_log.append([round(time.perf_counter() - t_first, 4), text])
            sends += 1
    await asyncio.sleep(max(0.0, t_first + a.seconds - time.perf_counter()))
    done.set()
    t_end = time.perf_counter()
    await pc.close()

    window = [t for t in arrivals if t <= t_end]
    gaps = [b - x for x, b in zip(window, window[1:], strict=False)]
    gaps_ms = sorted(g * 1000 for g in gaps)
    res = {
        "tag": a.tag, "steps": a.steps, "set": a.set, "seconds": a.seconds, "sends": sends,
        "ttff_s": round(ttff, 3),
        "frames": len(window),
        "fps": round((len(window) - 1) / (window[-1] - window[0]), 2) if len(window) > 1 else 0.0,
        "gap_median_ms": round(statistics.median(gaps_ms), 1) if gaps_ms else None,
        "gap_p95_ms": round(gaps_ms[int(0.95 * (len(gaps_ms) - 1))], 1) if gaps_ms else None,
        "gap_max_ms": round(gaps_ms[-1], 1) if gaps_ms else None,
        "stalls_over_150ms": sum(1 for g in gaps_ms if g > 150),
        "stall_time_s": round(sum(g - 62.5 for g in gaps_ms if g > 150) / 1000, 2),
    }
    # fps per 10 s window, to see drift or steps
    per10 = []
    for k in range(int(a.seconds // 10)):
        lo, hi = t_first + 10 * k, t_first + 10 * (k + 1)
        per10.append(round(sum(1 for t in window if lo <= t < hi) / 10, 1))
    res["fps_per_10s"] = per10
    out = PROJECT / "bench" / "runs"
    (out / f"{a.tag}_e2e.json").write_text(json.dumps(res, indent=1))
    if a.save and frames:
        import imageio.v2 as imageio

        save_fps = 32 if res["fps"] > 24 else 16  # RIFE x2 streams arrive at ~31 fps
        with imageio.get_writer(str(out / f"{a.tag}.mp4"), fps=save_fps, codec="libx264", quality=8,
                                macro_block_size=16) as w:
            for fr in frames:
                w.append_data(fr)
        # receive time of every saved frame and the sends, both in seconds after the first frame: with these,
        # bench/pose_track.py --times and bench/action_score.py measure prompt -> visible onset as a viewer sees it
        (out / f"{a.tag}_e2e_frames.json").write_text(json.dumps([round(t - t_first, 4) for t in arrivals[:len(frames)]]))
        (out / f"{a.tag}_e2e_sends.json").write_text(json.dumps({"sends": send_log, "load": load_params,
                                                                  "set": a.set}, indent=1))
    print(f"[e2e] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--timeline", default=str(PROJECT / "bench" / "timeline_4s.json"))
    ap.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")],
                    help="denoising_step_list the client sends (the stream page sends its own; default: none)")
    ap.add_argument("--set", action="append", help="extra initial parameter key=value (repeatable)")
    ap.add_argument("--ndi-sink", default="", help="add an NDI sink node with this name to the graph")
    ap.add_argument("--control-url", default="",
                    help="send the timeline through the plugin's control page (e.g. http://127.0.0.1:8090)")
    ap.add_argument("--save", action="store_true", help="write the received frames to bench/runs/<tag>.mp4")
    ap.add_argument("--load", action="append",
                    help="load param key=value (repeatable); reloads the pipeline even if one is loaded")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
