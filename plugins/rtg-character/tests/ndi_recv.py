"""NDI receiver for the live test: connects to the plugin's NDI output (Scope's NDI sink) and measures what an OBS
would get: frames per second, gaps between frames, stalls, size and declared frame rate. Discovery is unicast to
127.0.0.1 (mDNS doesn't reach out of WSL here).

  cd ~/src/scope && uv run --no-sync python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/ndi_recv.py \
      --source rtg-character --seconds 60 --tag e2e_p4x_ndi
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="rtg-character", help="substring of the NDI source name")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--wait", type=float, default=180.0, help="how long to wait for the source to appear")
    ap.add_argument("--extra-ips", default="127.0.0.1")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from scope.core.ndi.lib import (
        NDI_BANDWIDTH_HIGHEST,
        NDI_COLOR_FORMAT_RGBX_RGBA,
        NDI_FRAME_TYPE_VIDEO,
        NDIlib_audio_frame_v2_t,
        NDIlib_find_create_t,
        NDIlib_metadata_frame_t,
        NDIlib_recv_create_v3_t,
        NDIlib_video_frame_v2_t,
        load_library,
        setup_recv_functions,
    )

    lib = load_library()
    setup_recv_functions(lib)
    lib.NDIlib_initialize()
    find = NDIlib_find_create_t(show_local_sources=True, p_groups=None, p_extra_ips=a.extra_ips.encode())
    finder = lib.NDIlib_find_create_v2(ctypes.byref(find))
    src = None
    t_end = time.perf_counter() + a.wait
    while src is None and time.perf_counter() < t_end:
        lib.NDIlib_find_wait_for_sources(finder, 1000)
        n = ctypes.c_uint32(0)
        srcs = lib.NDIlib_find_get_current_sources(finder, ctypes.byref(n))
        for k in range(n.value):
            if a.source in srcs[k].p_ndi_name.decode(errors="replace"):
                src = srcs[k]
                break
    if src is None:
        print(f"[ndi-recv] no source matching {a.source!r} within {a.wait:.0f} s", flush=True)
        return 1
    name = src.p_ndi_name.decode(errors="replace")
    rc = NDIlib_recv_create_v3_t()
    rc.source_to_connect_to = src
    rc.color_format = NDI_COLOR_FORMAT_RGBX_RGBA
    rc.bandwidth = NDI_BANDWIDTH_HIGHEST
    rc.allow_video_fields = False
    rc.p_ndi_recv_name = b"rtg ndi_recv"
    recv = lib.NDIlib_recv_create_v3(ctypes.byref(rc))
    print(f"[ndi-recv] connected to {name!r}", flush=True)
    times: list[float] = []
    info = {}
    vf, af, mf = NDIlib_video_frame_v2_t(), NDIlib_audio_frame_v2_t(), NDIlib_metadata_frame_t()
    t_stop = None
    while True:
        kind = lib.NDIlib_recv_capture_v2(recv, ctypes.byref(vf), ctypes.byref(af), ctypes.byref(mf), 500)
        now = time.perf_counter()
        if kind == NDI_FRAME_TYPE_VIDEO:
            if t_stop is None:
                t_stop = now + a.seconds
            times.append(now)
            if not info:
                info = {"xres": vf.xres, "yres": vf.yres,
                        "declared_fps": round(vf.frame_rate_N / max(1, vf.frame_rate_D), 3)}
            lib.NDIlib_recv_free_video_v2(recv, ctypes.byref(vf))
        if t_stop is not None and now >= t_stop:
            break
        if t_stop is None and now > t_end + a.seconds:
            break
    lib.NDIlib_recv_destroy(recv)
    lib.NDIlib_find_destroy(finder)
    if len(times) < 2:
        print("[ndi-recv] no video received", flush=True)
        return 1
    gaps = [1000 * (b - a_) for a_, b in zip(times, times[1:])]
    gs = sorted(gaps)
    res = {
        "source": name, **info, "frames": len(times), "seconds": round(times[-1] - times[0], 2),
        "fps": round((len(times) - 1) / (times[-1] - times[0]), 2),
        "gap_median_ms": round(statistics.median(gaps), 1), "gap_p95_ms": round(gs[int(0.95 * (len(gs) - 1))], 1),
        "gap_max_ms": round(gs[-1], 1), "stalls_over_100ms": sum(g > 100 for g in gaps),
    }
    print(f"[ndi-recv] {json.dumps(res)}", flush=True)
    if a.tag:
        (PROJECT / "bench" / "runs" / f"{a.tag}_ndi.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
