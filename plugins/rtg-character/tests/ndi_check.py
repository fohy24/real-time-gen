"""NDI output check (Phase 4): Scope's own NDI sink (scope.core.outputs.ndi) sends a moving test pattern at the
stream's size, and an NDI finder in this process looks for it on the network. Needs libndi in /usr/local/lib
(scripts/wsl/09_install_libndi.sh). An OBS on Windows with the DistroAV plugin should list the same source name.

  cd ~/src/scope && uv run --no-sync python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/ndi_check.py
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rtg-character NDI check")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=float, default=32.0)
    ap.add_argument("--extra-ips", default="", help="unicast discovery, e.g. 127.0.0.1 (mDNS may not loop back in WSL)")
    a = ap.parse_args()
    from scope.core.ndi.lib import NDIlib_find_create_t, load_library, setup_recv_functions
    from scope.core.outputs.ndi import NDIOutputSink

    print(f"[ndi] available: {NDIOutputSink.is_available()}", flush=True)
    sink = NDIOutputSink()
    if not sink.create(a.name, 320, 576):
        print("[ndi] FAILED to create the sender")
        return 1
    lib = load_library()
    setup_recv_functions(lib)
    try:
        lib.NDIlib_version.restype = ctypes.c_char_p
        print(f"[ndi] library {lib.NDIlib_version().decode()}", flush=True)
    except Exception:
        pass

    stop = threading.Event()
    sent = [0]

    def sender():
        h, w = 576, 320
        yy, xx = np.mgrid[0:h, 0:w]
        t0 = time.perf_counter()
        i = 0
        while not stop.is_set():
            frame = np.empty((h, w, 3), np.uint8)
            frame[..., 0] = (xx + 4 * i) % 256
            frame[..., 1] = (yy + 2 * i) % 256
            frame[..., 2] = 128
            sink.send_frame(frame)  # clock_video: paces itself
            sent[0] += 1
            i += 1
            # without the sender's clock this keeps ~fps; with it the call blocks to Scope's declared 29.97 fps
            dt = t0 + i / a.fps - time.perf_counter()
            if dt > 0:
                time.sleep(dt)

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    find = NDIlib_find_create_t(show_local_sources=True, p_groups=None,
                                p_extra_ips=a.extra_ips.encode() if a.extra_ips else None)
    finder = lib.NDIlib_find_create_v2(ctypes.byref(find))
    found: set[str] = set()
    t_end = time.perf_counter() + a.seconds
    while time.perf_counter() < t_end:
        lib.NDIlib_find_wait_for_sources(finder, 1000)
        n = ctypes.c_uint32(0)
        srcs = lib.NDIlib_find_get_current_sources(finder, ctypes.byref(n))
        for k in range(n.value):
            found.add(srcs[k].p_ndi_name.decode(errors="replace"))
    stop.set()
    th.join(timeout=2)
    lib.NDIlib_find_destroy(finder)
    t = a.seconds
    print(f"[ndi] sent {sent[0]} frames in {t:.0f} s ({sent[0] / t:.1f} fps)", flush=True)
    print(f"[ndi] sources seen: {sorted(found) or 'none'}", flush=True)
    sink.close()
    ok = any(a.name in s for s in found)
    print(f"[ndi] {'OK: our sender is discoverable' if ok else 'NOT FOUND by the finder'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
