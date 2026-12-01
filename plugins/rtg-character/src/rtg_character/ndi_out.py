"""NDI output for OBS: Scope's own NDI sink, paced at the stream's real frame rate (bench/results.md, NDI rounds).

Three problems with Scope 0.2.5's NDI sink and our stream (24 frames per chunk with RIFE x2, 32 fps):
- Its sender is clocked at a fixed 29.97 fps (measured ~30, tests/ndi_check.py) and its queues drop when full, so
  NDI would fall behind ~2 frames a second and then drop frames.
- A graph sink node's thread polls the queue it found at start, but Scope replaces that queue on the first chunk
  (a 24-frame chunk doesn't fit the initial 30): 0 frames sent (e2e_p4z_ctl). `_fix_hardware_sink_queue`.
- The node gets each chunk's 24 frames in one burst with no cushion, so a late chunk showed as a 100-210 ms hitch
  (7 a minute, e2e_p4n_ctl). `JitterPacer`: ~24 frames buffered, sent at the measured arrival rate; 0 gaps over
  100 ms (e2e_p4k_ctl).

`install()` swaps in a subclass of Scope's sink (unclocked; the pacer times the sends; frames declare the stream's
rate, `STREAM_FPS`, kept up to date by the pipeline) and the fixed sink-node loop. `get_output_sink_classes()`
imports the class from its module on every call, so replacing the module attribute is enough.
RTG_KEEP_NDI_CLOCK=1 keeps Scope's sink.

Discovery from WSL: mDNS doesn't reach out of WSL here, so add this machine as a remote source in NDI Access
Manager on Windows (127.0.0.1 with mirrored networking), see docs/environment.md.
"""

from __future__ import annotations

import ctypes
import logging
import os

import numpy as np
import torch

logger = logging.getLogger("rtg_character.ndi")
STREAM_FPS = 32.0  # declared to NDI receivers; the pipeline updates it with its playback rate


def set_stream_fps(fps: float | None) -> None:
    global STREAM_FPS
    if fps and fps > 0:
        STREAM_FPS = float(fps)


class JitterPacer:
    """Paces an NDI sink node's sends. Its queue gets each chunk's 24 frames in one burst, with no cushion, so a chunk
    that lands late (a prompt switch) showed as a 100-210 ms hitch (7 per minute, e2e_p4n_ctl). The pacer starts
    only once `target` frames are queued, and sends at the measured arrival rate, nudged up to +-gain to hold that
    level on average. The level swings by a chunk (24) between bursts, so the target must be about a chunk to keep a
    cushion at the low point: 12 still left 3 underruns a minute (e2e_p4j_ctl). Latency on the NDI feed: ~target / fps
    (0.75 s at 24 frames; the browser's own queue averages ~0.6 s)."""

    def __init__(self, target: int = 24, gain: float = 0.03):
        self.target, self.gain = target, gain
        self.primed = False
        self.next_t: float | None = None
        self.rate = STREAM_FPS
        self.underruns = 0
        self._t0: float | None = None
        self._n = 0
        self._l0 = 0

    def ready(self, level: int) -> bool:
        """False while (re)filling the buffer after a start or an underrun."""
        if not self.primed and level >= self.target:
            self.primed = True
            self.next_t = None
        return self.primed

    def underrun(self) -> None:
        if self.primed:
            self.underruns += 1
        self.primed = False

    def wait(self, level: int) -> None:
        import time

        now = time.perf_counter()
        # arrival rate over a few seconds: frames taken plus the change in what's queued
        if self._t0 is None:
            self._t0, self._n, self._l0 = now, 0, level
        self._n += 1
        dt = now - self._t0
        if dt >= 3.0:
            measured = (self._n + level - self._l0) / dt
            if 10.0 < measured < 60.0:
                self.rate = 0.7 * self.rate + 0.3 * measured
            self._t0, self._n, self._l0 = now, 0, level
        err = max(-1.0, min(1.0, (level - self.target) / self.target))
        rate = self.rate * (1.0 + self.gain * err)
        if self.next_t is None or now - self.next_t > 0.25:
            self.next_t = now
        delay = self.next_t - now
        if delay > 0:
            time.sleep(delay)
        self.next_t = max(self.next_t, now) + 1.0 / rate


def install() -> bool:
    if os.environ.get("RTG_KEEP_NDI_CLOCK") == "1":
        return False
    try:
        from scope.core import ndi as ndi_lib
        from scope.core.outputs import ndi as ndi_mod
    except Exception as e:  # NDI bindings missing or moved: leave Scope's sink alone
        logger.debug(f"rtg-character: NDI patch skipped ({e})")
        return False
    base = ndi_mod.NDIOutputSink
    if getattr(base, "_rtg_unclocked", False):
        return True

    class StreamRateNDIOutputSink(base):
        """Scope's NDI sink, clocked at the stream's frame rate instead of 29.97 (see the module docstring)."""

        _rtg_unclocked = True  # (attribute name kept: marks the class as already patched)

        def create(self, name: str, width: int, height: int) -> bool:
            try:
                self.close()
                lib = ndi_lib.load_library()
                ndi_lib.setup_send_functions(lib)
                self._lib = lib
                if not lib.NDIlib_initialize():
                    logger.error("NDI: failed to initialise the library")
                    return False
                sc = ndi_lib.NDIlib_send_create_t()
                sc.p_ndi_name = name.encode("utf-8")
                sc.p_groups = None
                sc.clock_video = False  # the sink loop paces the sends (jitter buffer, _per_node_sink_loop)
                sc.clock_audio = False
                self._send_instance = lib.NDIlib_send_create(ctypes.byref(sc))
                if not self._send_instance:
                    logger.error(f"NDI: failed to create sender '{name}'")
                    return False
                self._name, self._width, self._height = name, width, height
                logger.info(f"rtg-character: NDI sender '{name}' ({width}x{height}), paced by a jitter buffer "
                            f"at the stream's rate (~{STREAM_FPS:g} fps)")
                return True
            except Exception as e:
                logger.error(f"NDI: error creating the sender: {e}")
                self._send_instance = None
                return False

        def send_frame(self, frame: np.ndarray | torch.Tensor) -> bool:
            if self._send_instance is None or self._lib is None:
                return False
            try:
                if isinstance(frame, torch.Tensor):
                    frame = frame.cpu().numpy() if frame.is_cuda else frame.numpy()
                if frame.dtype != np.uint8:
                    frame = (frame * 255).clip(0, 255).astype(np.uint8) if frame.max() <= 1.0 else \
                        frame.clip(0, 255).astype(np.uint8)
                if frame.ndim == 2:
                    frame = frame[..., None]
                h, w, c = frame.shape
                rgba = np.empty((h, w, 4), dtype=np.uint8)
                rgba[..., :3] = frame[..., :3] if c >= 3 else frame[..., :1]
                rgba[..., 3] = 255
                vf = ndi_lib.NDIlib_video_frame_v2_t()
                vf.xres, vf.yres = w, h
                vf.FourCC = ndi_lib.NDI_FOURCC_RGBA
                vf.frame_rate_N, vf.frame_rate_D = int(round(STREAM_FPS * 1000)), 1000
                vf.picture_aspect_ratio = 0.0
                vf.frame_format_type = 1  # progressive
                vf.timecode = -1  # NDI synthesises it from the send time
                vf.p_data = rgba.ctypes.data
                vf.line_stride_in_bytes = w * 4
                vf.p_metadata = None
                vf.timestamp = -1
                self._lib.NDIlib_send_send_video_v2(self._send_instance, ctypes.byref(vf))
                return True
            except Exception as e:
                logger.error(f"NDI: error sending a frame: {e}")
                return False

    StreamRateNDIOutputSink.__name__ = "NDIOutputSink"
    ndi_mod.NDIOutputSink = StreamRateNDIOutputSink
    _fix_hardware_sink_queue()
    return True


def _fix_hardware_sink_queue() -> None:
    """Scope 0.2.5 bug: a graph sink node's NDI/Spout/Syphon thread (`SinkManager._per_node_sink_loop`) looks up its
    queue once, at start. On the first chunk the pipeline processor replaces its output queues when a chunk doesn't
    fit (ours is 24 frames with RIFE x2, the resize target is 2 x 24 = 48 > the initial 30), and updates only the
    SinkManager's dicts. So the thread polled a queue nothing feeds: 0 frames sent (e2e_p4z). Same loop, but it reads
    the current queue each time round."""
    import queue
    import time

    try:
        from scope.server import sink_manager as sm
    except Exception as e:
        logger.debug(f"rtg-character: sink queue fix skipped ({e})")
        return
    cls = sm.SinkManager
    if getattr(cls, "_rtg_hw_queue_fix", False) or not hasattr(cls, "_per_node_sink_loop"):
        return

    def _per_node_sink_loop(self, node_id: str, sink_type: str) -> None:
        entry = self._sinks_by_node.get(node_id)
        if entry is None:
            return
        sink = entry["sink"]
        frame_count = 0
        pacer = JitterPacer() if sink_type == "ndi" else None
        sm.logger.info(f"Multi-sink output thread started: {sink_type} node {node_id}")
        while self._running and node_id in self._sinks_by_node:
            sink_q = self._sink_hardware_queues_by_node.get(node_id) or self._sink_queues_by_node.get(node_id)
            if sink_q is None:
                time.sleep(0.01)
                continue
            try:
                if pacer is not None and not pacer.ready(sink_q.qsize()):
                    time.sleep(0.005)
                    continue
                try:
                    packet = sm.ensure_video_packet(sink_q.get(timeout=0.1))
                except queue.Empty:
                    if pacer is not None:
                        pacer.underrun()
                    continue
                frame = packet.tensor.squeeze(0)
                if frame.is_cuda:
                    frame = frame.cpu()
                if pacer is not None:
                    pacer.wait(sink_q.qsize())
                sink.send_frame(frame.numpy())
                frame_count += 1
            except Exception as e:
                sm.logger.error(f"Error in multi-sink output loop node {node_id}: {e}")
                time.sleep(0.01)
        sm.logger.info(f"Multi-sink output thread stopped ({sink_type}) node {node_id} after {frame_count} frames"
                       + (f", {pacer.underruns} underruns" if pacer is not None else ""))

    cls._per_node_sink_loop = _per_node_sink_loop
    cls._rtg_hw_queue_fix = True
