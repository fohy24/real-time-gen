"""Piecewise CUDA graphs over LongLive's DiT forward (latency work after Phase 4).

Why piecewise: SageAttention's sm_120 kernel is not captured by CUDA graphs. Replayed, it returns garbage (~138%
error, no NaN) even on the capture's own inputs, and the replay takes 0.03 ms instead of 0.3-0.8 ms, so the kernel
isn't in the graph at all (tests/graph_attn_check.py; SageAttention #392). flash-attn 2 and SDPA replay exactly
but are 1.3-1.7x slower at these shapes. So each forward is recorded as [graph | Sage | graph | Sage | ... | graph]:
one graph segment per layer (norms, projections, RoPE, K/V assembly, ACG blend, cross-attention, FFN) and ACG's
two SageAttention calls run eagerly in between. The kernels are the ones eager runs, so the output is meant to be
bit-identical (tests/graph_check.py checks it).

Values a graph would bake in come from static buffers refilled before each replay: the latents, timestep and prompt
embedding, the chunk's RoPE table, the sink-follow rotation and the ACG weight. The KV cache's index tensors (and
the CPU index mirror) are written eagerly after the replay. Cross-attention K/V are recomputed inside the graph from
the prompt buffer (~1% of a forward), so Scope's cross-attention cache is never baked in.

Graphs are keyed by the cache layout (a new chunk's first step rolls the window; later steps, the t=0 cache pass and
the prompt-switch re-cache rewrite its newest block) and the identity layer's structure. Everything else runs eager:
the first chunks (window still filling, ACG off), VACE, clothing/scene transitions (body tokens dropped), anchors.
"""

from __future__ import annotations

import gc
import logging
import time
import types

import torch

from . import identity as idm

logger = logging.getLogger(__name__)

_TYPESTR = {
    torch.bfloat16: ("<i2", True),  # no bfloat16 typestr: alias as int16, then view
    torch.float16: ("<f2", False),
    torch.float32: ("<f4", False),
    torch.float64: ("<f8", False),
    torch.complex64: ("<c8", False),
    torch.int64: ("<i8", False),
    torch.int32: ("<i4", False),
}


class _Mem:
    def __init__(self, t: torch.Tensor):
        es = t.element_size()
        self.__cuda_array_interface__ = {
            "shape": tuple(t.shape),
            "typestr": _TYPESTR[t.dtype][0],
            "data": (t.data_ptr(), False),
            "strides": tuple(s * es for s in t.stride()),
            "version": 2,
        }


def alias(t: torch.Tensor) -> torch.Tensor:
    """A tensor over t's memory that does not keep it allocated (same shape, strides, dtype).

    Used for what crosses a segment boundary at replay time (the eager steps' inputs and outputs, the forward's
    output). That memory belongs to the graphs' private pool, which stays reserved while any graph exists. The
    allocator may hand it to later captures; that is safe because segments and eager steps run strictly in order
    and every value is consumed before the next step that could overwrite it."""
    v = torch.as_tensor(_Mem(t), device=t.device)
    return v.view(t.dtype) if _TYPESTR[t.dtype][1] else v


class _Eager:
    __slots__ = ("fn", "ins", "outs")

    def __init__(self, fn, ins, outs):
        self.fn, self.ins, self.outs = fn, ins, outs

    def run(self) -> None:
        r = self.fn(*self.ins)
        for o, x in zip(self.outs, r if isinstance(r, tuple) else (r,)):
            o.copy_(x)


class Recorder:
    """IdentityState.graph while one forward is captured: the static per-call buffers the hooks read, and the
    [graph, eager, graph, ...] recording."""

    def __init__(self, pool, rope: torch.Tensor, sink_rot: torch.Tensor, w: torch.Tensor):
        self.pool = pool
        self.rope, self.sink_rot, self.w = rope, sink_rot, w
        self.items: list = []
        self.cur: torch.cuda.CUDAGraph | None = None
        self.cache_updates: list | None = None
        self.eager_steps = 0

    def begin(self) -> None:
        self.cur = torch.cuda.CUDAGraph()
        self.cur.capture_begin(pool=self.pool, capture_error_mode="thread_local")

    def cut(self) -> None:
        g, self.cur = self.cur, None
        g.capture_end()
        self.items.append(g)

    def abort(self) -> None:
        if self.cur is not None:
            try:
                self.cur.capture_end()
            except Exception:  # pragma: no cover - the capture is already invalid
                pass
            self.cur = None

    def eager(self, fn, ins) -> tuple:
        """End the segment, record `fn(*ins)` as an eager step, start the next segment, return static outputs."""
        self.cut()
        # one probe call outside capture for the outputs' shapes, strides and dtypes (the inputs hold stale data)
        probe = fn(*ins)
        probe = probe if isinstance(probe, tuple) else (probe,)
        specs = [(p.shape, p.stride(), p.dtype) for p in probe]
        del probe
        self.begin()
        outs = tuple(torch.empty_strided(s, st, dtype=dt, device=ins[0].device) for s, st, dt in specs)
        self.items.append(_Eager(fn, [alias(t) for t in ins], [alias(o) for o in outs]))
        self.eager_steps += 1
        return outs


class _NoCrossAttnCache(dict):
    """Cross-attention cache stand-in during capture: never initialised and stores nothing, so every layer
    computes its K/V from the prompt buffer inside the graph and frees them right after."""

    def __init__(self):
        super().__init__(is_init=False, k=None, v=None)

    def __setitem__(self, key, value):
        pass


class _Captured:
    __slots__ = ("x", "t", "ctx", "rope", "sink_rot", "w", "items", "out", "updates", "kv_ptrs", "segments",
                 "eager_steps", "replays")


class GraphRunner:
    """Wraps the generator model's `_forward_inference`: eligible calls replay a captured forward, others run
    eager. `enabled` can be flipped at any time (A/B tests)."""

    def __init__(self, generator, state: idm.IdentityState):
        self.gen = generator
        self.st = state
        self.model = generator.model  # CausalVaceWanModel in Scope 0.2.5 (or the bare CausalWanModel)
        self.base = getattr(self.model, "causal_wan_model", self.model)
        blocks = idm._main_blocks(generator)
        self.layers = len(blocks)
        self.sink_frames = int(blocks[0].self_attn.sink_size)
        self.head_dim = self.base.dim // self.base.num_heads
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.graphs: dict = {}
        self.failed: set = set()
        self.enabled = True
        self._warm = False
        self.stats = {"replays": 0, "eager": 0, "captures": 0, "capture_s": 0.0, "pool_mib": 0.0, "invalidated": 0}
        self.last_reason = ""
        if getattr(self.model, "_rtg_graph_orig", None) is None:
            self.model._rtg_graph_orig = self.model._forward_inference
        orig = self.model._rtg_graph_orig
        runner = self

        def _forward_inference(_self, x, t=None, context=None, seq_len=None, *args, **kwargs):
            return runner.forward(orig, x, t, context, seq_len, args, kwargs)

        self.model._forward_inference = types.MethodType(_forward_inference, self.model)

    # ------------------------------------------------------------------ call path
    def forward(self, orig, x, t, context, seq_len, args, kw):
        plan = self._plan(x, t, context, args, kw) if self.enabled else None
        if plan is None:
            self.stats["eager"] += 1
            return orig(x, t=t, context=context, seq_len=seq_len, *args, **kw)
        key, call = plan
        cap = self.graphs.get(key)
        kv = kw["kv_cache"]
        if cap is not None and cap.kv_ptrs != self._kv_ptrs(kv):
            # Scope rebuilt the KV cache (new shapes): every graph points at the old one
            self.reset()
            self.stats["invalidated"] += 1
            cap = None
        if cap is None:
            if key in self.failed:
                self.stats["eager"] += 1
                return orig(x, t=t, context=context, seq_len=seq_len, *args, **kw)
            try:
                cap = self._capture(orig, key, call, x, t, context, seq_len, kw)
            except Exception as e:
                self.failed.add(key)
                logger.warning(f"rtg-character: CUDA graph capture failed, this call shape runs eager: "
                               f"{type(e).__name__}: {e}")
                torch.cuda.synchronize()
                self.stats["eager"] += 1
                return orig(x, t=t, context=context, seq_len=seq_len, *args, **kw)
            self.graphs[key] = cap
        return self._replay(cap, call, x, t, context, kv)

    def _plan(self, x, t, context, args, kw):
        """(key, per-call values) when this forward can replay a graph, else None (and why, in last_reason)."""
        st, cfg = self.st, self.st.cfg

        def no(reason):
            self.last_reason = reason
            return None

        if args or kw.get("clip_fea") is not None or kw.get("y") is not None:
            return no("i2v inputs")
        if kw.get("vace_context") is not None:
            return no("vace")
        kv = kw.get("kv_cache")
        if kv is None or len(kv) != self.layers or kw.get("sink_recache_after_switch"):
            return no("cache")
        if not (torch.is_tensor(x) and x.dim() == 5 and x.shape[0] == 1 and torch.is_tensor(context)
                and torch.is_tensor(t)):
            return no("inputs")
        if not (st.wants_hook() and cfg.fast_rope and cfg.lean_kv and cfg.index_mirror):
            return no("identity path")
        if (st.n_anchor_frames or st.body_drop or st.acg_head_only or cfg.sink_region != "all"
                or cfg.acg_region != "all" or cfg.sink_body == "drop"):
            return no("identity structure")
        _, _, F, Hh, Ww = x.shape
        ph, pw = self.base.patch_size[1], self.base.patch_size[2]
        L = (Hh // ph) * (Ww // pw)
        n = F * L
        start = int(kw.get("current_start", 0) or 0)
        if start <= 0:
            return no("start")
        kv_size = int(kv[0]["k"].shape[1])
        ge, le = st.mirror.read(kv[0])
        if le != kv_size:
            return no("window filling")
        if st.mirror.read(kv[-1]) != (ge, le):
            return no("layers out of step")
        F0 = start // L
        p = max(0, F0 - cfg.sink_distance) if cfg.sink_mode == "follow" else 0
        w = st.acg_weight()
        # the timestep's dtype is not part of the key: denoising steps pass float32, the t=0 cache pass bf16 and
        # the prompt-switch re-cache int64, and the model's only use of t is a float cast (sinusoidal embedding),
        # so the graph reads a float64 buffer (integer timesteps 0-1000 are exact in every one of these dtypes)
        # strides of size-1 dims never address memory (the re-cache's latents differ from the denoiser's only in
        # the batch stride, and the model's first step, `for u in x`, drops that dim anyway)
        strides = tuple(s if d != 1 else 0 for d, s in zip(x.shape, x.stride()))
        key = (tuple(x.shape), strides, x.dtype, tuple(t.shape), tuple(context.shape), context.dtype,
               start + n - ge, le, kv_size, p > 0, w > 0)
        return key, (start, n, L, F0, p, w)

    @staticmethod
    def _kv_ptrs(kv) -> tuple:
        return (kv[0]["k"].data_ptr(), kv[0]["v"].data_ptr(), kv[-1]["k"].data_ptr(), kv[-1]["v"].data_ptr())

    def _load(self, cap: _Captured, call) -> None:
        start, n, L, F0, p, w = call
        _, _, F, Hh, Ww = cap.x.shape
        dev = cap.x.device
        cap.rope.copy_(idm.rope_table(self.base.freqs, F0, F, Hh // self.base.patch_size[1],
                                      Ww // self.base.patch_size[2], self.head_dim, dev))
        if p > 0:
            cap.sink_rot.copy_(idm.shift_rot(p, self.sink_frames, idm.temporal_dims(self.head_dim), dev))
        cap.w[0:1].fill_(w)  # float32(w) and float32(1 - w): what the eager blend multiplies by
        cap.w[1:2].fill_(1.0 - w)

    def _replay(self, cap: _Captured, call, x, t, context, kv):
        cap.x.copy_(x)
        cap.t.copy_(t)
        cap.ctx.copy_(context)
        self._load(cap, call)
        for item in cap.items:
            if isinstance(item, _Eager):
                item.run()
            else:
                item.replay()
        out = cap.out.clone()
        self._post(cap, call, kv)
        cap.replays += 1
        self.stats["replays"] += 1
        return out

    def _post(self, cap: _Captured, call, kv) -> None:
        """The index writes LongLive's _apply_cache_updates does after a non-recompute forward, and the mirror."""
        start, n = call[0], call[1]
        cur_end = start + n
        for i, le, recompute in cap.updates:
            if recompute:
                continue
            cache = kv[i]
            cache["global_end_index"].fill_(cur_end)
            cache["local_end_index"].fill_(le)
            self.st.mirror.record(cache, cur_end, le)

    # ------------------------------------------------------------------ capture
    def _warmup_stream(self, dev) -> None:
        """Initialise cuBLAS(Lt), cuDNN and flash-attn on the capture stream outside any capture."""
        if self._warm:
            return
        blk = idm._main_blocks(self.gen)[0]
        dim = self.base.dim
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            a = torch.zeros(1, 64, dim, device=dev, dtype=blk.ffn[0].weight.dtype)
            blk.ffn[2](blk.ffn[1](blk.ffn[0](a)))
            blk.self_attn.q(a)
            torch.nn.functional.layer_norm(a, (dim,))
            q = a.view(1, 64, self.base.num_heads, self.head_dim)
            try:
                from flash_attn import flash_attn_func

                flash_attn_func(q, q, q)
            except Exception:  # pragma: no cover
                pass
            pe = self.base.patch_embedding
            pe(torch.zeros(1, pe.in_channels, 1, 8, 8, device=dev, dtype=pe.weight.dtype))
        torch.cuda.synchronize()
        self._warm = True

    def _capture(self, orig, key, call, x, t, context, seq_len, kw) -> _Captured:
        t0 = time.perf_counter()
        dev = x.device
        self._warmup_stream(dev)
        start, n = call[0], call[1]
        cap = _Captured()
        cap.x = torch.empty_strided(x.size(), x.stride(), dtype=x.dtype, device=dev)
        cap.t = torch.empty(t.size(), dtype=torch.float64, device=dev)
        cap.ctx = torch.empty_strided(context.size(), context.stride(), dtype=context.dtype, device=dev)
        cap.rope = torch.empty((1, n, 1, self.head_dim // 2), dtype=torch.complex64, device=dev)
        cap.sink_rot = torch.empty((self.sink_frames, idm.temporal_dims(self.head_dim) // 2), dtype=torch.complex64,
                                   device=dev)
        cap.w = torch.zeros(2, dtype=torch.float32, device=dev)
        cap.replays = 0
        rec = Recorder(self.pool, cap.rope, cap.sink_rot, cap.w)
        kw2 = dict(kw)
        # cross-attention K/V computed inside the graph from the prompt buffer, never read from Scope's cache
        kw2["crossattn_cache"] = [_NoCrossAttnCache() for _ in range(self.layers)]
        reserved0 = torch.cuda.memory_reserved()
        torch.cuda.synchronize()
        gc.collect()
        st = self.st
        st.graph = rec
        try:
            with torch.cuda.stream(self.stream):
                rec.begin()
                try:
                    out = orig(cap.x, t=cap.t, context=cap.ctx, seq_len=seq_len, **kw2)
                    rec.cut()
                except BaseException:
                    rec.abort()
                    raise
        finally:
            st.graph = None
        torch.cuda.synchronize()
        if rec.cache_updates is None:
            raise RuntimeError("no cache update recorded")
        cap.items = rec.items
        cap.segments = sum(1 for i in rec.items if not isinstance(i, _Eager))
        cap.eager_steps = rec.eager_steps
        cap.out = alias(out)
        cap.updates = [(i, le, rc) for i, _ce, le, rc in rec.cache_updates]
        cap.kv_ptrs = self._kv_ptrs(kw["kv_cache"])
        del out, kw2
        dt = time.perf_counter() - t0
        self.stats["captures"] += 1
        self.stats["capture_s"] += dt
        self.stats["pool_mib"] += (torch.cuda.memory_reserved() - reserved0) / 2**20
        logger.info(f"rtg-character: captured a CUDA graph for {self._describe(key)} in {dt:.2f} s "
                    f"({cap.segments} segments, {cap.eager_steps} eager attention steps, "
                    f"+{(torch.cuda.memory_reserved() - reserved0) / 2**20:.0f} MiB reserved)")
        return cap

    @staticmethod
    def _describe(key) -> str:
        delta, shift = key[6], key[9]
        kind = "a chunk's first step (window roll)" if delta > 0 else "the rewrite (later steps, cache pass, re-cache)"
        return kind + ("" if shift else ", sink not yet shifted")

    # ------------------------------------------------------------------ housekeeping
    def reset(self) -> None:
        self.graphs.clear()
        self.failed.clear()

    def summary(self) -> dict:
        s = dict(self.stats)
        s["graphs"] = len(self.graphs)
        s["capture_s"] = round(s["capture_s"], 2)
        s["pool_mib"] = round(s["pool_mib"], 0)
        return s


def install_graphs(pipe, state: idm.IdentityState) -> GraphRunner:
    return GraphRunner(pipe.components.generator, state)
