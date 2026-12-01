"""Training-free identity layer for LongLive in Daydream Scope, modelled on Custom Forcing
(arXiv 2610.02914) and adapted to LongLive's [sink | local window] KV cache.

It hooks `CausalWanSelfAttention.forward` on every main transformer block. When nothing is active
the hook calls the original forward, so the stock pipeline is untouched. Pieces, each optional:

  anchors     Reference images of the character (the one source image, optionally gallery views
              derived from it). Each is encoded once with the Wan VAE (one latent frame), passed through
              the generator as a clean frame (t=0), and its per-layer K/V are kept *outside* LongLive's
              cache. Every self-attention call then attends over [anchors | sink | local window].
  positions   LongLive stores sink keys already rotated (RoPE) at frames 0..2 while queries move
              ~3 frames per chunk, so attention to the sink fades with distance (Phase 1 root cause).
              "follow" mode rotates the temporal RoPE band of the sink / anchor keys so they stay a fixed
              number of latent frames behind the current chunk. RoPE composes, so this is one complex
              multiply on the temporal band of those keys.
  DVA         Drift-adaptive value amplification: when the ArcFace similarity of decoded chunks to the
              reference drops below its baseline, the values of the reference anchors' subject tokens
              are scaled up (per-token, mask-weighted, EMA-smoothed). See `DriftController`.
  ACG         Anchor contrast guidance: attention over the anchor set and over the generated context
              are computed separately with their log-sum-exp, recombined exactly, and the anchor share
              is extrapolated with a norm clip (Custom Forcing eq. 9-13). No extra forward pass.
  gating      Anchors only at chosen denoising timesteps and/or in the cache passes.

Positions are in latent frames (1 latent frame = 4 video frames at 16 fps = 0.25 s).
"""

from __future__ import annotations

import json
import math
import types
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch


# --------------------------------------------------------------------------- config


@dataclass
class IdentityConfig:
    # Master switch. False = stock attention everywhere.
    enabled: bool = True
    # --- temporal positions ---
    # "abs": LongLive default; the sink stays at frames 0..2 (fades with distance).
    # "follow": the first sink frame stays `sink_distance` latent frames behind the current chunk start.
    sink_mode: str = "abs"
    sink_distance: int = 9  # 9 = directly behind LongLive's 9-frame local window
    # Which sink tokens carry identity: "all" (the whole start chunk) or "head" (head + hair tokens from
    # characters/<id>/head_tokens.npy). With "head", only those follow and form the ACG anchor set; the
    # body/background sink tokens stay at their stock positions ("keep", fading) or leave attention ("drop").
    sink_region: str = "all"
    sink_body: str = "keep"
    # Which sink tokens form the ACG anchor set: "all", or "head" (head + hair only; the rest of the sink
    # still follows and stays in attention as plain context). Needs head_tokens.npy for "head".
    acg_region: str = "all"
    # Anchors sit directly before the sink: before frame 0 in "abs" mode, or `anchor_distance`
    # frames behind the chunk start (minus the anchor count and `anchor_gap`) in "follow" mode.
    anchor_mode: str = "abs"
    anchor_distance: int = 9
    anchor_gap: int = 0
    # --- anchors ---
    anchors: str = ""  # comma-separated anchor names from the character package ("" = none)
    anchor_t: str = "all"  # denoising timesteps that see anchors, e.g. "750,500,250"; "all"
    anchor_in_cache_pass: bool = True  # also in the t=0 passes that write the KV cache
    anchor_drop_background: bool = False  # drop reference anchors' background tokens from attention
    subject_tau: float = 0.5  # token subject weight above which a token counts as subject
    # --- DVA (drift-adaptive value amplification) ---
    dva: bool = False
    dva_alpha: float = 10.0  # subject gain per unit of drift (divided by the number of reference anchors)
    dva_gmin: float = 1.0  # gain with zero drift
    dva_gmax: float = 3.0
    dva_bmax: float = 0.3  # drift cap (ArcFace cosine units)
    dva_lambda: float = 0.9  # EMA factor per chunk on the measured similarity
    dva_tbase: int = 3  # chunks 1..tbase set the baseline similarity; DVA starts after them
    dva_target: float = 0.0  # 0 = auto (baseline); otherwise a fixed target similarity
    dva_yaw_max: float = 30.0  # ignore measurements of turned heads (ArcFace drops with yaw)
    # --- ACG (anchor contrast guidance) ---
    acg: bool = False
    acg_kappa: float = 4.0
    acg_alpha: float = 0.25
    acg_tau: float = 2.5
    acg_tbase: int = 3
    acg_warm: int = 5  # chunks of linear warm-up of acg_alpha after acg_tbase
    acg_include_sink: bool = True  # treat LongLive's sink as part of the anchor set
    acg_in_cache_pass: bool = False
    # --- misc ---
    rope_table: int = 16384  # RoPE table length in latent frames (stock 1024 hard-cuts at ~4.2 min)
    force_hook: bool = False  # debug: run the hooked code path even when nothing is active
    # --- Phase 3 speed (hooked path only) ---
    # Interleaved A/B (bench/results.md, Phase 3): fast_rope -5%, index_mirror -2.5% (exact), both -7% per chunk
    fast_rope: bool = True  # complex64 RoPE with cached tables instead of LongLive's per-call float64 math
    index_mirror: bool = True  # CPU mirror of the KV-cache indices: no .item() GPU sync per layer
    lean_kv: bool = True  # build [sink | window] from cache views + the new keys (bit-identical, -2% per chunk)

    def active_features(self) -> bool:
        return self.enabled and (
            self.sink_mode != "abs" or bool(self.anchor_names()) or self.acg or self.force_hook
        )

    def anchor_names(self) -> list[str]:
        return [a.strip() for a in self.anchors.split(",") if a.strip()]

    def anchor_timesteps(self) -> set[int] | None:
        if self.anchor_t.strip().lower() in ("", "all"):
            return None
        return {int(t) for t in self.anchor_t.split(",") if t.strip()}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def build(cls, preset: str | None = None, overrides: list[str] | dict | None = None) -> "IdentityConfig":
        """Preset name (see PRESETS) plus `key=value` overrides (typed by the field)."""
        values: dict = {}
        if preset:
            if preset not in PRESETS:
                raise ValueError(f"unknown identity preset {preset!r}; known: {sorted(PRESETS)}")
            values.update(PRESETS[preset])
        if isinstance(overrides, dict):
            values.update(overrides)
        else:
            types_ = {f.name: f.type for f in fields(cls)}
            for item in overrides or []:
                key, _, raw = item.partition("=")
                key = key.strip()
                if key not in types_:
                    raise ValueError(f"unknown identity option {key!r}")
                t = str(types_[key])
                if "bool" in t:
                    val = raw.strip().lower() in ("1", "true", "yes", "on")
                elif "int" in t:
                    val = int(raw)
                elif "float" in t:
                    val = float(raw)
                else:
                    val = raw
                values[key] = val
        return cls(**values)


# Ablation ladder (Phase 2 plan a-e). Anchor names refer to characters/<id>/anchors/.
PRESETS: dict[str, dict] = {
    "stock": {"enabled": False},
    "rope_only": {"rope_table": 16384},  # stock attention, only the longer RoPE table (no 4.2 min hard cut)
    "hooked_noop": {"force_hook": True},  # equivalence test: hooked code path, nothing changed
    "sink_follow": {"sink_mode": "follow"},  # (b) alone
    "anchor1_abs": {"anchors": "source"},  # (a) alone, LongLive-style fixed positions
    "anchor1_follow": {"anchors": "source", "sink_mode": "follow", "anchor_mode": "follow"},  # (a)+(b)
    "anchor4_follow": {
        "anchors": "source,v01_three_quarter_left,v02_three_quarter_right,e01_smile_teeth",
        "sink_mode": "follow",
        "anchor_mode": "follow",
    },
    "anchor1_dva": {"anchors": "source", "sink_mode": "follow", "anchor_mode": "follow", "dva": True},
    "anchor1_dva_acg": {
        "anchors": "source", "sink_mode": "follow", "anchor_mode": "follow", "dva": True, "acg": True,
    },
    "anchor1_acg": {"anchors": "source", "sink_mode": "follow", "anchor_mode": "follow", "acg": True},
    # no extra anchor: ACG on LongLive's own sink (the start chunk, frame 0 = the character image)
    "sink_acg": {"sink_mode": "follow", "acg": True},
    # (e) timestep gating: identity steering (anchors + ACG) only at the later denoising steps
    "anchor1_acg_late": {
        "anchors": "source", "sink_mode": "follow", "anchor_mode": "follow", "acg": True, "anchor_t": "750,500,250",
    },
    "sink_acg_late": {"sink_mode": "follow", "acg": True, "anchor_t": "750,500,250"},
    # ACG also in the t=0 passes that write the KV cache, so the cached context carries the steer
    "sink_acg_cache": {"sink_mode": "follow", "acg": True, "acg_in_cache_pass": True},
    # identity from the head + hair only: body, clothing and background are free to follow prompts
    "head_acg_cache": {"sink_mode": "follow", "acg": True, "acg_in_cache_pass": True, "sink_region": "head"},
    "head_acg_cache_drop": {
        "sink_mode": "follow", "acg": True, "acg_in_cache_pass": True, "sink_region": "head", "sink_body": "drop",
    },
    # whole start chunk follows (stable for 10 min like sink_acg_cache), ACG boosts only the head + hair
    # (less pull back to the start pose); clothing/scene changes via the pipeline's transition window
    "hybrid_acg_cache": {"sink_mode": "follow", "acg": True, "acg_in_cache_pass": True, "acg_region": "head"},
}


# --------------------------------------------------------------------------- RoPE helpers


def temporal_dims(head_dim: int) -> int:
    """Real dims of the temporal RoPE band in Wan's 3-D RoPE (t, h, w split of head_dim/2 complex)."""
    c = head_dim // 2
    return 2 * (c - 2 * (c // 3))


def rope_shift_frames(k: torch.Tensor, pos, frame_seqlen: int, theta: float = 10000.0) -> torch.Tensor:
    """Rotate the temporal RoPE band of already-rotated keys by `pos` latent frames.

    k: [B, n_frames * frame_seqlen, H, D]. pos: int, or one int per frame. Returns a new tensor.
    Equivalent to re-applying Wan's causal RoPE with start_frame + pos (RoPE rotations compose).
    """
    B, S, H, D = k.shape
    return apply_shift(k, shift_rot(pos, S // frame_seqlen, temporal_dims(D), k.device, theta), frame_seqlen)


def shift_rot(pos, nf: int, td: int, device, theta: float = 10000.0) -> torch.Tensor:
    """[nf, td/2] complex64 rotation of the temporal RoPE band by `pos` frames (see rope_shift_frames)."""
    pos_t = torch.as_tensor(pos, dtype=torch.float64, device=device).reshape(-1)
    if pos_t.numel() == 1 and nf != 1:
        pos_t = pos_t.expand(nf)
    inv = 1.0 / torch.pow(theta, torch.arange(0, td, 2, dtype=torch.float64, device=device) / td)
    ang = pos_t[:, None] * inv[None]  # [nf, td/2]
    return torch.polar(torch.ones_like(ang), ang).to(torch.complex64)


def apply_shift(k: torch.Tensor, rot: torch.Tensor, frame_seqlen: int) -> torch.Tensor:
    B, S, H, D = k.shape
    nf = S // frame_seqlen
    td = temporal_dims(D)
    kt = k[..., :td].float().reshape(B, nf, frame_seqlen, H, td // 2, 2)
    kc = torch.view_as_complex(kt) * rot[None, :, None, None, :]
    kt = torch.view_as_real(kc).reshape(B, S, H, td).to(k.dtype)
    return torch.cat([kt, k[..., td:]], dim=-1)


def extend_rope_table(generator, n: int) -> int:
    """Replace the model's RoPE table with an n-position one (stock: 1024 = ~4.2 min, then a hard cut)."""
    model = generator.model
    base = getattr(model, "causal_wan_model", model)
    d = base.dim // base.num_heads

    def rope_params(max_seq_len, dim, theta=10000):
        freqs = torch.outer(
            torch.arange(max_seq_len),
            1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
        )
        return torch.polar(torch.ones_like(freqs), freqs)

    old = base.freqs
    if old.shape[0] >= n:
        return old.shape[0]
    new = torch.cat(
        [rope_params(n, d - 4 * (d // 6)), rope_params(n, 2 * (d // 6)), rope_params(n, 2 * (d // 6))], dim=1
    )
    # identical values on the shared prefix: only the table length changes
    assert torch.allclose(new[: old.shape[0]].to(old.device), old)
    base.freqs = new.to(old.device)
    return n


_ROPE_TABLES: dict = {}
ROPE_TABLE_CAP = 16  # start frames only grow, so old tables never come back (each 1-4 MB)


def fast_rope(x: torch.Tensor, grid_sizes, freqs: torch.Tensor, start_frame: int) -> torch.Tensor:
    """Wan 3-D RoPE for [B, f*h*w, H, D] tokens starting at latent frame `start_frame`, in complex64 with the
    rotation table cached per (start, f, h, w). LongLive's causal_rope_apply recomputes the table and does the
    math in float64 on every call (FP64 runs at 1/64 rate on GeForce cards)."""
    f, h, w = (int(v) for v in grid_sizes[0].tolist())
    B, S, H, D = x.shape
    assert S == f * h * w, (S, f, h, w)
    return apply_rope(x, rope_table(freqs, start_frame, f, h, w, D, x.device))


def rope_table(freqs: torch.Tensor, start_frame: int, f: int, h: int, w: int, D: int, device) -> torch.Tensor:
    """[1, f*h*w, 1, D/2] complex64 RoPE rotation for a block starting at latent frame `start_frame` (cached)."""
    S = f * h * w
    key = (start_frame, f, h, w, freqs.data_ptr(), device)
    rot = _ROPE_TABLES.get(key)
    if rot is None:
        c = D // 2
        ft, fh, fw = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        rot = (
            torch.cat(
                [
                    ft[start_frame : start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    fh[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    fw[:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(1, S, 1, c)
            .to(device=device, dtype=torch.complex64)
        )
        if len(_ROPE_TABLES) > ROPE_TABLE_CAP:
            _ROPE_TABLES.clear()
        _ROPE_TABLES[key] = rot
    return rot


def apply_rope(x: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    B, S, H, D = x.shape
    xc = torch.view_as_complex(x.float().reshape(B, S, H, D // 2, 2))
    return torch.view_as_real(xc * rot).flatten(3).to(x.dtype)


class IndexMirror:
    """CPU copy of each KV cache's (global_end_index, local_end_index). LongLive reads both with .item() in
    every layer of every forward (300 GPU syncs per chunk), which stops the CPU from queueing work ahead.
    Entries are trusted only while the index tensors are the same objects at the same version, i.e. nothing
    but our recorded update touched them (cache resets replace or refill them and invalidate the entry)."""

    def __init__(self):
        self.entries: dict[int, tuple] = {}
        self.hits = 0
        self.misses = 0

    def read(self, cache: dict) -> tuple[int, int]:
        g, l = cache["global_end_index"], cache["local_end_index"]
        e = self.entries.get(id(cache))
        if e is not None and e[0] is g and e[1] == g._version and e[2] is l and e[3] == l._version:
            self.hits += 1
            return e[4], e[5]
        self.misses += 1
        ge, le = int(g.item()), int(l.item())
        self.entries[id(cache)] = (g, g._version, l, l._version, ge, le)
        return ge, le

    def record(self, cache: dict, ge: int, le: int) -> None:
        g, l = cache["global_end_index"], cache["local_end_index"]
        self.entries[id(cache)] = (g, g._version, l, l._version, ge, le)


def wrap_cache_updates(model, mirror: IndexMirror, state: "IdentityState | None" = None) -> None:
    """Replace LongLive's _apply_cache_updates (Scope 0.2.5) with an equivalent that also records the indices it
    writes, so the next forward needs no GPU read, and skips layers the hooked attention already wrote during the
    forward (`_lean_forward`). tests/kv_update_check.py pins it to Scope's version.
    While a CUDA graph is being captured (graphs.py) only the K/V data movement is recorded: the index writes
    would bake this call's positions into the graph, so the runner writes them (and the mirror) after each replay."""
    base = getattr(model, "causal_wan_model", model)
    base._rtg_state = state
    base._rtg_mirror = mirror
    if hasattr(base, "_rtg_orig_apply"):
        return
    base._rtg_orig_apply = base._apply_cache_updates

    def _apply(self, kv_cache, cache_update_infos, **kwargs):
        apply_kv_updates(kv_cache, cache_update_infos)
        st = getattr(self, "_rtg_state", None)
        g = st.graph if st is not None else None
        if g is not None:
            g.cache_updates = [(i, int(ce), int(le), False if info is None else bool(info.get("is_recompute", False)))
                               for i, (ce, le, info) in cache_update_infos]
            return
        m = getattr(self, "_rtg_mirror", None)
        for block_index, (current_end, local_end_index, info) in cache_update_infos:
            is_recompute = False if info is None else info.get("is_recompute", False)
            if not is_recompute:
                cache = kv_cache[block_index]
                cache["global_end_index"].fill_(current_end)
                cache["local_end_index"].fill_(local_end_index)
                if m is not None:
                    m.record(cache, int(current_end), int(local_end_index))

    base._apply_cache_updates = types.MethodType(_apply, base)


def apply_kv_updates(kv_cache, cache_update_infos) -> None:
    """The K/V part of LongLive's `_apply_cache_updates` (Scope 0.2.5), without the index writes."""
    for block_index, (_current_end, _local_end_index, info) in cache_update_infos:
        if info is None or info.get("applied"):
            continue
        cache = kv_cache[block_index]
        ws = info.get("write_start_index", info["local_start_index"])
        we = info.get("write_end_index", info["local_end_index"])
        if info["action"] == "roll_and_insert":
            s, r, ev = info["sink_tokens"], info["num_rolled_tokens"], info["num_evicted_tokens"]
            cache["k"][:, s : s + r] = cache["k"][:, s + ev : s + ev + r].clone()
            cache["v"][:, s : s + r] = cache["v"][:, s + ev : s + ev + r].clone()
        if we > ws and info["new_k"].shape[1] == we - ws:
            cache["k"][:, ws:we] = info["new_k"]
            cache["v"][:, ws:we] = info["new_v"]


# --------------------------------------------------------------------------- attention kernels


def _attn(q, k, v):
    from scope.core.pipelines.wan2_1.modules.attention import attention

    return attention(q, k, v)


_SAGE = None


def _attn_lse(q, k, v):
    """Attention + natural-log LSE. q,k,v: [B, L, H, D]. Returns (out [B, Lq, H, D], lse [B, H, Lq])."""
    global _SAGE
    if _SAGE is None:
        try:
            from sageattention import sageattn

            _SAGE = sageattn
        except Exception:  # pragma: no cover
            _SAGE = False
    if _SAGE:
        out, lse = _SAGE(q, k, v, tensor_layout="NHD", is_causal=False, return_lse=True)
        return out, lse.float()
    from flash_attn import flash_attn_func

    out, lse, _ = flash_attn_func(q, k, v, return_attn_probs=True)
    return out, lse.float()


def _attn_lse_pair(q, kA, vA, kG, vG):
    """ACG's two attentions (anchor set, generated context), as one eager step between graph segments."""
    zA, lA = _attn_lse(q, kA, vA)
    zG, lG = _attn_lse(q, kG, vG)
    return zA, lA, zG, lG


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [B, C, H, W] (reflect-padded)."""
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).to(x.dtype)
    c = x.shape[1]
    x = torch.nn.functional.pad(x, (r, r, r, r), mode="reflect")
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _cat(a, b):
    if a.shape[1] == 0:
        return b
    if b.shape[1] == 0:
        return a
    return torch.cat([a, b], dim=1)


# --------------------------------------------------------------------------- state


class IdentityState:
    """Shared by all hooked attention modules of one pipeline."""

    def __init__(self, cfg: IdentityConfig):
        self.cfg = cfg
        self.anchor_k: list[torch.Tensor] | None = None  # per layer [1, Na*L, H, D], temporal position 0
        self.anchor_v: list[torch.Tensor] | None = None
        self.anchor_names: list[str] = []
        self.anchor_is_ref: list[bool] = []
        self.n_anchor_frames = 0
        self.frame_seqlen = 0
        self.token_w: torch.Tensor | None = None  # [Na*L] subject weight per anchor token (0 = background)
        self.keep_idx: torch.Tensor | None = None  # anchor tokens kept in attention (background drop)
        self.gain: torch.Tensor | None = None  # [1, Na*L, 1, 1] value gain (DVA); None = 1
        self.timestep: int = 1000
        self.chunk_index = 0
        self.bypass = False
        self._anchor_ts = cfg.anchor_timesteps()
        self.head_idx: torch.Tensor | None = None  # sink token indices of the head + hair (sink_region "head")
        self.body_idx: torch.Tensor | None = None
        self.sink_tokens = 0
        self.body_drop = False  # transient: drop the body/background sink tokens (clothing/scene transition)
        # from the start image's person mask (anchors/source_tokens.npy): the non-head sink tokens split into the
        # person's body and the background. A scene transition can drop only the background (drop_keep = body)
        self.person_body_idx: torch.Tensor | None = None
        self.background_idx: torch.Tensor | None = None
        self.drop_keep: torch.Tensor | None = None  # non-head tokens kept while body_drop is on (None = drop all)
        # Option (off): once the body tokens have been re-anchored on generated frames (refresh_body_sink), ACG
        # boosts only the start image's head + hair. Tested from the research report's item 12 (p4p_acghead):
        # the sweater grain stayed (3/3) and the body drifted toward the background's colour, so ACG was holding
        # the body's colour, not amplifying the grain.
        self.acg_head_after_refresh = False
        self.acg_head_only = False
        self.mirror = IndexMirror()
        # set by graphs.GraphRunner only while it captures a forward: static per-call tables, the eager-step
        # recorder (SageAttention runs between graph segments) and the cache-update record
        self.graph = None
        self.kv_write_now = True  # each layer writes its K/V cache right after its attention (see _lean_forward)

    # ---- gating
    def wants_hook(self) -> bool:
        return (not self.bypass) and self.cfg.active_features()

    def in_cache_pass(self) -> bool:
        return self.timestep == 0

    def steer_on(self) -> bool:
        """Timestep gating of the identity *steering* (anchors and ACG). The sink re-positioning is a
        positional fix and always applies."""
        if self.in_cache_pass():
            return self.cfg.anchor_in_cache_pass
        return self._anchor_ts is None or self.timestep in self._anchor_ts

    def anchors_on(self) -> bool:
        if self.anchor_k is None or self.n_anchor_frames == 0:
            return False
        return self.steer_on()

    def acg_weight(self) -> float:
        if self.in_cache_pass() and not self.cfg.acg_in_cache_pass:
            return 0.0
        if not self.steer_on():
            return 0.0
        return self.acg_weight_at(self.chunk_index)

    def acg_weight_at(self, chunk: int) -> float:
        cfg = self.cfg
        if not cfg.acg:
            return 0.0
        t = chunk - cfg.acg_tbase
        if t < 0:
            return 0.0
        return cfg.acg_alpha * (min(1.0, (t + 1) / cfg.acg_warm) if cfg.acg_warm > 0 else 1.0)

    # ---- anchors
    def anchor_positions(self, F: int) -> list[int]:
        cfg = self.cfg
        n = self.n_anchor_frames
        if cfg.anchor_mode == "follow":
            base = max(0, F - cfg.anchor_distance) - cfg.anchor_gap
        else:
            base = -cfg.anchor_gap
        return [base - n + j for j in range(n)]

    def anchor_kv(self, layer: int, F: int):
        L = self.frame_seqlen
        k = rope_shift_frames(self.anchor_k[layer], self.anchor_positions(F), L)
        v = self.anchor_v[layer]
        if self.gain is not None:
            v = (v.float() * self.gain).to(v.dtype)
        if self.keep_idx is not None:
            k = k.index_select(1, self.keep_idx)
            v = v.index_select(1, self.keep_idx)
        return k, v

    def set_subject_gain(self, G: float) -> None:
        """Mean subject gain G on the reference anchors' subject tokens (mask-weighted), 1 elsewhere."""
        if self.token_w is None or abs(G - 1.0) < 1e-4:
            self.gain = None
            return
        w = self.token_w
        subj = w > self.cfg.subject_tau
        g = torch.ones_like(w)
        if subj.any():
            # per anchor frame: weights normalised to mean 1 over its subject tokens (Custom Forcing eq. 7)
            L = self.frame_seqlen
            for j in range(self.n_anchor_frames):
                sl = slice(j * L, (j + 1) * L)
                m = subj[sl]
                if not self.anchor_is_ref[j] or not m.any():
                    continue
                wj = w[sl]
                norm = wj[m] / wj[m].mean()
                gj = torch.ones_like(wj)
                gj[m] = 1.0 + (G - 1.0) * norm
                g[sl] = gj
        self.gain = g.view(1, -1, 1, 1)

    # ---- the attention itself
    def attend(self, layer, q, k_sink, v_sink, k_loc, v_loc, F: int, L: int):
        cfg = self.cfg
        p = max(0, F - cfg.sink_distance) if cfg.sink_mode == "follow" else 0
        drop_body = self.body_drop or cfg.sink_body == "drop"
        head_set = cfg.sink_region == "head" or cfg.acg_region == "head" or self.acg_head_only
        if (self.head_idx is not None and k_sink.shape[1] == self.sink_tokens
                and (head_set or drop_body)):
            # split the sink into head + hair tokens and body/background tokens
            kh, vh = k_sink.index_select(1, self.head_idx), v_sink.index_select(1, self.head_idx)
            kb, vb = k_sink.index_select(1, self.body_idx), v_sink.index_select(1, self.body_idx)
            if p > 0:
                kh = rope_shift_frames(kh, p, kh.shape[1])
                if cfg.sink_region != "head":  # whole start chunk follows; with "head" the body fades
                    kb = rope_shift_frames(kb, p, kb.shape[1])
            if head_set:
                # identity (ACG anchor) set = head + hair; body tokens, unless dropped, are plain context
                k_sink, v_sink = kh, vh
                if not drop_body:
                    k_loc, v_loc = _cat(kb, k_loc), _cat(vb, v_loc)
            elif drop_body and self.drop_keep is not None:
                # scene change: only the background leaves; the body keeps its anchor (dropping it too for the
                # window let the sweater's texture harden, p4n/p4r)
                kk, vk = k_sink.index_select(1, self.drop_keep), v_sink.index_select(1, self.drop_keep)
                if p > 0:
                    kk = rope_shift_frames(kk, p, kk.shape[1])
                k_sink, v_sink = _cat(kh, kk), _cat(vh, vk)
            else:
                # whole-sink identity set, minus the body while a clothing/scene transition runs
                k_sink, v_sink = (kh, vh) if drop_body else (_cat(kh, kb), _cat(vh, vb))
        elif p > 0 and k_sink.shape[1] > 0:
            g = self.graph
            # graph capture: the rotation for this call's p comes from a buffer the runner refills per call
            k_sink = apply_shift(k_sink, g.sink_rot, L) if g is not None else rope_shift_frames(k_sink, p, L)
        use_a = self.anchors_on()
        w = self.acg_weight()
        if use_a:
            k_a, v_a = self.anchor_kv(layer, F)
        else:
            k_a, v_a = k_sink[:, :0], v_sink[:, :0]
        if w <= 0.0:
            return self._attend_plain(q, _cat(_cat(k_a, k_sink), k_loc), _cat(_cat(v_a, v_sink), v_loc))
        if cfg.acg_include_sink:
            # anchor set = reference anchors (if any) + LongLive's sink; with no anchors this is
            # "sink ACG": the start chunk itself is the identity reference
            kA, vA, kG, vG = _cat(k_a, k_sink), _cat(v_a, v_sink), k_loc, v_loc
        else:
            kA, vA, kG, vG = k_a, v_a, _cat(k_sink, k_loc), _cat(v_sink, v_loc)
        if kA.shape[1] == 0 or kG.shape[1] == 0:
            return self._attend_plain(q, _cat(kA, kG), _cat(vA, vG))
        g = self.graph
        if g is not None:
            zA, lA, zG, lG = g.eager(_attn_lse_pair, (q, kA, vA, kG, vG))
        else:
            zA, lA = _attn_lse(q, kA, vA)
            zG, lG = _attn_lse(q, kG, vG)
        m = torch.sigmoid(lA - lG).transpose(1, 2).unsqueeze(-1)  # anchor share, [B, Lq, H, 1]
        zA, zG = zA.float(), zG.float()
        zP = zG + m * (zA - zG)  # == attention over A u G (eq. 10)
        zE = zP + (cfg.acg_kappa - 1.0) * (zP - zG)  # eq. 11
        nP = zP.abs().sum(-1, keepdim=True)
        nE = zE.abs().sum(-1, keepdim=True).clamp_min(1e-6)
        clip = torch.clamp(cfg.acg_tau * nP / nE, max=1.0)  # eq. 12 norm clip
        if g is not None:  # w and 1 - w from the runner's buffer (the same float32 values as the scalars below)
            return (g.w[0:1] * clip * zE + g.w[1:2] * zP).to(q.dtype)
        return (w * clip * zE + (1.0 - w) * zP).to(q.dtype)

    def _attend_plain(self, q, k, v):
        g = self.graph
        if g is not None:
            return g.eager(_attn, (q, k, v))[0]
        return _attn(q, k, v)


# --------------------------------------------------------------------------- the hook


def _hooked_forward(
    self,
    x,
    seq_lens,
    grid_sizes,
    freqs,
    block_mask,
    kv_cache=None,
    current_start=0,
    cache_start=None,
    sink_recache_after_switch=False,
):
    st: IdentityState | None = getattr(self, "_rtg", None)
    if kv_cache is None or st is None or not st.wants_hook():
        return self._rtg_orig(
            x, seq_lens, grid_sizes, freqs, block_mask, kv_cache, current_start, cache_start,
            sink_recache_after_switch,
        )
    from scope.core.pipelines.longlive.modules.causal_model import causal_rope_apply

    # ---- stock LongLive (Scope 0.2.5) cache update, unchanged ----
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)

    frame_seqlen = math.prod(grid_sizes[0][1:]).item()
    current_start_frame = current_start // frame_seqlen
    if st.graph is not None:  # graph capture: this call's RoPE table comes from the runner's buffer
        roped_query = apply_rope(q, st.graph.rope).type_as(v)
        roped_key = apply_rope(k, st.graph.rope).type_as(v)
    elif st.cfg.fast_rope:
        roped_query = fast_rope(q, grid_sizes, freqs, current_start_frame).type_as(v)
        roped_key = fast_rope(k, grid_sizes, freqs, current_start_frame).type_as(v)
    else:
        roped_query = causal_rope_apply(q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
        roped_key = causal_rope_apply(k, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)

    current_end = current_start + roped_query.shape[1]
    sink_tokens = self.sink_size * frame_seqlen
    kv_cache_size = kv_cache["k"].shape[1]
    num_new_tokens = roped_query.shape[1]
    if st.cfg.index_mirror:
        global_end, local_end_prev = st.mirror.read(kv_cache)
    else:
        global_end = kv_cache["global_end_index"].item()
        local_end_prev = kv_cache["local_end_index"].item()
    is_recompute = current_end <= global_end and current_start > 0
    if st.cfg.lean_kv:
        return _lean_forward(self, st, roped_query, roped_key, v, kv_cache, current_start, current_end,
                             current_start_frame, frame_seqlen, sink_tokens, kv_cache_size, num_new_tokens,
                             global_end, local_end_prev, is_recompute, sink_recache_after_switch)
    if (
        self.local_attn_size != -1
        and current_end > global_end
        and num_new_tokens + local_end_prev > kv_cache_size
    ):
        num_evicted_tokens = num_new_tokens + local_end_prev - kv_cache_size
        num_rolled_tokens = local_end_prev - num_evicted_tokens - sink_tokens
        local_end_index = local_end_prev + current_end - global_end - num_evicted_tokens
        local_start_index = local_end_index - num_new_tokens
        temp_k = kv_cache["k"].clone()
        temp_v = kv_cache["v"].clone()
        temp_k[:, sink_tokens : sink_tokens + num_rolled_tokens] = temp_k[
            :, sink_tokens + num_evicted_tokens : sink_tokens + num_evicted_tokens + num_rolled_tokens
        ].clone()
        temp_v[:, sink_tokens : sink_tokens + num_rolled_tokens] = temp_v[
            :, sink_tokens + num_evicted_tokens : sink_tokens + num_evicted_tokens + num_rolled_tokens
        ].clone()
        write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
        if sink_recache_after_switch:
            write_start_index = local_start_index
        roped_offset = max(0, write_start_index - local_start_index)
        write_len = max(0, local_end_index - write_start_index)
        if write_len > 0:
            temp_k[:, write_start_index:local_end_index] = roped_key[:, roped_offset : roped_offset + write_len]
            temp_v[:, write_start_index:local_end_index] = v[:, roped_offset : roped_offset + write_len]
        cache_update_info = {
            "action": "roll_and_insert",
            "sink_tokens": sink_tokens,
            "num_rolled_tokens": num_rolled_tokens,
            "num_evicted_tokens": num_evicted_tokens,
            "local_start_index": local_start_index,
            "local_end_index": local_end_index,
            "write_start_index": write_start_index,
            "write_end_index": local_end_index,
            "new_k": roped_key[:, roped_offset : roped_offset + write_len],
            "new_v": v[:, roped_offset : roped_offset + write_len],
            "current_end": current_end,
            "is_recompute": is_recompute,
        }
    else:
        local_end_index = local_end_prev + current_end - global_end
        local_start_index = local_end_index - num_new_tokens
        temp_k = kv_cache["k"].clone()
        temp_v = kv_cache["v"].clone()
        write_start_index = max(local_start_index, sink_tokens) if is_recompute else local_start_index
        if sink_recache_after_switch:
            write_start_index = local_start_index
        roped_offset = max(0, write_start_index - local_start_index)
        write_len = max(0, local_end_index - write_start_index)
        if write_len > 0:
            temp_k[:, write_start_index:local_end_index] = roped_key[:, roped_offset : roped_offset + write_len]
            temp_v[:, write_start_index:local_end_index] = v[:, roped_offset : roped_offset + write_len]
        cache_update_info = {
            "action": "direct_insert",
            "local_start_index": local_start_index,
            "local_end_index": local_end_index,
            "write_start_index": write_start_index,
            "write_end_index": local_end_index,
            "new_k": roped_key[:, roped_offset : roped_offset + write_len],
            "new_v": v[:, roped_offset : roped_offset + write_len],
            "current_end": current_end,
            "is_recompute": is_recompute,
        }

    # ---- stock key selection: [sink | local window] ----
    empty = temp_k[:, :0]
    if sink_tokens > 0:
        local_budget = self.max_attention_size - sink_tokens
        k_sink, v_sink = temp_k[:, :sink_tokens], temp_v[:, :sink_tokens]
        if local_budget > 0:
            lsw = max(sink_tokens, local_end_index - local_budget)
            k_loc, v_loc = temp_k[:, lsw:local_end_index], temp_v[:, lsw:local_end_index]
        else:
            k_loc, v_loc = empty, temp_v[:, :0]
    else:
        ws = max(0, local_end_index - self.max_attention_size)
        k_sink, v_sink = empty, temp_v[:, :0]
        k_loc, v_loc = temp_k[:, ws:local_end_index], temp_v[:, ws:local_end_index]

    # ---- identity layer ----
    x = st.attend(self._rtg_layer, roped_query, k_sink, v_sink, k_loc, v_loc, current_start_frame, frame_seqlen)

    x = x.flatten(2)
    x = self.o(x)
    return x, (current_end, local_end_index, cache_update_info)


def _lean_forward(self, st, roped_query, roped_key, v, kv_cache, current_start, current_end, current_start_frame,
                  frame_seqlen, sink_tokens, kv_cache_size, num_new_tokens, global_end, local_end_prev,
                  is_recompute, sink_recache_after_switch):
    """Same indices and cache update as the stock path, but the attention keys/values are assembled from views
    of the cache plus the new tokens instead of cloning, rolling and re-inserting the whole cache in every
    layer. Values are identical to the stock `temp_k` construction."""
    roll = (
        self.local_attn_size != -1
        and current_end > global_end
        and num_new_tokens + local_end_prev > kv_cache_size
    )
    if roll:
        evicted = num_new_tokens + local_end_prev - kv_cache_size
        rolled = local_end_prev - evicted - sink_tokens
        local_end_index = local_end_prev + current_end - global_end - evicted
    else:
        evicted = rolled = 0
        local_end_index = local_end_prev + current_end - global_end
    local_start_index = local_end_index - num_new_tokens
    write_start = max(local_start_index, sink_tokens) if is_recompute else local_start_index
    if sink_recache_after_switch:
        write_start = local_start_index
    roped_offset = max(0, write_start - local_start_index)
    write_len = max(0, local_end_index - write_start)
    new_k = roped_key[:, roped_offset : roped_offset + write_len]
    new_v = v[:, roped_offset : roped_offset + write_len]
    ck, cv = kv_cache["k"], kv_cache["v"]

    def span(a: int, b: int):
        """temp[a:b] of the stock path: new tokens over the write range, rolled cache over [sink, sink+rolled),
        the original cache elsewhere."""
        ks, vs = [], []
        pos = a
        while pos < b:
            if write_len > 0 and write_start <= pos < local_end_index:
                e = min(b, local_end_index)
                o = pos - write_start
                ks.append(new_k[:, o : o + e - pos])
                vs.append(new_v[:, o : o + e - pos])
            elif roll and sink_tokens <= pos < sink_tokens + rolled:
                e = min(b, sink_tokens + rolled)
                if write_len > 0 and pos < write_start < e:
                    e = write_start
                ks.append(ck[:, pos + evicted : e + evicted])
                vs.append(cv[:, pos + evicted : e + evicted])
            else:
                e = b
                for bound in (write_start if write_len > 0 else None, sink_tokens if roll else None,
                              (sink_tokens + rolled) if roll else None):
                    if bound is not None and pos < bound < e:
                        e = bound
                ks.append(ck[:, pos:e])
                vs.append(cv[:, pos:e])
            pos = e
        if not ks:
            return ck[:, :0], cv[:, :0]
        if len(ks) == 1:
            return ks[0], vs[0]
        return torch.cat(ks, dim=1), torch.cat(vs, dim=1)

    if sink_tokens > 0:
        k_sink, v_sink = span(0, sink_tokens)
        local_budget = self.max_attention_size - sink_tokens
        if local_budget > 0:
            k_loc, v_loc = span(max(sink_tokens, local_end_index - local_budget), local_end_index)
        else:
            k_loc, v_loc = ck[:, :0], cv[:, :0]
    else:
        k_sink, v_sink = ck[:, :0], cv[:, :0]
        k_loc, v_loc = span(max(0, local_end_index - self.max_attention_size), local_end_index)

    if roll:
        info = {
            "action": "roll_and_insert", "sink_tokens": sink_tokens, "num_rolled_tokens": rolled,
            "num_evicted_tokens": evicted, "local_start_index": local_start_index,
            "local_end_index": local_end_index, "write_start_index": write_start, "write_end_index": local_end_index,
            "new_k": new_k, "new_v": new_v, "current_end": current_end, "is_recompute": is_recompute,
        }
    else:
        info = {
            "action": "direct_insert", "local_start_index": local_start_index, "local_end_index": local_end_index,
            "write_start_index": write_start, "write_end_index": local_end_index, "new_k": new_k, "new_v": new_v,
            "current_end": current_end, "is_recompute": is_recompute,
        }
    x = st.attend(self._rtg_layer, roped_query, k_sink, v_sink, k_loc, v_loc, current_start_frame, frame_seqlen)
    if st.kv_write_now or st.graph is not None:
        # write this layer's K/V into its cache now instead of after the last layer (no other layer reads this cache
        # and this layer's reads are done; the indices are still written at the end). The new K/V are freed here
        # instead of 30 layers' worth (~0.4 GB) staying alive to the end of the forward: lower eager peak, smaller
        # graph pool. tests/graph_check.py compares it with the deferred write (bit-identical)
        apply_kv_updates([kv_cache], [(0, (current_end, local_end_index, info))])
        info = {"action": info["action"], "is_recompute": is_recompute, "applied": True}
    x = x.flatten(2)
    x = self.o(x)
    return x, (current_end, local_end_index, info)


def _main_blocks(generator):
    model = generator.model
    blocks = getattr(model, "blocks", None)
    if blocks is None and hasattr(model, "causal_wan_model"):
        blocks = model.causal_wan_model.blocks
    return blocks


def install_hooks(generator, state: IdentityState) -> int:
    """Hook every main block's self-attention and the generator's forward (to see the timestep)."""
    blocks = _main_blocks(generator)
    for i, blk in enumerate(blocks):
        attn = blk.self_attn
        if not hasattr(attn, "_rtg_orig"):
            attn._rtg_orig = attn.forward
            attn.forward = types.MethodType(_hooked_forward, attn)
        attn._rtg = state
        attn._rtg_layer = i
    if not hasattr(generator, "_rtg_orig_forward"):
        generator._rtg_orig_forward = generator.forward

        def forward(self, *args, **kwargs):
            t = kwargs.get("timestep")
            st = getattr(self, "_rtg", None)
            if st is not None and t is not None:
                st.timestep = int(t.flatten()[0].item())
            return self._rtg_orig_forward(*args, **kwargs)

        generator.forward = types.MethodType(forward, generator)
    generator._rtg = state
    return len(blocks)


# --------------------------------------------------------------------------- anchors


def load_anchor_images(char_root: Path, names: list[str], width: int, height: int):
    """Anchor images (+ token subject weights) from characters/<id>/anchors/ (tools/onboard_character.py
    --anchors). 'source' falls back to the package's stream reference ref_<W>x<H>.png."""
    from PIL import Image

    meta_path = char_root / "anchors" / "anchors.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    out = []
    for name in names:
        png = char_root / "anchors" / f"{name}.png"
        if not png.exists() and name == "source":
            png = char_root / f"ref_{width}x{height}.png"
        if not png.exists():
            raise FileNotFoundError(f"anchor image {png} not found (run onboard_character.py --anchors)")
        img = Image.open(png).convert("RGB")
        if img.size != (width, height):
            raise ValueError(f"anchor {png} is {img.size}, stream is {(width, height)}")
        mpath = char_root / "anchors" / f"{name}_tokens.npy"
        wmap = np.load(mpath).astype(np.float32) if mpath.exists() else None
        is_ref = bool(meta.get(name, {}).get("reference", True))
        out.append((name, np.asarray(img), wmap, is_ref))
    return out


@torch.no_grad()
def encode_images_wan_vae(images: list[np.ndarray], device, dtype) -> list[torch.Tensor]:
    """One latent frame per image with the full Wan VAE (most faithful latents). [1, 1, 16, h, w] each."""
    from scope.core.config import get_models_dir
    from scope.core.pipelines.wan2_1.vae import create_vae

    vae = create_vae(model_dir=str(get_models_dir()), vae_type="wan").to(device=device, dtype=dtype)
    lats = []
    for img in images:
        x = torch.from_numpy(img).to(device=device, dtype=torch.float32).permute(2, 0, 1)  # C H W
        x = (x / 127.5 - 1.0).unsqueeze(0).unsqueeze(2).to(dtype)  # [1, C, 1, H, W]
        lat = vae.encode_to_latent(x, use_cache=False)  # [1, 1, 16, h, w]
        assert lat.shape[1] == 1, lat.shape
        lats.append(lat)
    del vae
    torch.cuda.empty_cache()
    return lats


@torch.no_grad()
def prefill_anchors(state: IdentityState, generator, latents: list[torch.Tensor], prompt_embeds) -> None:
    """Pass each anchor latent through the generator as a clean (t=0) frame at position 0, alone, and
    keep its per-layer K/V. Uses throwaway caches; LongLive's own caches are not touched."""
    from scope.core.pipelines.wan2_1.utils import initialize_crossattn_cache, initialize_kv_cache

    p = next(generator.model.parameters())
    L = latents[0].shape[-1] * latents[0].shape[-2] // 4
    blocks = _main_blocks(generator)
    ks: list[list[torch.Tensor]] = [[] for _ in blocks]
    vs: list[list[torch.Tensor]] = [[] for _ in blocks]
    state.bypass = True
    try:
        for lat in latents:
            kv = initialize_kv_cache(generator, 1, p.dtype, p.device, local_attn_size=1, frame_seq_length=L)
            xc = initialize_crossattn_cache(generator, 1, p.dtype, p.device)
            generator(
                noisy_image_or_video=lat.to(device=p.device, dtype=p.dtype),
                conditional_dict={"prompt_embeds": prompt_embeds},
                timestep=torch.zeros([1, 1], device=p.device, dtype=torch.int64),
                kv_cache=kv,
                crossattn_cache=xc,
                current_start=0,
                current_end=L,
                update_cache=True,
            )
            for i in range(len(blocks)):
                ks[i].append(kv[i]["k"][:, :L].clone())
                vs[i].append(kv[i]["v"][:, :L].clone())
            del kv, xc
    finally:
        state.bypass = False
    state.anchor_k = [torch.cat(x, dim=1) for x in ks]
    state.anchor_v = [torch.cat(x, dim=1) for x in vs]
    state.n_anchor_frames = len(latents)
    state.frame_seqlen = L
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- DVA controller


class DriftController:
    """ArcFace drift -> DVA subject gain (Custom Forcing eq. 4-8, adapted to ArcFace cosine units).

    s(c): similarity of chunk c (frames with a detected, not-too-turned face). Baseline = mean over
    chunks 1..tbase (or a fixed target). b = clip(target - EMA(s), 0, bmax).
    G = clip(gmin + alpha / n_ref * b, gmin, gmax), applied to the anchors from the next chunk on.
    """

    def __init__(self, state: IdentityState, monitor=None):
        self.st = state
        self.cfg = state.cfg
        self.monitor = monitor
        self.base: list[float] = []
        self.ema: float | None = None
        self.G = 1.0
        self.b = 0.0
        self.trace: list[dict] = []
        self._last: dict = {}

    def reset(self):
        self.base, self.ema, self.G, self.b = [], None, 1.0, 0.0
        self.st.set_subject_gain(1.0)

    def observe(self, chunk: int, frames_uint8: np.ndarray | None) -> dict:
        cfg = self.cfg
        if self.monitor is not None and frames_uint8 is not None:
            self.monitor.submit(chunk, frames_uint8)
        results = self.monitor.poll() if self.monitor is not None else []
        for cid, sim, yaw in results:
            # chunk 0 is near-identical to the start frame (VACE extension), so it neither sets the
            # baseline nor seeds the EMA; turned heads are skipped (ArcFace drops with yaw)
            if cid < 1 or sim is None or (yaw is not None and abs(yaw) > cfg.dva_yaw_max):
                continue
            if 1 <= cid <= cfg.dva_tbase:
                self.base.append(sim)
            self.ema = sim if self.ema is None else cfg.dva_lambda * self.ema + (1 - cfg.dva_lambda) * sim
            self._last = {"sim_chunk": cid, "sim": round(sim, 4), "yaw": None if yaw is None else round(yaw, 1)}
        target = cfg.dva_target if cfg.dva_target > 0 else (float(np.mean(self.base)) if self.base else None)
        if cfg.dva and target is not None and self.ema is not None:
            self.b = float(min(max(0.0, target - self.ema), cfg.dva_bmax))
            n_ref = max(1, sum(self.st.anchor_is_ref))
            self.G = float(min(max(cfg.dva_gmin + cfg.dva_alpha / n_ref * self.b, cfg.dva_gmin), cfg.dva_gmax))
            self.st.set_subject_gain(self.G)
        row = {
            "chunk": chunk,
            "dva_target": None if target is None else round(target, 4),
            "dva_ema": None if self.ema is None else round(self.ema, 4),
            "dva_b": round(self.b, 4),
            "dva_G": round(self.G, 3),
            **self._last,
        }
        self.trace.append(row)
        return row


# --------------------------------------------------------------------------- facade


class IdentityLayer:
    """Everything the bench loop / plugin pipeline needs: install, prefill, per-chunk update."""

    def __init__(self, pipe, cfg: IdentityConfig, char_root: Path | None, prompt_embeds, width: int, height: int,
                 monitor=None):
        self.pipe = pipe
        self.cfg = cfg
        self.state = IdentityState(cfg)
        gen = pipe.components.generator
        self.layers = install_hooks(gen, self.state)
        wrap_cache_updates(gen.model, self.state.mirror, self.state)
        if cfg.enabled and cfg.rope_table > 1024:
            n = extend_rope_table(gen, cfg.rope_table)
            pipe.components.config._data["max_rope_freq_table_seq_len"] = n  # SetupCachesBlock hard-cut limit
        self.anchor_info = []
        names = cfg.anchor_names() if cfg.enabled else []
        if names:
            if char_root is None:
                raise ValueError("anchors need a character package")
            items = load_anchor_images(char_root, names, width, height)
            p = next(gen.model.parameters())
            lats = encode_images_wan_vae([im for _, im, _, _ in items], p.device, p.dtype)
            prefill_anchors(self.state, gen, lats, prompt_embeds)
            L = self.state.frame_seqlen
            ws = []
            for name, _, wmap, is_ref in items:
                if wmap is not None and wmap.size == L:
                    ws.append(torch.from_numpy(wmap.reshape(-1)))
                else:
                    ws.append(torch.ones(L) if is_ref else torch.zeros(L))
                self.state.anchor_names.append(name)
                self.state.anchor_is_ref.append(is_ref)
                self.anchor_info.append({"name": name, "reference": is_ref, "mask": wmap is not None})
            self.state.token_w = torch.cat(ws).to(p.device, torch.float32)
            if cfg.anchor_drop_background:
                keep = []
                for j, is_ref in enumerate(self.state.anchor_is_ref):
                    wj = self.state.token_w[j * L : (j + 1) * L]
                    idx = torch.arange(j * L, (j + 1) * L, device=p.device)
                    keep.append(idx[wj > cfg.subject_tau] if is_ref else idx)
                self.state.keep_idx = torch.cat(keep)
        hp = (char_root / "head_tokens.npy") if char_root is not None else None
        needs_head = cfg.sink_region == "head" or cfg.acg_region == "head"
        if cfg.enabled and needs_head and (hp is None or not hp.exists()):
            raise FileNotFoundError(f"{hp} missing: run onboard_character.py --head-mask")
        # the head mask also enables clothing/scene transitions (body tokens) for whole-sink presets
        if cfg.enabled and cfg.sink_mode == "follow" and hp is not None and hp.exists():
            w = np.load(hp).reshape(-1)
            L = w.size
            sink_frames = _main_blocks(gen)[0].self_attn.sink_size
            dev = next(gen.model.parameters()).device
            head = torch.from_numpy(np.nonzero(w > 0.5)[0]).long()
            body = torch.from_numpy(np.nonzero(w <= 0.5)[0]).long()
            self.state.head_idx = torch.cat([head + f * L for f in range(sink_frames)]).to(dev)
            self.state.body_idx = torch.cat([body + f * L for f in range(sink_frames)]).to(dev)
            self.state.sink_tokens = sink_frames * L
            self.head_tokens = int(head.numel())
            pp = char_root / "anchors" / "source_tokens.npy"  # onboarding's GrabCut person mask per token
            if pp.exists():
                pw = np.load(pp).reshape(-1)
                if pw.size == L:
                    person = torch.from_numpy(np.nonzero((pw > 0.5) & (w <= 0.5))[0]).long()
                    bg = torch.from_numpy(np.nonzero((pw <= 0.5) & (w <= 0.5))[0]).long()
                    self.state.person_body_idx = torch.cat([person + f * L for f in range(sink_frames)]).to(dev)
                    self.state.background_idx = torch.cat([bg + f * L for f in range(sink_frames)]).to(dev)
        self.drift = DriftController(self.state, monitor)

    def on_reset(self) -> None:
        self.state.chunk_index = 0
        self.state.body_drop = False
        self.state.drop_keep = None
        self.state.acg_head_only = False  # a new stream starts from the original start chunk again
        self.drift.reset()

    @torch.no_grad()
    def refresh_body_sink(self, kv_cache: list[dict], idx: torch.Tensor | None = None) -> bool:
        """Re-anchor clothing/background: copy the clean K/V of the newest 3 frames into the body/background
        tokens of the sink (same spatial token slots), keeping the head + hair tokens from the original image.
        Keys are re-rotated from their absolute frame positions to the sink's (RoPE composes, exact).
        `idx`: only these sink tokens (e.g. the background after a scene change); default all non-head tokens."""
        st = self.state
        if st.body_idx is None or not kv_cache:
            return False
        idx = st.body_idx if idx is None else idx
        n = st.sink_tokens
        L = n // _main_blocks(self.pipe.components.generator)[0].self_attn.sink_size
        done = False
        for cache in kv_cache:
            local_end = int(cache["local_end_index"].item())
            global_end = int(cache["global_end_index"].item())
            src0 = local_end - n
            if src0 < n:  # the newest frames are still inside the sink itself
                continue
            first_frame = global_end // L - n // L  # absolute frame index of the newest block's first frame
            k_new = rope_shift_frames(cache["k"][:, src0:local_end], -first_frame, L)
            v_new = cache["v"][:, src0:local_end]
            cache["k"][:, idx] = k_new.index_select(1, idx)
            cache["v"][:, idx] = v_new.index_select(1, idx)
            done = True
        if done and st.acg_head_after_refresh:
            st.acg_head_only = True
        return done

    @torch.no_grad()
    def reencode_body_sink(self, kv_cache: list[dict], frame: torch.Tensor, prompt_embeds,
                           blur_sigma: float = 0.0, idx: torch.Tensor | None = None) -> bool:
        """Re-anchor clothing/background from one decoded frame instead of the cache: blur it lightly (optional),
        encode it with the pipeline's VAE, pass it through the generator as a clean (t=0) frame at position 0 in a
        throwaway cache, and write its body/background K/V into every sink frame (RoPE shifted per frame).
        Hypothesis (research report item 12, Steady-Forcing): the newest frames' K/V carry hardened texture; a frame
        that went through pixels and the encoder again starts the anchor from clean latents. frame: [H, W, 3] in
        [0, 1] on the GPU (the newest generated frame)."""
        from scope.core.pipelines.wan2_1.utils import initialize_crossattn_cache, initialize_kv_cache

        st = self.state
        if st.body_idx is None or not kv_cache or frame is None or prompt_embeds is None:
            return False
        idx = st.body_idx if idx is None else idx
        gen = self.pipe.components.generator
        vae = self.pipe.components.vae
        p = next(gen.model.parameters())
        n = st.sink_tokens
        frames = _main_blocks(gen)[0].self_attn.sink_size
        L = n // frames
        x = frame.permute(2, 0, 1).float().unsqueeze(0)  # [1, 3, H, W] in [0, 1]
        if blur_sigma > 0:
            x = _gaussian_blur(x, blur_sigma)
        x = (x.clamp(0, 1) * 2 - 1).unsqueeze(2)  # [1, 3, 1, H, W] in [-1, 1]
        vae_dtype = next(vae.parameters()).dtype
        lat = vae.encode_to_latent(x.to(vae_dtype), use_cache=False)  # [1, 1, 16, h, w]
        lat = lat.to(device=p.device, dtype=p.dtype)
        if lat.shape[-1] * lat.shape[-2] // 4 != L:
            return False
        kv = initialize_kv_cache(gen, 1, p.dtype, p.device, local_attn_size=1, frame_seq_length=L)
        xc = initialize_crossattn_cache(gen, 1, p.dtype, p.device)
        st.bypass = True  # plain LongLive attention for the frame itself (as for anchors)
        try:
            gen(noisy_image_or_video=lat, conditional_dict={"prompt_embeds": prompt_embeds},
                timestep=torch.zeros([1, 1], device=p.device, dtype=torch.int64), kv_cache=kv, crossattn_cache=xc,
                current_start=0, current_end=L, update_cache=True)
        finally:
            st.bypass = False
        for cache, c1 in zip(kv_cache, kv):
            k1, v1 = c1["k"][:, :L], c1["v"][:, :L]
            k_all = torch.cat([k1 if f == 0 else rope_shift_frames(k1, f, L) for f in range(frames)], dim=1)
            v_all = v1.repeat(1, frames, 1, 1)
            cache["k"][:, idx] = k_all.index_select(1, idx)
            cache["v"][:, idx] = v_all.index_select(1, idx)
        del kv, xc
        if st.acg_head_after_refresh:
            st.acg_head_only = True
        return True

    def after_chunk(self, video: torch.Tensor | None) -> dict:
        """Call after each pipeline chunk with its output video [T, H, W, C] float in [0, 1]."""
        frames = None
        if video is not None and self.drift.monitor is not None:
            T = video.shape[0]
            mid = video[T // 2 : T // 2 + 1]
            frames = (mid.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        row = self.drift.observe(self.state.chunk_index, frames)
        row["acg_w"] = round(self.state.acg_weight_at(self.state.chunk_index), 3)
        self.state.chunk_index += 1
        return row

    def summary(self) -> dict:
        return {
            "config": self.cfg.to_dict(),
            "anchors": self.anchor_info,
            "hooked_layers": self.layers,
            "anchor_mib": round(
                sum(t.numel() * t.element_size() for t in (self.state.anchor_k or []) + (self.state.anchor_v or []))
                / 2**20, 1,
            ),
        }

    def close(self) -> None:
        if self.drift.monitor is not None:
            self.drift.monitor.close()
