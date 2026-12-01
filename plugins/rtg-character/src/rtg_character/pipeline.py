"""Scope pipeline "rtg-character": LongLive 1.3B tuned for real-time character streaming on a 16 GB card.

Baseline (Phase 0/1 findings, so the live UI runs at bench speed):
  - built-in LoRA merged at load (+33% speed), LightTAE decoder by default, BF16 only (Scope's eager FP8 is
    3.5x slower on sm_120, so quantization is hidden), text encoder parked in CPU RAM (embedding bank).
Character (single-image contract): a package from tools/onboard_character.py. The stream starts from its
  ref_<W>x<H>.png (VACE extension) on the first chunk and after every hard cut; prompts are actions
  ("waves at the camera") that get the character's {CHAR}/{SCENE} text wrapped around them.
Identity layer (Phase 2): see identity.py; `identity_preset` picks a configuration.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import weakref
from collections import deque
from pathlib import Path

import torch
from pydantic import Field

from scope.core.pipelines.base_schema import ui_field_config
from scope.core.pipelines.longlive.pipeline import LongLivePipeline
from scope.core.pipelines.longlive.schema import LongLiveConfig
from scope.core.pipelines.utils import VaeType

from .director import NEUTRAL_ACTION, NEUTRALS, CharacterText, Director, apply_overrides
from .embedding_bank import install_embedding_bank, merge_builtin_lora, text_encoder_on_cpu
from .identity import PRESETS, IdentityConfig, IdentityLayer
from .ndi_out import set_stream_fps as set_ndi_fps

logger = logging.getLogger(__name__)
# Scope sets the root logger to WARNING and only its own loggers to INFO: without this, the plugin's commands and
# pacing stats never reach Scope's log (~/.daydream-scope/logs).
logging.getLogger("rtg_character").setLevel(logging.INFO)
# Scope's stream page sends its own fallback step list whenever the stream is built in the graph editor
# (frontend `useStreamState` BASE_FALLBACK, which is also LongLive's default), not this pipeline's default.
STOCK_STEPS = [1000, 750, 500, 250]

PROJECT = Path(__file__).resolve().parents[4]
CHARACTERS_DIR = Path(os.environ.get("RTG_CHARACTERS_DIR", PROJECT / "characters"))
# Action vocabulary pre-encoded at load: a new prompt otherwise moves the 6.7 GB text encoder onto the GPU
# mid-stream (0.4-0.8 s hitch, and a 12.3 GiB allocation peak next to the desktop's ~2.7 GB).
VOCAB_FILE = Path(os.environ.get("RTG_VOCAB", PROJECT / "bench" / "session_v1.json"))
# Default: the whole start chunk anchored (sink follow + ACG, also in the cache passes). 3 seeds: ID 0.567 /
# p5 0.437 / responsiveness 1.48; flat over 10 min (head-only anchoring drifted -0.057 and got noisy).
# With characters/<id>/head_tokens.npy present (onboard_character.py --head-mask), clothing/scene prompts
# open a transition window (body tokens dropped, then re-anchored on the new look), so changes take and
# persist. bench/results.md, "Drift fix".
DEFAULT_PRESET = os.environ.get("RTG_IDENTITY_PRESET", "sink_acg_cache")
FALLBACK_PRESET = "sink_acg_cache"  # for head-only presets when the head mask is missing
IDLE_ACTION = "stands relaxed and looks at the camera with a calm expression, breathing gently"


class RTGCharacterConfig(LongLiveConfig):
    pipeline_id = "rtg-character"
    pipeline_name = "RTG Character"
    pipeline_description = (
        "LongLive 1.3B for a real-time character from one image: merged LoRA, LightTAE, streamed text "
        "encoder, 3 denoising steps, CUDA graphs, and a training-free identity layer anchored on the start image. Type actions as prompts "
        "('wave', 'cross your arms', 'drink some coffee', 'keeps waving', 'stop'): each plays once, lets go of the "
        "pose, then back to a lively neutral stance. Clothing prompts ('wearing a red leather jacket') are acted out "
        "and kept; scene prompts ('in a sunny park') change the background and keep it."
    )
    estimated_vram_gb = 9.0  # this process at peak, 8.5 GiB measured (Phase 3); the desktop comes on top
    supports_quantization = False  # Scope's eager FP8 is 3.5x slower on sm_120 (Phase 0)

    character: str = Field(
        default="mara",
        description="Character package id under characters/ (or an absolute path to one)",
        json_schema_extra=ui_field_config(order=0, is_load_param=True, label="Character"),
    )
    identity_preset: str = Field(
        default=DEFAULT_PRESET,
        description="Identity layer preset: " + ", ".join(sorted(PRESETS)),
        json_schema_extra=ui_field_config(order=0, is_load_param=True, label="Identity preset"),
    )
    vae_type: VaeType = Field(
        default=VaeType.LIGHTTAE,
        description="VAE type. LightTAE decodes 1.54x faster than the Wan VAE (Phase 0).",
        json_schema_extra=ui_field_config(order=3, is_load_param=True, label="VAE"),
    )
    denoising_steps: list[int] = Field(
        default=[1000, 667, 333],
        description="Denoising steps. 3 steps: 20 fps steady vs 16 with 4, same identity and motion (Phase 3)",
        json_schema_extra=ui_field_config(
            order=6, component="denoising_steps", is_load_param=True, modulatable=True,
            modulatable_min=100, modulatable_max=1000,
        ),
    )
    interpolation: bool = Field(
        default=True,
        description="RIFE x2 frame interpolation: shows 32 fps from the 16 generated (needs Scope's RIFE model, "
                    "scripts/wsl/download_rife.sh; off automatically without it)",
        json_schema_extra=ui_field_config(order=5, is_load_param=True, label="RIFE x2 (32 fps display)"),
    )
    llm_director: bool = Field(
        default=True,
        description="Free-text actions the action library doesn't know ('do a little dance', 'look surprised') get a "
                    "caption from a small local LLM on the CPU (~0.4 s, cached). Off automatically if its model or "
                    "venv is missing (scripts/wsl/08_ndi_llm_downloads.sh, 10_llm_env.sh)",
        json_schema_extra=ui_field_config(order=7, is_load_param=True, label="LLM director"),
    )
    control_port: int = Field(
        default=8090,
        ge=0,
        description="Port of the control page (action buttons, text box, keyboard shortcuts) at "
                    "http://localhost:<port>; 0 = off",
        json_schema_extra=ui_field_config(order=5, is_load_param=True, label="Control page port"),
    )
    cuda_graphs: bool = Field(
        default=True,
        description="Replay the DiT's steady forwards as CUDA graphs: ~9% more generated fps, identical output, "
                    "+0.3 GiB VRAM (SageAttention runs eagerly between the graph segments). Captured at load.",
        json_schema_extra=ui_field_config(order=5, is_load_param=True, label="CUDA graphs"),
    )
    # Phase 4 action layer (bench/results.md, Phase 4)
    action_library: bool = Field(
        default=True,
        description="Plain commands ('wave', 'cross your arms') get a caption measured to work: typed commands went "
                    "from 40% to 90% of actions performed. Commands with more detail keep your own words.",
        json_schema_extra=ui_field_config(order=7, is_load_param=True, label="Action library"),
    )
    release: bool = Field(
        default=True,
        description="Hand actions end by letting go ('uncrosses her arms and drops both hands ...') before the "
                    "neutral stance, so poses don't linger into the next moment",
        json_schema_extra=ui_field_config(order=7, is_load_param=True, label="Release hand poses"),
    )
    neutral: str = Field(
        default="lively",
        description="Stance between actions: 'lively' (small natural head and weight shifts) or 'calm' (still)",
        json_schema_extra=ui_field_config(order=7, is_load_param=True, label="Neutral stance"),
    )
    act_changes: bool = Field(
        default=True,
        description="Clothing prompts are acted out: she puts on the jacket, changes into the shirt (real garments; "
                    "the morph turned the sweater into a recoloured knit). Scene prompts still morph.",
        json_schema_extra=ui_field_config(order=7, is_load_param=True, label="Act out clothing changes"),
    )
    height: int = Field(
        default=576,
        ge=1,
        description="Output height in pixels (vertical 320x576 is the tested framing)",
        json_schema_extra=ui_field_config(order=4, component="resolution", is_load_param=True),
    )
    width: int = Field(
        default=320,
        ge=1,
        description="Output width in pixels",
        json_schema_extra=ui_field_config(order=4, component="resolution", is_load_param=True),
    )


def _json_param(v):
    """A load param given as JSON text (Scope UI / --set), a path to a .json file, or already parsed."""
    if isinstance(v, str):
        import json

        s = v.strip()
        if s.endswith(".json") and Path(s).exists():
            return json.loads(Path(s).read_text())
        return json.loads(s) if s else None
    return v


def vocabulary() -> list[str]:
    try:
        import json

        return [s["action"] for s in json.loads(VOCAB_FILE.read_text())["steps"]]
    except Exception:
        return []


def resolve_character(name: str) -> Path:
    p = Path(name)
    root = p if p.is_absolute() else CHARACTERS_DIR / name
    if not (root / "char.txt").exists():
        raise FileNotFoundError(f"character package not found or incomplete: {root}")
    return root


class RTGCharacterPipeline(LongLivePipeline):
    @classmethod
    def get_config_class(cls):
        return RTGCharacterConfig

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16,
                 stage_callback=None, **params):
        from omegaconf import OmegaConf
        from scope.server.models_config import get_model_file_path, get_models_dir

        height = int(params.get("height", 576))
        width = int(params.get("width", 320))
        vae_type = params.get("vae_type", VaeType.LIGHTTAE)
        vae_type = getattr(vae_type, "value", vae_type)
        config = OmegaConf.create(
            {
                "model_dir": str(get_models_dir()),
                "generator_path": str(get_model_file_path("LongLive-1.3B/models/longlive_base.pt")),
                "lora_path": str(get_model_file_path("LongLive-1.3B/models/lora.pt")),
                "text_encoder_path": str(
                    get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")
                ),
                "tokenizer_path": str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")),
                # VACE is required: the stream starts from the character image (extension mode)
                "vace_path": str(get_model_file_path("WanVideo_comfy/Wan2_1-VACE_module_1_3B_bf16.safetensors")),
                "vace_context_scale": float(params.get("vace_context_scale", 1.0)),
                "height": height,
                "width": width,
                "base_seed": int(params.get("base_seed", 42)),
                "vae_type": vae_type,
                "_lora_merge_mode": "permanent_merge",
            }
        )
        if params.get("loras"):
            config["loras"] = params["loras"]
        with text_encoder_on_cpu():  # it is only ever streamed (embedding bank); never load it onto the GPU
            super().__init__(
                config,
                quantization=None,
                device=device or torch.device("cuda"),
                dtype=dtype,
                stage_callback=stage_callback,
            )
        if stage_callback:
            stage_callback("Merging LoRA, parking text encoder...")
        merge_builtin_lora(self)

        self.char_root = resolve_character(params.get("character", "mara"))
        self.char_text = (self.char_root / "char.txt").read_text().strip()
        self.scene_text = (self.char_root / "scene.txt").read_text().strip()
        self.start_image = self.char_root / f"ref_{width}x{height}.png"
        if not self.start_image.exists():
            raise FileNotFoundError(f"{self.start_image} missing: onboard the character at {width}x{height}")
        # Phase 4 action layer switches (bench/results.md, Phase 4): action library, release, neutral stance
        self.director = Director(
            CharacterText.from_package(self.char_text, self.scene_text),
            neutral_action=NEUTRALS.get(str(params.get("neutral", "lively")), NEUTRAL_ACTION),
            library=bool(params.get("action_library", True)),
            release=bool(params.get("release", True)),
            release_chunks=int(params.get("release_chunks", 2)),
            min_action_s=float(params.get("min_action_s", 0.0)),
            act_changes=bool(params.get("act_changes", True)),
            act_chunks=int(params.get("transition_chunks", 6)),
            layer_outerwear=bool(params.get("layer_outerwear", True)),
            actions=apply_overrides(_json_param(params.get("library_overrides"))),
        )
        # optional LLM director (llm.py): free-text actions get a caption from a small local LLM on the CPU; the
        # command waits for it up to `llm_timeout_s`, then falls back to the rule-based caption
        self.llm = None
        self._llm_pending: tuple[str, int, float] | None = None  # (command, request id, time sent)
        self.llm_timeout_s = float(params.get("llm_timeout_s", 2.0))
        if params.get("llm_director", True):
            try:
                from .llm import LLMDirector

                self.llm = LLMDirector(self.director.pron, threads=int(params.get("llm_threads", 4)),
                                       cache_path=self.char_root / "llm_captions.json")
            except Exception as e:  # an add-on: run without it rather than fail the load
                logger.warning(f"rtg-character: LLM director unavailable ({e})")
        self.release_recache = bool(params.get("release_recache", True))
        self.release_recache_frames = int(params.get("release_recache_frames", params.get("recache_frames", 3)))
        # A/B: re-cache on the automatic return to neutral too (Phase 2 made it soft: no hitch, but gradual)
        self.return_recache = bool(params.get("return_recache", False))
        idle = self.director.compose(self.director.neutral_text())
        if stage_callback:
            stage_callback("Encoding the action vocabulary...")
        texts = [idle] + [self.director.compose(a) for a in vocabulary()]
        if self.director.library or self.director.release:
            texts += [self.director.compose(t) for t in self.director.library_texts()]
        self.bank = install_embedding_bank(self, texts, cache_dir=self.char_root / "embeds")
        install_soft_switch(self)
        # "auto": KV re-cache on user sends (fast onset), soft switch when an action runs out (no hitch);
        # "soft": never re-cache (smallest hitch, slower onset); "hard": always re-cache (stock LongLive)
        self.switch_mode = str(params.get("switch_mode", "auto"))
        if params.get("soft_switch") is False:
            self.switch_mode = "hard"
        self.soft_switch = self.switch_mode != "hard"
        self.default_steps = [int(s) for s in (params.get("denoising_steps") or [1000, 667, 333])]
        # Phase 3: frames recomputed on a hard prompt switch (0 = stock, up to 12). 3 frames: the switch chunk
        # costs +183 ms instead of +630 ms, with the same action onset (bench/results.md, Phase 3)
        self.recache_frames = int(params.get("recache_frames", 3))
        self._chunk = 0
        self._last_prompts_obj = None
        self._last_transition_obj = None
        self._last_sent = None
        self._last_phase = "neutral"
        self.trace: list[dict] = []
        # commands from the control page (control.py), handled like a send from Scope's prompt box
        self._ui_queue: deque[str] = deque()
        self._ui_lock = threading.Lock()
        # clothing/scene changes (head-only anchoring): drop the body/background sink tokens for a few chunks
        # so the change can happen, then re-anchor them on the new look (identity.refresh_body_sink)
        self.transition_chunks = int(params.get("transition_chunks", 6))
        # extra chunks before re-anchoring after an acted change: 2 left the sweater grainy (p4f: body tokens dropped
        # for longer let texture noise build up, as in Phase 2's always-dropped variant), so 0 by default
        self.act_settle_chunks = int(params.get("act_settle_chunks", 0))
        # acted outerwear: keep the old anchor while she puts it on, open the transition window after the act
        # (see __call__). p4n: the jacket stays on and the sweater stays clean through its own transition (3/3)
        self.outerwear_keep_anchor = bool(params.get("outerwear_keep_anchor", True))
        # how a transition re-anchors the body: "kv" copies the newest frames' K/V (identity.refresh_body_sink);
        # "reencode" encodes the newest decoded frame (blurred by `refresh_blur` px) and anchors on that
        # (identity.reencode_body_sink; the sweater-grain test)
        self.refresh_mode = str(params.get("refresh_mode", "kv"))
        self.refresh_blur = float(params.get("refresh_blur", 0.0))
        # which sink tokens a *scene* transition drops and re-anchors: "background" (the person's body keeps its
        # anchor; needs anchors/source_tokens.npy) or "all" non-head tokens (as for clothing). A clothing change
        # always drops all of them (the silhouette changes). p4s_split: with "all", the sweater went grainy after the
        # park change in 3/3 seeds; with "background" it stayed clean in 3/3, the park formed (2/3 on time),
        # ArcFace 0.621 vs 0.624 median, actions 7/9 vs 7/9
        self.scene_tokens = str(params.get("scene_tokens", "background"))
        self._transition_kind = "outfit"
        self._last_frame: torch.Tensor | None = None  # newest generated frame [H, W, 3] in [0, 1], GPU
        self._transition_from = 0
        self._transition_until: int | None = None
        # Output pacing. Scope calls the pipeline back to back, puts each chunk's frames into a 24-frame queue and
        # silently drops what doesn't fit; playback drains that queue at our reported `frame_rate` (<= 16, Wan's
        # content rate). Generating faster than playback therefore only drops frames (jerky, sped-up motion).
        # So before a steady chunk the plugin waits until the queue has drained to `pace_cushion` frames plus what
        # playback consumes while the chunk generates; a user send never waits. The reported frame rate comes
        # from generation time (waits excluded), as an EMA over steady chunks.
        self.pacing = bool(params.get("pacing", True))
        self.pace_cushion_s = float(params.get("pace_cushion_s", 0.25))
        self._gen_ema: float | None = None
        self._frames_per_chunk = 12  # frames per chunk as delivered (24 with RIFE x2)
        # RIFE x2 (rife.py): 32 displayed fps from 16 generated; the frames are interpolated across chunk borders
        self.interp = None
        if params.get("interpolation", True):
            from .rife import load_interpolator

            self.interp = load_interpolator(torch.device("cuda"))
        self.frame_rate: float | None = None
        # inside Scope's server, hand over uint8 frames in host memory (see _to_host_uint8); headless callers keep
        # getting float frames on the GPU
        self.host_output = bool(params.get("host_output", True))
        self._pace_t0: float | None = None  # when prepare() started holding the next chunk back
        self._proc_ref = None
        self._warned_steps = False
        self._log_t: float | None = None
        self.stats = self._new_stats()

        if stage_callback:
            stage_callback("Building identity anchors...")
        cfg = IdentityConfig.build(params.get("identity_preset") or DEFAULT_PRESET)
        if ("head" in (cfg.sink_region, cfg.acg_region)) and not (self.char_root / "head_tokens.npy").exists():
            logger.warning(f"rtg-character: {self.char_root.name} has no head_tokens.npy "
                           f"(onboard_character.py --head-mask); using {FALLBACK_PRESET}")
            cfg = IdentityConfig.build(FALLBACK_PRESET)
        monitor = None
        if cfg.enabled and cfg.dva:
            try:
                from .drift import ArcFaceDriftMonitor

                monitor = ArcFaceDriftMonitor(self.char_root / "ref_face.npy")
                if not monitor.wait_ready(180):
                    raise RuntimeError("drift worker did not start")
            except Exception as e:  # DVA is an add-on: run without it rather than fail the load
                logger.warning(f"rtg-character: drift monitor unavailable ({e}); DVA disabled")
                cfg.dva = False
                monitor = None
        self.identity = IdentityLayer(self, cfg, self.char_root, self.bank.embeds(idle), width, height, monitor)
        # after a clothing/scene re-anchor, ACG boosts only the start image's head + hair. Off: tested from the
        # research report (item 12), it didn't remove the sweater grain and let the body's colour drift (p4p_acghead)
        self.identity.state.acg_head_after_refresh = bool(params.get("acg_head_after_refresh", False))
        # CUDA graphs over the DiT's steady forwards (graphs.py); captured during the warm-up below
        self.graphs = None
        if params.get("cuda_graphs", True):
            from .graphs import install_graphs

            self.graphs = install_graphs(self, self.identity.state)
        torch.cuda.empty_cache()  # hand back load-time temporaries (LoRA merge, anchor prefill)
        logger.info(f"rtg-character: {self.char_root.name}, identity {cfg.to_dict()}")
        self.warmup_s = None
        if params.get("warmup", True):
            if stage_callback:
                stage_callback("Warming up...")
            self.warmup_s = self._warmup(idle)
        from . import control

        self.control_port = control.attach(self, int(params.get("control_port", 8090)))

    def _warmup(self, prompt: str) -> float:
        """Two throwaway chunks (start image, then a prompt switch with its re-cache) and one streamed encode at
        load, then back to a fresh pipeline, so the user's first stream and first send run warm. Phase 3: the
        first chunk after load took 3.4-13 s (LongLive's flex-attention autotune, cuDNN/cuBLAS set-up) and the
        first streamed encode ~1.5 s; warm, the first chunk takes ~1 s."""
        import time

        t0 = time.perf_counter()
        if self.bank._stream is not None:
            self.bank._stream([prompt + " "])  # not stored in the bank
        self.identity.on_reset()
        other = self.director.compose("waves at the camera and smiles")
        for i, text in enumerate((prompt, other)):
            kw = {"prompts": [{"text": text, "weight": 100.0}], "denoising_step_list": list(self.default_steps),
                  "rtg_skip_recache": False, "rtg_recache_frames": self.recache_frames}
            if i == 0:
                kw.update(first_frame_image=str(self.start_image), extension_mode="firstframe")
            warm_out = LongLivePipeline.__call__(self, **kw)
            if self.interp is not None and warm_out.get("video") is not None:
                self.interp(warm_out["video"])  # RIFE's first call sets up cuDNN and the warp grids
        if self.graphs is not None:
            # three more chunks fill LongLive's 12-frame window, so the steady forwards (window roll, rewrite with the
            # int64 timestep, t=0 cache pass) are captured now instead of as a hitch in the stream's 5th chunk. ACG
            # forced on: its weight is a graph input, only on/off changes the graph
            self.identity.state.chunk_index = 1000
            kw = {"prompts": [{"text": other, "weight": 100.0}], "denoising_step_list": list(self.default_steps),
                  "rtg_skip_recache": False, "rtg_recache_frames": self.recache_frames}
            for _ in range(3):
                LongLivePipeline.__call__(self, **kw)
            logger.info(f"rtg-character: CUDA graphs {self.graphs.summary()}")
        if self.interp is not None:
            self.interp.reset()
        torch.cuda.synchronize()
        # the next call is the stream's first: init_cache, start image (handle_mode_transition, __call__ below)
        self.first_call, self.last_mode = True, None
        clear = getattr(self.components.vae, "clear_cache", None)
        if callable(clear):
            clear()
        self.identity.on_reset()
        dt = time.perf_counter() - t0
        logger.info(f"rtg-character: warm-up {dt:.1f}s")
        return dt

    @staticmethod
    def _to_host_uint8(video: torch.Tensor) -> torch.Tensor:
        """Scope's own output conversion (pipeline_processor: `(x * 255.0).clamp(0, 255).to(uint8)`, same bytes),
        done here and copied to page-locked host memory in one transfer. Scope then queues CPU frames, and its
        WebRTC sender's per-frame `.cpu()` no longer touches the GPU. That copy ran on the default CUDA stream from
        another thread, so it waited behind whatever the next chunk had queued: with CUDA graphs up to a whole
        forward per frame, and delivery fell to ~20 fps (e2e_p5_graphs_r1/r2)."""
        u8 = (video * 255.0).clamp(0, 255).to(dtype=torch.uint8)
        host = torch.empty(u8.shape, dtype=torch.uint8, pin_memory=True)
        host.copy_(u8, non_blocking=True)  # complete before return: __call__ synchronizes right after
        return host

    def _sent_text(self, prompts) -> str:
        if not prompts:
            return ""
        p = prompts[0]
        return (p.get("text", "") if isinstance(p, dict) else str(p)) or ""

    @staticmethod
    def _new_stats() -> dict:
        return {"chunks": 0, "frames": 0, "gen_frames": 0, "gen_s": 0.0, "wait_s": 0.0, "dropped": 0}

    def _scope_queue(self):
        """(PipelineProcessor, its playback queue for our video) when Scope's worker is the caller, else
        (None, None): headless tests, or if Scope's internals change (then pacing is simply off)."""
        proc = self._proc_ref() if self._proc_ref is not None else None
        if proc is None or not getattr(proc, "running", True):
            proc = None
            f = sys._getframe(2)  # _scope_queue <- __call__ <- PipelineProcessor.process_chunk
            for _ in range(3):
                if f is None:
                    break
                cand = f.f_locals.get("self")
                if cand is not None and hasattr(cand, "output_queues") and hasattr(cand, "shutdown_event"):
                    proc = cand
                    self._proc_ref = weakref.ref(cand)
                    break
                f = f.f_back
        if proc is None:
            return None, None
        try:
            queues = proc.output_queues.get("video") or []
        except Exception:
            return proc, None
        return proc, (queues[0] if queues else None)

    def _pace_threshold(self, q) -> float:
        """Queued frames above which the next steady chunk should wait: it lands after ~one generation time and
        should find about `pace_cushion` frames still queued (no overflow = dropped frames, no underrun = stall)."""
        fps = self.frame_rate or (32.0 if self.interp is not None else 16.0)  # delivered frames per second
        gen = self._gen_ema or 0.6
        return min((self.pace_cushion_s + gen) * fps, q.maxsize - self._frames_per_chunk + gen * fps)

    def _is_new_command(self, kwargs) -> bool:
        tr = kwargs.get("transition")
        pr = kwargs.get("prompts")
        llm_due = self._llm_pending is not None and (
            self.llm.done(self._llm_pending[1]) or time.perf_counter() - self._llm_pending[2] > self.llm_timeout_s)
        return bool((isinstance(tr, dict) and tr.get("target_prompts") and tr is not self._last_transition_obj)
                    or (pr is not None and pr is not self._last_prompts_obj) or self._ui_queue or llm_due)

    # ---- control page (control.py)
    def queue_command(self, text: str) -> None:
        """A command from the control page (another thread): handled before the next chunk, like a send."""
        with self._ui_lock:
            self._ui_queue.append(text)
            while len(self._ui_queue) > 8:  # a stuck stream shouldn't replay a backlog of clicks later
                self._ui_queue.popleft()

    def _pop_command(self) -> str | None:
        with self._ui_lock:
            return self._ui_queue.popleft() if self._ui_queue else None

    def control_status(self) -> dict:
        d = self.director
        last = self.trace[-1] if self.trace else {}
        cur = d.current
        action = cur.text if cur.kind == "action" else (cur.release or "") if cur.kind == "release" else ""
        return {
            "loaded": True, "chunk": self._chunk, "phase": last.get("phase", "neutral"),
            "action": action[:120], "outfit": d.text.outfit, "scene": d.text.scene,
            "frame_rate": self.frame_rate, "recent": [str(e.get("sent", ""))[:40] for e in d.log[-5:]],
            "pending": len(self._ui_queue) + (self._llm_pending is not None),
            "llm": "off" if self.llm is None else ("ready" if self.llm.ready else "loading"),
        }

    def prepare(self, **kwargs):
        """Scope calls this before every chunk, right after merging new parameters. Pacing lives here (Phase 4):
        while the playback queue is too full and no new command is waiting, ask for one input frame, which a
        text-mode pipeline never gets, so Scope sleeps 10 ms (SLEEP_TIME) and asks again, re-reading parameters.
        A send is then picked up within ~10 ms. Waiting inside __call__ instead held the old parameters: a send
        arriving during the wait missed that chunk and came one chunk (~0.75 s) later."""
        req = super().prepare(**kwargs)
        if (req is not None or not self.pacing or not kwargs.get("rtg_pacing", True) or self.first_call
                or kwargs.get("init_cache") or self._is_new_command(kwargs)):
            self._pace_t0 = None
            return req
        proc, q = self._scope_queue()
        if q is None or not q.maxsize or q.qsize() <= self._pace_threshold(q):
            return req
        now = time.perf_counter()
        if self._pace_t0 is None:
            self._pace_t0 = now
        elif now - self._pace_t0 > 5.0:  # no consumer (e.g. the WebRTC client left): don't hold Scope's worker
            return req
        from scope.core.nodes.base import Requirements

        return Requirements(input_size=1)

    def _pace_wait(self, proc, q) -> float:
        """Fallback pacing inside the call (when Scope didn't call prepare(); see there)."""
        if q is None or not q.maxsize:
            return 0.0
        threshold = self._pace_threshold(q)
        t0 = time.perf_counter()
        deadline = t0 + 5.0  # no consumer (e.g. before the WebRTC client connects): don't hold Scope's worker forever
        while q.qsize() > threshold and time.perf_counter() < deadline:
            if not getattr(proc, "running", True):
                break
            if proc.shutdown_event.wait(0.005):
                break
        return time.perf_counter() - t0

    def __call__(self, **kwargs) -> dict:
        # Scope passes the same `prompts` list object on every chunk until the UI sends again (Send/Enter),
        # so a new object = a new command, even when the text is unchanged (send "wave" twice = two waves).
        # Two ways a new prompt arrives: the graph editor sends `prompts`; the stream page's prompt box sends a
        # `transition` (target_prompts blended over num_steps) and leaves `prompts` at the old text. Both are
        # commands for the director; Scope's embedding blend itself is dropped (it would fight the director).
        new_text = None
        transition_in = kwargs.get("transition")
        if (isinstance(transition_in, dict) and transition_in.get("target_prompts")
                and transition_in is not self._last_transition_obj):
            self._last_transition_obj = transition_in
            new_text = self._sent_text(transition_in["target_prompts"])
        prompts = kwargs.get("prompts")
        if prompts is not None and prompts is not self._last_prompts_obj:
            self._last_prompts_obj = prompts
            text = self._sent_text(prompts)
            # the UI re-flushes the starting prompt ~0.5 s after the stream starts: not a new command
            if new_text is None and not (self._chunk < 2 and text == self._last_sent):
                new_text = text
        if new_text is None:  # the control page; a send from Scope in the same chunk goes first
            new_text = self._pop_command()
        llm_caption = None
        if new_text is not None:
            self._llm_pending = None  # a newer command replaces one still waiting for its caption
            # not the stream's starting prompt (chunks 0-1, incl. the UI's re-flush): it's the scene the stream opens
            # on, not a command, and the start chunk becomes the identity sink
            if self.llm is not None and self._chunk >= 2 and self.director.wants_rewrite(new_text):
                llm_caption = self.llm.cached(new_text)
                if not llm_caption:
                    rid = self.llm.request(new_text)
                    if rid is not None:  # keep playing what's on until the caption arrives
                        self._llm_pending = (new_text, rid, time.perf_counter())
                        new_text = None
        elif self._llm_pending is not None:
            raw, rid, t_req = self._llm_pending
            cap = self.llm.result(rid, raw)
            dt = time.perf_counter() - t_req
            if cap is not None or dt > self.llm_timeout_s:
                self._llm_pending = None
                new_text, llm_caption = raw, (cap or None)
                logger.info(f"rtg-character: LLM caption for {raw!r} after {dt:.2f} s: "
                            + (repr(cap) if cap else "none, using the rule-based caption"))
        if new_text is not None:
            cmd = self.director.send(new_text, self._chunk, caption=llm_caption)
            if cmd.kind in ("outfit", "scene") and self.identity.state.body_idx is not None:
                # optionally re-anchor the body a little after an acted change (act_settle_chunks, default 0)
                extra = self.act_settle_chunks if (cmd.kind == "outfit" and self.director.act_changes) else 0
                self._transition_kind = cmd.kind
                self._transition_from = self._chunk
                if (cmd.kind == "outfit" and self.director.act_changes and self.outerwear_keep_anchor
                        and self.director.last_change == "outerwear"):
                    # she puts it on with the old anchor in place; the window opens once she stands still, so the
                    # re-anchor captures a still frame (re-anchoring right after the act caught mid-motion frames
                    # and left the sweater grainy, p4h/p4i/p4k; with no window at all the jacket faded, p4m)
                    self._transition_from = self._chunk + self.director.act_chunks
                self._transition_until = self._transition_from + self.transition_chunks + extra
            self._last_sent = new_text
            logger.info(f"rtg-character: chunk {self._chunk} command {cmd.kind} "
                        f"({cmd.chunks if cmd.chunks is not None else 'hold'} chunks): {cmd.text!r}")
        st = self.identity.state
        transition = "none"
        if self._transition_until is not None and self._chunk < self._transition_from:
            transition = "pending"
        elif self._transition_until is not None:
            background_only = (self._transition_kind == "scene" and self.scene_tokens == "background"
                               and st.person_body_idx is not None)
            if self._chunk < self._transition_until:
                st.body_drop = True
                st.drop_keep = st.person_body_idx if background_only else None
                transition = "drop"
            else:
                st.body_drop = False
                st.drop_keep = None
                kv = self.state.get("kv_cache") or []
                if background_only:  # the newest frames' K/V: a re-encode locks in a half-formed scene (p4r)
                    ok = self.identity.refresh_body_sink(kv, idx=st.background_idx)
                elif self.refresh_mode == "reencode":
                    ok = self.identity.reencode_body_sink(kv, self._last_frame, self.state.get("conditioning_embeds"),
                                                          self.refresh_blur)
                else:
                    ok = self.identity.refresh_body_sink(kv)
                transition = "refresh" if ok else "refresh-skipped"
                self._transition_until = None
        composed, phase = self.director.prompt(self._chunk)
        kwargs["prompts"] = [{"text": composed, "weight": 100.0}]
        kwargs.pop("transition", None)  # the director owns the prompt; embedding blends would fight it
        # an action that ran out returns to neutral without LongLive's KV re-cache (no hitch; gradual). Phase 4
        # release: the automatic switch into the release caption re-caches (`release_recache`), so the end pose
        # is let go of at once; release -> neutral is soft again. User sends always re-cache.
        automatic = new_text is None
        if self.switch_mode == "soft":
            skip = True
        elif self.switch_mode == "hard":
            skip = False
        elif automatic and phase == "neutral" and self._last_phase in ("action", "hold", "release"):
            skip = not (self.return_recache and self._last_phase != "release")
        elif automatic and phase == "release" and self._last_phase in ("action", "hold"):
            skip = not self.release_recache
        else:
            skip = False
        kwargs["rtg_skip_recache"] = bool(skip)
        kwargs["rtg_recache_frames"] = (self.release_recache_frames if (automatic and phase == "release")
                                        else self.recache_frames)
        steps = kwargs.get("denoising_step_list")
        if not steps:
            kwargs["denoising_step_list"] = list(self.default_steps)
        elif (list(steps) == STOCK_STEPS and self.default_steps != STOCK_STEPS
              and not kwargs.get("rtg_honor_steps")):
            # the stream page's fallback, not a choice: use this pipeline's steps (any other list is honoured)
            kwargs["denoising_step_list"] = list(self.default_steps)
            if not self._warned_steps:
                self._warned_steps = True
                logger.info(f"rtg-character: the UI sent Scope's stock steps {STOCK_STEPS}; using "
                            f"{self.default_steps} (set any other step list in the UI to override)")
        starting = self.first_call or bool(kwargs.get("init_cache"))
        if starting and kwargs.get("video") is None and "first_frame_image" not in kwargs:
            kwargs["first_frame_image"] = str(self.start_image)
            kwargs["extension_mode"] = "firstframe"
        if starting:
            self.identity.on_reset()
            self._proc_ref = None  # Scope makes a new PipelineProcessor per stream
            self.stats = self._new_stats()
            self._log_t = None
            if self.interp is not None:
                self.interp.reset()
        prev_prompt = self.trace[-1]["prompt"] if self.trace else None
        switching = starting or composed != prev_prompt
        proc, q = self._scope_queue()
        waited = 0.0
        if self._pace_t0 is not None:  # time prepare() held this chunk back
            waited = time.perf_counter() - self._pace_t0
            self._pace_t0 = None
        if self.pacing and kwargs.get("rtg_pacing", True) and not starting and new_text is None:
            waited += self._pace_wait(proc, q)
        t0 = time.perf_counter()
        out = super().__call__(**kwargs)
        generated = out.get("video")  # the model's own frames (identity monitor, content rate)
        if generated is not None and self.refresh_mode == "reencode":
            self._last_frame = generated[-1].detach().clone()
        if self.interp is not None and generated is not None:
            out["video"] = self.interp(generated)
        if proc is not None and self.host_output and torch.is_tensor(out.get("video")) and out["video"].is_cuda:
            out["video"] = self._to_host_uint8(out["video"])
        torch.cuda.synchronize()
        gen = time.perf_counter() - t0
        n_gen = int(generated.shape[0]) if generated is not None else 0
        n = int(out["video"].shape[0]) if out.get("video") is not None else 0
        if n:
            self._frames_per_chunk = n
        if not switching and n_gen and 0.05 < gen < 3.0:
            self._gen_ema = gen if self._gen_ema is None else 0.9 * self._gen_ema + 0.1 * gen
            # content plays at <= 16 fps (Wan's rate); RIFE multiplies the delivered frames, not the content
            fps = min(16.0, 0.97 * n_gen / self._gen_ema) * (n / n_gen)
            if self.frame_rate is None or abs(fps - self.frame_rate) / self.frame_rate > 0.02:
                self.frame_rate = round(fps, 2)
                set_ndi_fps(self.frame_rate)  # what the NDI output declares (ndi_out.py)
        if self.frame_rate:
            out["frame_rate"] = self.frame_rate
        dropped = 0
        if q is not None and n and not starting:  # Scope queues these n frames right after we return
            dropped = max(0, n - (q.maxsize - q.qsize()))
        s = self.stats
        s["chunks"] += 1
        s["frames"] += n
        s["gen_frames"] += n_gen
        s["gen_s"] += gen
        s["wait_s"] += waited
        s["dropped"] += dropped
        now = time.perf_counter()
        if self._log_t is None:
            self._log_t = now
        elif now - self._log_t >= 10.0 and s["gen_s"] > 0:
            self._log_t = now
            logger.info(f"rtg-character: {s['frames']} frames in {s['chunks']} chunks; generating at "
                        f"{s['gen_frames'] / s['gen_s']:.1f} fps (waits excluded"
                        + (", RIFE included" if self.interp is not None else "")
                        + f"), playback {self.frame_rate} fps, "
                        f"waited {s['wait_s']:.1f} s, est. dropped {s['dropped']} frames"
                        + (f", queue {q.qsize()}/{q.maxsize}" if q is not None else "")
                        + (f", DiT forwards {self.graphs.stats['replays']} graphed / {self.graphs.stats['eager']} eager"
                           if self.graphs is not None else "")
                        + f", VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated / "
                          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} reserved (this process)")
        self.trace.append({"chunk": self._chunk, "phase": phase, "soft": kwargs["rtg_skip_recache"],
                           "prompt": composed, "frame_rate": self.frame_rate, "transition": transition,
                           "gen_ms": round(gen * 1000, 1), "wait_ms": round(waited * 1000, 1),
                           "queue": q.qsize() if q is not None else None, "dropped": dropped})
        self._last_phase = phase
        self._chunk += 1
        try:
            self.identity.after_chunk(generated)
        except Exception as e:  # never let the monitor break the stream
            logger.debug(f"rtg-character: after_chunk failed: {e}")
        return out


def install_soft_switch(pipe) -> bool:
    """Replace LongLive's re-cache block with one that can skip the KV re-cache for a chunk
    (state `rtg_skip_recache`). The cross-attention cache is still reset by SetupCachesBlock, so the new
    prompt takes effect; only the window's K/V keep the old prompt's influence and fade out naturally."""
    from scope.core.pipelines.longlive.blocks import RecacheFramesBlock

    from scope.core.pipelines.wan2_1.utils import initialize_crossattn_cache

    class SoftSwitchRecacheBlock(RecacheFramesBlock):
        """Stock LongLive re-cache, plus: skip it (`rtg_skip_recache`), or re-cache only the newest
        `rtg_recache_frames` latent frames instead of up to 12 (Phase 3: the full re-cache is the ~0.6 s
        prompt-switch hitch; the newest frames matter most for the next chunk)."""

        @torch.no_grad()
        def __call__(self, components, state):
            bs = self.get_block_state(state)
            if bs.current_start_frame == 0 or not bs.conditioning_embeds_updated:
                return super().__call__(components, state)
            if state.get("rtg_skip_recache", False):
                self.set_block_state(state, bs)
                return components, state
            cap = int(state.get("rtg_recache_frames", 0) or 0)
            if cap <= 0 or not components.config.global_sink:
                return super().__call__(components, state)
            cfg = components.config
            p = next(components.generator.model.parameters())
            scale = cfg.vae_spatial_downsample_factor * cfg.patch_embedding_spatial_downsample_factor
            L = (bs.height // scale) * (bs.width // scale)
            n = min(bs.current_start_frame, cfg.local_attn_size, cap)
            start = bs.current_start_frame - n
            frames = bs.recache_buffer[:, -n:].contiguous().to(p.device)
            components.generator(
                noisy_image_or_video=frames,
                conditional_dict={"prompt_embeds": bs.conditioning_embeds},
                timestep=torch.zeros([1, n], device=frames.device, dtype=torch.int64),
                kv_cache=bs.kv_cache,
                crossattn_cache=bs.crossattn_cache,
                kv_bank=bs.kv_bank,
                update_bank=False,
                q_bank=True,
                update_cache=True,
                is_recache=True,
                current_start=start * L,
                sink_recache_after_switch=False,
            )
            bs.crossattn_cache = initialize_crossattn_cache(
                generator=components.generator, batch_size=1, dtype=p.dtype, device=p.device,
                crossattn_cache_existing=bs.crossattn_cache,
            )
            self.set_block_state(state, bs)
            return components, state

    subs = getattr(pipe.blocks, "sub_blocks", None)
    if subs is None or "recache_frames" not in subs:
        logger.warning("rtg-character: recache block not found; soft switch disabled")
        return False
    subs["recache_frames"] = SoftSwitchRecacheBlock()
    return True
