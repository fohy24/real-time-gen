"""Embedding bank: serve cached UMT5 prompt embeddings and keep the text encoder in CPU RAM.

Scope's resident UMT5-XXL (~6.7 GB fp8) oversubscribes a 16 GB card next to the DiT + VACE (Phase 0:
the GPU sits at 100% at ~80 W and crawls). Here the encoder stays in page-locked CPU RAM, from load on
(`text_encoder_on_cpu`), and a new prompt is encoded by streaming its blocks through the GPU (~0.18 s,
streaming_encoder.py). Embeddings are cached in memory and on disk.
"""

from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager
from pathlib import Path

import torch


@contextmanager
def text_encoder_on_cpu():
    """Keep Scope's UMT5 text encoder in CPU RAM while a Wan pipeline loads. LongLivePipeline.__init__ moves it
    to the GPU: 6.7 GB next to the DiT, VACE and the not-yet-merged LoRA, a ~10.3 GiB load-time peak (Phase 3).
    The embedding bank never needs it there: it streams the encoder block by block (streaming_encoder.py)."""
    import os

    from scope.core.pipelines.wan2_1.components import WanTextEncoderWrapper

    if os.environ.get("RTG_TE_GPU_LOAD") == "1":  # A/B switch: Scope's own load path (encoder on the GPU)
        yield
        return
    own = WanTextEncoderWrapper.__dict__.get("to")

    def stay_on_cpu(self, *args, **kwargs):
        return self

    WanTextEncoderWrapper.to = stay_on_cpu
    try:
        yield
    finally:
        if own is None:
            del WanTextEncoderWrapper.to
        else:
            WanTextEncoderWrapper.to = own


class EmbeddingBankEncoder(torch.nn.Module):
    """Drop-in for Scope's WanTextEncoderWrapper (`text_encoder` component).

    With `cache_dir`, embeddings are also stored on disk (one ~4 MB file per prompt, keyed by the prompt
    text), so a vocabulary encoded once is loaded instantly next time instead of re-running UMT5-XXL.
    """

    def __init__(self, real: torch.nn.Module, device: torch.device, cache_dir: Path | None = None):
        super().__init__()
        self._real = [real]  # list: keep it out of this module's parameters/.to()
        self._dev = device
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.bank: dict[str, torch.Tensor] = {}
        self.swaps = 0
        self.swap_s: list[float] = []
        self.disk_hits = 0
        self._stream = None  # StreamingT5: layer-streamed GPU encode from pinned CPU memory
        self.encodes = 0
        self.encode_s: list[float] = []

    def enable_streaming(self) -> None:
        """Park the encoder in pinned CPU RAM and encode new prompts block by block on the GPU (~0.2 s,
        ~0.6 GB VRAM) instead of moving the whole 6.7 GB encoder over (4-12 s, and mid-stream it spilled
        into host RAM)."""
        from .streaming_encoder import StreamingT5

        self._real[0].to("cpu")
        torch.cuda.empty_cache()
        self._stream = StreamingT5(self._real[0], self._dev)

    @property
    def device(self):
        return self._dev

    def _encode(self, texts: list[str]) -> torch.Tensor:
        if self._stream is not None:
            out = self._stream(texts)["prompt_embeds"].detach()
            self.encodes += 1
            self.encode_s.append(self._stream.last_s)
            return out
        real = self._real[0]
        on_cpu = next(real.parameters()).device.type == "cpu"
        t0 = time.perf_counter()
        if on_cpu:
            real.to(self._dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = real(text_prompts=texts)["prompt_embeds"].detach()
        if on_cpu:
            real.to("cpu")
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self.swaps += 1
            self.swap_s.append(time.perf_counter() - t0)
        return out

    def _cache_path(self, text: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{hashlib.sha1(text.encode('utf-8')).hexdigest()[:20]}.pt"

    def precompute(self, texts: list[str]) -> None:
        # One prompt at a time: a batched UMT5-XXL pass over 11 x 512 tokens next to the DiT + VACE
        # surfaced in WSL as "CUDA error: unknown" (Phase 1).
        for t in dict.fromkeys(texts):
            if t in self.bank:
                continue
            p = self._cache_path(t)
            if p is not None and p.exists():
                self.bank[t] = torch.load(p, map_location="cpu").to(self._dev)
                self.disk_hits += 1
                continue
            emb = self._encode([t])[0]
            self.bank[t] = emb
            if p is not None:
                try:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(emb.detach().cpu(), p)
                except OSError:
                    pass

    def park(self) -> None:
        if self._stream is None:
            self._real[0].to("cpu")
        torch.cuda.empty_cache()

    def embeds(self, text: str) -> torch.Tensor:
        """[1, L, C] embedding of one prompt (encodes it if new)."""
        self.precompute([text])
        return self.bank[text].unsqueeze(0).to(self._dev)

    def forward(self, text_prompts: list[str]) -> dict:
        self.precompute(text_prompts)
        return {"prompt_embeds": torch.stack([self.bank[t] for t in text_prompts]).to(self._dev)}


def install_embedding_bank(pipe, prompts: list[str], cache_dir: Path | None = None,
                           streaming: bool = True) -> EmbeddingBankEncoder:
    real = pipe.components.text_encoder
    if isinstance(real, EmbeddingBankEncoder):
        real.precompute(prompts)
        return real
    bank = EmbeddingBankEncoder(real, torch.device("cuda"), cache_dir)
    if streaming:
        bank.enable_streaming()
    bank.precompute(prompts)
    bank.park()
    pipe.components.add("text_encoder", bank)
    return bank


def merge_builtin_lora(pipe) -> bool:
    """Merge LongLive's rank-256 PEFT LoRA into the base weights (+33% speed in Phase 0)."""
    gen = pipe.components.generator
    if hasattr(gen.model, "merge_and_unload"):
        gen.model = gen.model.merge_and_unload()
        torch.cuda.empty_cache()
        return True
    return False
