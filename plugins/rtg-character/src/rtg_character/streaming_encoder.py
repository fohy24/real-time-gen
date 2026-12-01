"""Layer-streamed UMT5-XXL text encoding: the encoder stays in page-locked CPU RAM, and each of its 24 blocks
visits the GPU only while it runs, through two fixed GPU buffers (double-buffered on a side stream).

Why: moving the whole 6.7 GB encoder onto the GPU for every new prompt took 4-12 s, and mid-stream it pushed
VRAM past the card, so the driver spilled into host RAM. Encoding on the CPU instead takes 8-10 s. Streaming
the blocks: ~0.18 s per prompt. The two preallocated buffers keep the VRAM cost fixed (~0.6 GB); allocating a
fresh tensor per block made PyTorch's caching allocator hold several GB afterwards (Phase 3 profile).
"""

from __future__ import annotations

import time

import torch


class StreamingT5:
    def __init__(self, wrapper, device: torch.device | str = "cuda"):
        self.w = wrapper
        self.dev = torch.device(device)
        enc = wrapper.text_encoder
        enc.to("cpu")
        self._pinned: dict[int, list[tuple[torch.nn.Parameter, torch.Tensor]]] = {}
        self.registered = 0
        cudart = torch.cuda.cudart()
        for i, blk in enumerate(enc.blocks):
            pairs = []
            for p in blk.parameters():
                t = p.data.contiguous()
                # page-lock the existing memory in place (no copy; torch's pinned allocator would round every
                # tensor up to a power of two: +4 GB RSS for this encoder)
                err = cudart.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 0)
                if int(err) == 0:
                    self.registered += 1
                else:
                    t = t.pin_memory()
                p.data = t
                pairs.append((p, t))
            self._pinned[i] = pairs
        # every block has the same parameter shapes: two fixed GPU buffers, reused for all 24 blocks
        shapes0 = [(t.shape, t.dtype) for _, t in self._pinned[0]]
        for i in self._pinned:
            assert [(t.shape, t.dtype) for _, t in self._pinned[i]] == shapes0, "UMT5 blocks differ in shape"
        self.bufs = [[torch.empty(s, dtype=d, device=self.dev) for s, d in shapes0] for _ in range(2)]
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]  # copy into buffer k finished
        self.done = [torch.cuda.Event(), torch.cuda.Event()]  # last block using buffer k finished
        self.norm = enc.norm.to(self.dev)  # final norm stays on the GPU (tiny)
        self.stream = torch.cuda.Stream(device=self.dev)
        self.last_s = 0.0

    def _load(self, i: int) -> None:
        k = i % 2
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.done[k])  # the block that used buffer k before has finished
            for buf, (_, cpu) in zip(self.bufs[k], self._pinned[i], strict=True):
                buf.copy_(cpu, non_blocking=True)
            self.ready[k].record(self.stream)

    @torch.no_grad()
    def __call__(self, text_prompts: list[str]) -> dict:
        t0 = time.perf_counter()
        w, enc = self.w, self.w.text_encoder
        ids, mask = w.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        seq_lens = mask.gt(0).sum(dim=1).long()
        x = enc.token_embedding(ids)  # lookup on the CPU: only the used rows of the 1 GB table move
        x = x.to(self.dev, dtype=torch.bfloat16)
        m = mask.to(self.dev)
        e = enc.pos_embedding(x.size(1), x.size(1)).to(self.dev) if enc.shared_pos else None
        main = torch.cuda.current_stream(self.dev)
        n = len(enc.blocks)
        self._load(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, blk in enumerate(enc.blocks):
                k = i % 2
                main.wait_event(self.ready[k])
                for (p, _), buf in zip(self._pinned[i], self.bufs[k], strict=True):
                    p.data = buf
                if i + 1 < n:
                    self._load(i + 1)  # prefetch the next block into the other buffer
                x = blk(x, m, pos_bias=e)
                self.done[k].record(main)
                for p, cpu in self._pinned[i]:
                    p.data = cpu  # back to the page-locked host copy
            x = self.norm(x)
        for u, v in zip(x, seq_lens, strict=False):
            u[v:] = 0.0
        torch.cuda.synchronize(self.dev)
        self.last_s = time.perf_counter() - t0
        return {"prompt_embeds": x}
