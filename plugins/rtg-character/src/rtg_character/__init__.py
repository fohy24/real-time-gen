"""rtg-character: real-time character streaming on LongLive (Daydream Scope plugin).

- identity.py        training-free identity layer (reference KV anchors, RoPE re-positioning, DVA, ACG)
- drift.py           ArcFace drift monitor (sidecar process) feeding DVA
- embedding_bank.py  cached prompt embeddings with the text encoder parked in CPU RAM; LoRA merge
- pipeline.py        the Scope pipeline "rtg-character" (registered by plugin.py)
"""

__version__ = "0.2.0"
