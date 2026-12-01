"""The plugin's KV-cache update (identity.py `wrap_cache_updates` / `apply_kv_updates`) against Scope's LongLive
`_apply_cache_updates`, on random caches: window roll + insert, direct insert, recompute (no index write), a
protected sink, an empty write, and layers already written during the forward ("applied"). Must be exact.

  cd ~/src/scope && uv run --no-sync python /mnt/c/git/projects/real-time-gen/plugins/rtg-character/tests/kv_update_check.py
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "plugins" / "rtg-character" / "src"))

from rtg_character import identity as idm  # noqa: E402

DEV = torch.device("cuda")
H, D, KV, SINK, N = 4, 8, 96, 24, 24  # tiny: 4 "frames" of 24 tokens in a 96-token window


def caches(n_layers: int, seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for _ in range(n_layers):
        out.append({
            "k": torch.randn(1, KV, H, D, device=DEV, generator=g, dtype=torch.bfloat16),
            "v": torch.randn(1, KV, H, D, device=DEV, generator=g, dtype=torch.bfloat16),
            "global_end_index": torch.tensor([7 * N], dtype=torch.long, device=DEV),
            "local_end_index": torch.tensor([KV], dtype=torch.long, device=DEV),
        })
    return out


def infos(seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def new(n):
        return (torch.randn(1, n, H, D, device=DEV, generator=g, dtype=torch.bfloat16),
                torch.randn(1, n, H, D, device=DEV, generator=g, dtype=torch.bfloat16))

    k1, v1 = new(N)
    k2, v2 = new(N)
    k3, v3 = new(N - 8)
    roll = {"action": "roll_and_insert", "sink_tokens": SINK, "num_rolled_tokens": KV - SINK - N,
            "num_evicted_tokens": N, "local_start_index": KV - N, "local_end_index": KV,
            "write_start_index": KV - N, "write_end_index": KV, "new_k": k1, "new_v": v1,
            "current_end": 8 * N, "is_recompute": False}
    direct = {"action": "direct_insert", "local_start_index": KV - N, "local_end_index": KV,
              "write_start_index": KV - N, "write_end_index": KV, "new_k": k2, "new_v": v2,
              "current_end": 7 * N, "is_recompute": True}
    protected = {"action": "direct_insert", "local_start_index": SINK - 8, "local_end_index": SINK + N - 8,
                 "write_start_index": SINK, "write_end_index": SINK + N - 8, "new_k": k3, "new_v": v3,
                 "current_end": 5 * N, "is_recompute": True}
    empty = {"action": "direct_insert", "local_start_index": KV - N, "local_end_index": KV,
             "write_start_index": KV, "write_end_index": KV, "new_k": k2[:, :0], "new_v": v2[:, :0],
             "current_end": 9 * N, "is_recompute": False}
    return [(0, (8 * N, KV, roll)), (1, (7 * N, KV, direct)), (2, (5 * N, SINK + N - 8, protected)),
            (3, (9 * N, KV, empty)), (4, (6 * N, KV - N, None))]


def main() -> int:
    from scope.core.pipelines.longlive.modules.causal_model import CausalWanModel

    ref = caches(5, 1)
    ours = caches(5, 1)
    CausalWanModel._apply_cache_updates(None, ref, infos(2))
    st = idm.IdentityState(idm.IdentityConfig())
    model = types.SimpleNamespace(_apply_cache_updates=lambda *a, **k: None)
    idm.wrap_cache_updates(model, st.mirror, st)
    model._apply_cache_updates(ours, infos(2))
    ok = True
    for i, (a, b) in enumerate(zip(ref, ours)):
        for name in ("k", "v", "global_end_index", "local_end_index"):
            same = torch.equal(a[name], b[name])
            ok &= same
            if not same:
                print(f"layer {i} {name}: DIFFERENT")
        ge, le = st.mirror.read(b)
        ok &= (ge, le) == (int(a["global_end_index"].item()), int(a["local_end_index"].item()))
    # a layer written during the forward ("applied") must not be written again
    pre = caches(1, 3)
    snap = {k: v.clone() for k, v in pre[0].items()}
    model._apply_cache_updates(pre, [(0, (8 * N, KV, {"action": "roll_and_insert", "is_recompute": False,
                                                       "applied": True}))])
    ok &= torch.equal(pre[0]["k"], snap["k"]) and torch.equal(pre[0]["v"], snap["v"])
    ok &= int(pre[0]["global_end_index"].item()) == 8 * N
    print("kv update: " + ("EXACT" if ok else "DIFFERENT"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
