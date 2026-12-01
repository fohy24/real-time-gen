"""Why is Scope's FP8 path 3.5x slower than BF16 on sm_120? Time the GEMMs in isolation.

Shapes are one LongLive chunk at 576x320: 3 latent frames x 720 tokens = 2160 rows, model dim 1536,
FFN dim 8960. Compares:
  bf16        plain nn.Linear
  scaled_mm   torch._scaled_mm on pre-quantized fp8 tensors (the raw FP8 tensor-core GEMM)
  ao_tensor   torchao Float8DynamicActivationFloat8WeightConfig(PerTensor)   <- what Scope uses
  ao_row      same with PerRow scaling
and each torchao variant eager vs torch.compile.

Run inside Scope's env:  cd ~/src/scope && uv run python /mnt/c/git/projects/real-time-gen/bench/fp8_check.py
"""

import copy
import time

import torch

torch.manual_seed(0)
dev = "cuda"
M = 2160
SHAPES = [(1536, 1536), (1536, 8960), (8960, 1536)]  # (in, out)


def timeit(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def tflops(ms, k, n):
    return 2 * M * k * n / (ms / 1000) / 1e12


print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
from torchao.quantization.quant_api import (  # noqa: E402
    Float8DynamicActivationFloat8WeightConfig,
    PerRow,
    PerTensor,
    quantize_,
)

for k, n in SHAPES:
    x = torch.randn(M, k, device=dev, dtype=torch.bfloat16)
    lin = torch.nn.Linear(k, n, bias=True, device=dev, dtype=torch.bfloat16).eval()
    res = {}
    with torch.no_grad():
        res["bf16"] = timeit(lambda: lin(x))

        # Raw FP8 GEMM: inputs already quantized, per-tensor scales.
        xf = x.to(torch.float8_e4m3fn)
        wf = lin.weight.to(torch.float8_e4m3fn).t()  # column-major B as _scaled_mm expects
        one = torch.ones((), device=dev)
        try:
            res["scaled_mm"] = timeit(
                lambda: torch._scaled_mm(xf, wf, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
            )
        except Exception as e:  # noqa: BLE001
            res["scaled_mm"] = f"FAIL {type(e).__name__}: {str(e)[:80]}"

        for name, gran in [("ao_tensor", PerTensor()), ("ao_row", PerRow())]:
            q = copy.deepcopy(lin)
            try:
                quantize_(q, Float8DynamicActivationFloat8WeightConfig(granularity=gran))
                res[name] = timeit(lambda: q(x))
                qc = torch.compile(q, mode="max-autotune-no-cudagraphs")
                res[name + "_compiled"] = timeit(lambda: qc(x))
            except Exception as e:  # noqa: BLE001
                res[name] = f"FAIL {type(e).__name__}: {str(e)[:80]}"

    line = f"in={k:5d} out={n:5d} |"
    for key, v in res.items():
        line += f" {key}: {v:.3f} ms ({tflops(v, k, n):.0f} TF)" if isinstance(v, float) else f" {key}: {v}"
        line += " |"
    print(line, flush=True)
