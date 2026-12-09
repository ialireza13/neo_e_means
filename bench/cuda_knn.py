"""Tune the device top-m on CUDA: chunk size, two-stage vs direct topk, GEMM precision."""
import os, sys, time
os.environ["NEO_EMEANS_NO_FAISS"] = "1"
import torch
from neo_e_means import torch_backend as tb
dev = "cuda"
def T(f, r=20):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(r): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / r * 1e3
for (B, k, d) in [(65536, 1024, 32), (65536, 1024, 64), (262144, 16384, 128), (262144, 4096, 768)]:
    x = torch.randn(B, d, device=dev); C = torch.randn(k, d, device=dev); cn = (C * C).sum(1)
    res = []
    for chunk in (32768, 131072, 1 << 30):
        for g in (128, 10 ** 9):
            tb._TOPM_CHUNK, tb._TOPM_GROUP = chunk, g
            for dt in (None, torch.bfloat16):
                ms = T(lambda: tb._topm(x, C, cn, 5, dt))
                res.append((ms, chunk, "2stage" if g == 128 else "direct", "bf16" if dt else "fp32"))
    res.sort()
    tf = 2 * B * k * d / (res[0][0] * 1e-3) / 1e12
    print("B=%d k=%d d=%d  best %.2fms (%.0f TFLOP/s eff) %s | fp32 best %s" % (
        B, k, d, res[0][0], tf, res[0][1:], next(r for r in res if r[3] == "fp32")))
