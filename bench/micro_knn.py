"""Microbenchmark of top-m search kernels for one e-means-sized batch.

Run twice: once plain (faiss + NumPy), once with TORCH=1 (Torch CPU/MPS).
faiss and torch each ship libomp on macOS and cannot share a process.
"""
import os
import sys
import time

import numpy as np

B, k, d = (int(a) for a in (sys.argv[1:4] if len(sys.argv) > 3 else (32768, 1024, 64)))
rng = np.random.default_rng(0)
x = rng.standard_normal((B, d)).astype("f4")
c = rng.standard_normal((k, d)).astype("f4")


def t(f, r=5):
    f()
    s = time.perf_counter()
    for _ in range(r):
        f()
    return (time.perf_counter() - s) / r * 1e3


print("B=%d k=%d d=%d  (%.2f GFLOP per batch)" % (B, k, d, 2 * B * k * d / 1e9))
if not os.environ.get("TORCH"):
    import faiss
    from neo_e_means._assign import _topm_numpy
    print("faiss threads", faiss.omp_get_max_threads())
    for m in (1, 2, 5, 8, 16):
        print("faiss.knn m=%-2d       %7.1f ms" % (m, t(lambda: faiss.knn(x, c, m))))
    print("numpy matmul only    %7.1f ms" % t(lambda: x @ c.T))
    print("numpy topm m=5       %7.1f ms" % t(lambda: _topm_numpy(x, c, 5)))
else:
    import torch
    print("torch", torch.__version__, "threads", torch.get_num_threads(),
          "mps", torch.backends.mps.is_available())
    xt, ct = torch.from_numpy(x), torch.from_numpy(c)

    def tk(xt, ct, m=5, sync=lambda: None):
        dd = torch.addmm((ct * ct).sum(1)[None], xt, ct.T, alpha=-2)
        v, i = torch.topk(dd, m, largest=False)
        sync()
        return v, i

    print("torch cpu matmul     %7.1f ms" % t(lambda: xt @ ct.T))
    print("torch cpu topk m=5   %7.1f ms" % t(lambda: tk(xt, ct)))
    if torch.backends.mps.is_available():
        xm, cm = xt.to("mps"), ct.to("mps")
        sync = torch.mps.synchronize
        print("torch mps matmul     %7.1f ms" % t(lambda: (xm @ cm.T, sync())))
        for m in (1, 5, 16):
            print("torch mps topk m=%-2d  %7.1f ms" % (m, t(lambda: tk(xm, cm, m, sync))))
        print("torch mps m=5 +H2D/D2H %5.1f ms" % t(
            lambda: [a.cpu() for a in tk(torch.from_numpy(x).to("mps"), cm, 5, sync)]))
