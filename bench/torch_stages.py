import os, sys, time
os.environ["NEO_EMEANS_NO_FAISS"] = "1"
import numpy as np, torch
from neo_e_means.torch_backend import _topm, _neo_select_t
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "mps")
S = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
n, d, k, m, B = 1000000, 64, 1024, 5, 65536
x = torch.randn(n, d, device=dev); C = torch.randn(k, d, device=dev); order = torch.randperm(n, device=dev)
axes = torch.nn.functional.normalize(torch.randn(k, d, device=dev), dim=1)
sums = torch.zeros(k, d, device=dev); counts = torch.zeros(k, device=dev); bU = torch.zeros(k, d, device=dev); bR = torch.zeros(k, device=dev)
T = {}
def tm(name, f, r=10):
    out = f(); S(); t = time.perf_counter()
    for _ in range(r): out = f()
    S(); T[name] = (time.perf_counter() - t) / r * 1e3; return out
ids = order[:B]
xb = tm("gather", lambda: x[ids])
cn = (C * C).sum(1)
dist, idx = tm("topm", lambda: _topm(xb, C, cn, m))
mask = tm("select", lambda: _neo_select_t(dist, 655, 7208))
w = mask.float()
def s1():
    sums.zero_(); counts.zero_()
    for j in range(m):
        sums.index_add_(0, idx[:, j], xb * w[:, j:j + 1]); counts.index_add_(0, idx[:, j], w[:, j])
tm("sums(m index_add)", s1)
def s2():  # alternative: primary rows unweighted + flat gather of the extra memberships
    sums.zero_(); counts.zero_()
    lab = torch.where(mask, idx, torch.full_like(idx, k))  # dump slot k for non-members
    flat = lab.view(-1)
    big = torch.zeros(k + 1, d, device=dev)
    big.index_add_(0, flat, xb.repeat_interleave(m, 0)); return big
tm("sums(repeat)", s2)
def rem():
    p = w[:, 0]; lab = idx[:, 0]; y = xb - C[lab]; pr = (y * axes[lab]).sum(1) * p
    bU.index_add_(0, lab, y * pr[:, None]); gap = (dist[:, 1] - dist[:, 0]) * p; bR.index_add_(0, lab, gap)
tm("removal", rem)
def ema():
    N = torch.ones(k, device=dev); mass = N + 0.1 * counts
    wg = torch.where(counts > 0, 0.1 * counts / mass, torch.zeros_like(mass)); mean = sums / counts.clamp_min(1)[:, None]
    C.add_(wg[:, None] * (mean - C)); nrm = bU.norm(dim=1, keepdim=True); return torch.where(nrm > 0, bU / nrm.clamp_min(1e-38), axes)
tm("ema+axes", ema)
print(dev, "  ".join("%s %.2fms" % kv for kv in T.items()), " total %.1fms" % sum(T.values()))
