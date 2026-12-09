import os, time
os.environ["NEO_EMEANS_NO_FAISS"] = "1"
import torch
from neo_e_means.triton_topm import topm_triton
from neo_e_means import torch_backend as tb
def T(f, r=10):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(r): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / r * 1e3
torch.manual_seed(0)
for B, k, d, m in [(65536, 1024, 32, 5), (65536, 1024, 64, 5), (65536, 1000, 17, 8), (262144, 16384, 128, 5), (262144, 4096, 768, 5), (4096, 64, 32, 5)]:
    x = torch.randn(B, d, device="cuda"); C = torch.randn(k, d, device="cuda"); cn = (C * C).sum(1)
    ref_d = torch.cdist(x.double(), C.double()).pow(2)
    rv, ri = torch.topk(ref_d, m, 1, largest=False)
    out = []
    for prec in ("ieee", "tf32", "bf16"):
        v, i = topm_triton(x, C, cn, m, prec)
        agree = (i == ri).float().mean().item()
        err = ((v.double() - rv).abs() / rv.clamp_min(1)).max().item()
        out.append("%s %.2fms idx-agree %.4f relerr %.1e" % (prec, T(lambda: topm_triton(x, C, cn, m, prec)), agree, err))
    tb._TOPM_GROUP = 10 ** 9; tb._TOPM_CHUNK = 32768
    base = T(lambda: tb._topm(x, C, cn, m))
    print("B=%d k=%d d=%d m=%d | torch topk %.2fms | " % (B, k, d, m, base) + " | ".join(out))
