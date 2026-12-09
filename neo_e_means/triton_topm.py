"""Fused distance + per-tile top-m kernel for CUDA (Triton).

e-means gets most of its GPU speed from fusing the distance GEMM with the
argmin so the B x k distance matrix never reaches HBM. NEO needs the m nearest
centroids instead of one. This kernel computes a BLOCK_M x BLOCK_N distance
tile in registers and writes only that tile's m smallest entries per row, so
the HBM traffic drops from B*k to B*(k/BLOCK_N)*m values. A torch.topk over
those survivors then gives the exact top-m (the m nearest of a row are among
the m nearest of its tiles).
"""

import torch
import triton
import triton.language as tl

__all__ = ["topm_triton"]


@triton.jit
def _tile_topm_kernel(X, C, XN, CN, OUT_D, OUT_I, B, K, D, stride_x, stride_c, n_tiles,
                      M: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_D: tl.constexpr, PREC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    rn = pid_n * BLOCK_N + cols
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        rd = d0 + tl.arange(0, BLOCK_D)
        a = tl.load(X + rm[:, None] * stride_x + rd[None, :],
                    mask=(rm[:, None] < B) & (rd[None, :] < D), other=0.0)
        b = tl.load(C + rn[None, :] * stride_c + rd[:, None],
                    mask=(rn[None, :] < K) & (rd[:, None] < D), other=0.0)
        acc += tl.dot(a, b, input_precision=PREC)
    xn = tl.load(XN + rm, mask=rm < B, other=0.0)
    cn = tl.load(CN + rn, mask=rn < K, other=0.0)
    dist = xn[:, None] + cn[None, :] - 2.0 * acc
    dist = tl.where(rn[None, :] < K, dist, float("inf"))
    base = (rm.to(tl.int64) * n_tiles + pid_n) * M
    for j in tl.static_range(M):
        v = tl.min(dist, axis=1)
        i = tl.argmin(dist, axis=1)
        tl.store(OUT_D + base + j, v, mask=rm < B)
        tl.store(OUT_I + base + j, pid_n * BLOCK_N + i, mask=rm < B)
        dist = tl.where(cols[None, :] == i[:, None], float("inf"), dist)


def topm_triton(x, C, cn, m, precision="tf32", block_m=64, block_n=128):
    """Exact top-m (squared L2, ascending) of x (B, d) against C (k, d) on CUDA.

    ``precision``: "ieee" (true FP32), "tf32" (A100 tensor cores, ~1e-3
    relative error on dot products) or "bf16" (inputs cast to BF16, FP32
    accumulate, as e-means' default GPU path).
    """
    B, d = x.shape
    k = C.shape[0]
    if precision == "bf16":
        xk, Ck, prec = x.to(torch.bfloat16), C.to(torch.bfloat16), "ieee"
    else:
        xk, Ck, prec = x.contiguous(), C.contiguous(), precision
    n_tiles = triton.cdiv(k, block_n)
    mm = min(m, block_n)
    out_d = torch.empty((B, n_tiles * mm), device=x.device, dtype=torch.float32)
    out_i = torch.empty((B, n_tiles * mm), device=x.device, dtype=torch.int32)
    xn = (x * x).sum(1)
    block_d = 16 if d <= 16 else 32 if d <= 32 else 64
    grid = (triton.cdiv(B, block_m), n_tiles)
    _tile_topm_kernel[grid](xk, Ck, xn, cn, out_d, out_i, B, k, d, xk.stride(0), Ck.stride(0),
                            n_tiles, M=mm, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=block_d,
                            PREC=prec, num_warps=4, num_stages=2)
    if n_tiles * mm == m:
        v, j = out_d, None
        order = torch.argsort(v, dim=1)
        return v.gather(1, order).clamp_min_(0), out_i.gather(1, order).long()
    v, j = torch.topk(out_d, m, dim=1, largest=False, sorted=True)
    return v.clamp_min_(0), out_i.gather(1, j).long()
