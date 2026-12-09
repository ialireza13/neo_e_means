# NEO-e-means toy experiments

## Paper protocol on synth1-3 (best of 5 runs by objective)

| dataset | method | avg F1 | unassigned / true outliers | outlier F1 |
|---|---|---|---|---|
| synth2 (paper file) | k-means | 0.948 | 0 / 5 | 0.00 |
| synth2 (paper file) | e-means | 0.948 | 0 / 5 | 0.00 |
| synth2 (paper file) | e-means + NEO assign | 0.997 | 5 / 5 | 1.00 |
| synth2 (paper file) | NEO-K-Means | 0.996 | 5 / 5 | 1.00 |
| synth2 (paper file) | NEO-e-means (batch) | 0.992 | 5 / 5 | 1.00 |
| synth2 (paper file) | NEO-e-means (threshold) | 0.992 | 5 / 5 | 1.00 |
| synth1 (regenerated) | k-means | 0.952 | 0 / 0 | 1.00 |
| synth1 (regenerated) | e-means | 0.952 | 0 / 0 | 1.00 |
| synth1 (regenerated) | e-means + NEO assign | 0.952 | 0 / 0 | 1.00 |
| synth1 (regenerated) | NEO-K-Means | 0.952 | 0 / 0 | 1.00 |
| synth1 (regenerated) | NEO-e-means (batch) | 0.952 | 0 / 0 | 1.00 |
| synth1 (regenerated) | NEO-e-means (threshold) | 0.952 | 0 / 0 | 1.00 |
| synth3 (regenerated) | k-means | 0.952 | 0 / 6 | 0.00 |
| synth3 (regenerated) | e-means | 0.952 | 0 / 6 | 0.00 |
| synth3 (regenerated) | e-means + NEO assign | 0.953 | 6 / 6 | 1.00 |
| synth3 (regenerated) | NEO-K-Means | 0.953 | 6 / 6 | 1.00 |
| synth3 (regenerated) | NEO-e-means (batch) | 0.953 | 6 / 6 | 1.00 |
| synth3 (regenerated) | NEO-e-means (threshold) | 0.953 | 6 / 6 | 1.00 |

## Scaling on an A100 80GB server (30-core CPU quota) (d=32, alpha=0.1, beta=0.01, nearest-center distance 4 sigma)

Objective = exact NEO objective of the final centroids per point (lower is better); rel = relative to full-batch NEO-K-Means (25 iterations, same random init). Times are training only (+ post-hoc NEO assignment for k-means/e-means).

### n = 10,000, k = 16 (3 seeds)

| method | time (s) | train obj | rel. to NEO-K-Means | test obj | avg F1 | outlier F1 |
|---|---|---|---|---|---|---|
| e-means (faiss CPU) + NEO assign T=5 | 0.03 | 34.4354 | +0.29% | 34.3969 | 0.9812 | 1.000 |
| e-means (faiss GPU, Triton) + NEO assign T=5 | 0.06 | 34.4351 | +0.29% | 34.3968 | 0.9803 | 1.000 |
| k-means (Lloyd 25 it, faiss CPU) + NEO assign | 0.05 | 34.5085 | +0.51% | 34.4755 | 0.9614 | 1.000 |
| NEO-e-means (CPU, faiss) T=1 | 0.03 | 35.2466 | +2.66% | 35.1951 | 0.8070 | 1.000 |
| NEO-e-means (CPU, faiss) T=2 | 0.04 | 34.3386 | +0.01% | 34.2891 | 0.9599 | 1.000 |
| NEO-e-means (CPU, faiss) T=3 | 0.03 | 34.3367 | +0.01% | 34.2890 | 0.9720 | 1.000 |
| NEO-e-means (CPU, faiss) T=5 | 0.03 | 34.3348 | +0.00% | 34.2870 | 0.9787 | 1.000 |
| NEO-e-means (A100, TF32) T=1 | 0.11 | 35.2466 | +2.66% | 35.1951 | 0.8070 | 1.000 |
| NEO-e-means (A100, TF32) T=2 | 0.11 | 34.3386 | +0.01% | 34.2891 | 0.9599 | 1.000 |
| NEO-e-means (A100, TF32) T=3 | 0.09 | 34.3367 | +0.01% | 34.2890 | 0.9720 | 1.000 |
| NEO-e-means (A100, TF32) T=5 | 0.08 | 34.3348 | +0.00% | 34.2870 | 0.9787 | 1.000 |
| NEO-e-means (A100, FP32) T=3 | 0.09 | 34.3367 | +0.01% | 34.2890 | 0.9720 | 1.000 |
| NEO-e-means threshold (CPU) T=3 | 0.03 | 34.3369 | +0.01% | 34.2868 | 0.9718 | 1.000 |
| NEO-e-means threshold (A100, TF32) T=3 | 0.10 | 34.3369 | +0.01% | 34.2868 | 0.9718 | 1.000 |
| NEO-K-Means (full batch, 25 it, CPU) | 0.19 | 34.3344 | +0.00% | 34.2883 | 0.9803 | 1.000 |

### n = 100,000, k = 64 (3 seeds)

| method | time (s) | train obj | rel. to NEO-K-Means | test obj | avg F1 | outlier F1 |
|---|---|---|---|---|---|---|
| e-means (faiss CPU) + NEO assign T=5 | 0.40 | 33.9251 | +0.35% | 33.9651 | 0.9351 | 1.000 |
| e-means (faiss GPU, Triton) + NEO assign T=5 | 0.19 | 33.9618 | +0.46% | 34.0098 | 0.9255 | 1.000 |
| k-means (Lloyd 25 it, faiss CPU) + NEO assign | 0.68 | 34.1276 | +0.95% | 34.1681 | 0.8985 | 1.000 |
| NEO-e-means (CPU, faiss) T=1 | 0.10 | 34.2616 | +1.35% | 34.3009 | 0.7933 | 1.000 |
| NEO-e-means (CPU, faiss) T=2 | 0.18 | 33.7629 | -0.13% | 33.8000 | 0.9459 | 1.000 |
| NEO-e-means (CPU, faiss) T=3 | 0.24 | 33.7278 | -0.23% | 33.7627 | 0.9613 | 1.000 |
| NEO-e-means (CPU, faiss) T=5 | 0.39 | 33.7123 | -0.28% | 33.7479 | 0.9756 | 1.000 |
| NEO-e-means (A100, TF32) T=1 | 0.09 | 34.2616 | +1.35% | 34.3009 | 0.7933 | 1.000 |
| NEO-e-means (A100, TF32) T=2 | 0.10 | 33.7629 | -0.13% | 33.8000 | 0.9459 | 1.000 |
| NEO-e-means (A100, TF32) T=3 | 0.14 | 33.7278 | -0.23% | 33.7627 | 0.9613 | 1.000 |
| NEO-e-means (A100, TF32) T=5 | 0.13 | 33.7123 | -0.28% | 33.7479 | 0.9756 | 1.000 |
| NEO-e-means (A100, FP32) T=3 | 0.14 | 33.7278 | -0.23% | 33.7627 | 0.9613 | 1.000 |
| NEO-e-means threshold (CPU) T=3 | 0.24 | 33.7135 | -0.27% | 33.7484 | 0.9670 | 1.000 |
| NEO-e-means threshold (A100, TF32) T=3 | 0.13 | 33.7135 | -0.27% | 33.7484 | 0.9670 | 1.000 |
| NEO-K-Means (full batch, 25 it, CPU) | 1.91 | 33.8055 | +0.00% | 33.8385 | 0.9404 | 1.000 |

### n = 1,000,000, k = 256 (3 seeds)

| method | time (s) | train obj | rel. to NEO-K-Means | test obj | avg F1 | outlier F1 |
|---|---|---|---|---|---|---|
| e-means (faiss CPU) + NEO assign T=5 | 5.14 | 33.8527 | +1.58% | 33.8783 | 0.8188 | 1.000 |
| e-means (faiss GPU, Triton) + NEO assign T=5 | 1.43 | 33.8923 | +1.70% | 33.9133 | 0.8120 | 1.000 |
| k-means (Lloyd 25 it, faiss CPU) + NEO assign | 9.12 | 33.7413 | +1.25% | 33.7567 | 0.8537 | 1.000 |
| NEO-e-means (CPU, faiss) T=1 | 1.58 | 33.4697 | +0.43% | 33.4882 | 0.8150 | 1.000 |
| NEO-e-means (CPU, faiss) T=2 | 2.64 | 33.2261 | -0.30% | 33.2424 | 0.9560 | 1.000 |
| NEO-e-means (CPU, faiss) T=3 | 3.47 | 33.2350 | -0.27% | 33.2500 | 0.9605 | 1.000 |
| NEO-e-means (CPU, faiss) T=5 | 5.12 | 33.2290 | -0.29% | 33.2451 | 0.9682 | 1.000 |
| NEO-e-means (A100, TF32) T=1 | 0.21 | 33.4560 | +0.39% | 33.4660 | 0.8135 | 1.000 |
| NEO-e-means (A100, TF32) T=2 | 0.24 | 33.2338 | -0.28% | 33.2513 | 0.9521 | 1.000 |
| NEO-e-means (A100, TF32) T=3 | 0.29 | 33.2379 | -0.26% | 33.2541 | 0.9602 | 1.000 |
| NEO-e-means (A100, TF32) T=5 | 0.41 | 33.2201 | -0.32% | 33.2366 | 0.9736 | 1.000 |
| NEO-e-means (A100, FP32) T=3 | 0.30 | 33.2367 | -0.27% | 33.2531 | 0.9596 | 1.000 |
| NEO-e-means threshold (CPU) T=3 | 3.40 | 33.2356 | -0.27% | 33.2495 | 0.9545 | 1.000 |
| NEO-e-means threshold (A100, TF32) T=3 | 0.27 | 33.2262 | -0.30% | 33.2412 | 0.9593 | 1.000 |
| NEO-K-Means (full batch, 25 it, CPU) | 29.05 | 33.3261 | +0.00% | 33.3465 | 0.8956 | 1.000 |

### n = 10,000,000, k = 1024 (2 seeds)

| method | time (s) | train obj | rel. to NEO-K-Means | test obj | avg F1 | outlier F1 |
|---|---|---|---|---|---|---|
| e-means (faiss CPU) + NEO assign T=5 | 79.54 | 33.6268 | +2.57% | 33.6202 | 0.7221 | 1.000 |
| e-means (faiss GPU, Triton) + NEO assign T=5 | 26.54 | 33.6137 | +2.53% | 33.6149 | 0.7252 | 1.000 |
| k-means (Lloyd 25 it, faiss CPU) + NEO assign | 156.19 | 33.3653 | +1.77% | 33.3646 | 0.7888 | 1.000 |
| NEO-e-means (CPU, faiss) T=1 | 35.27 | 33.1577 | +1.14% | 33.1457 | 0.7190 | 1.000 |
| NEO-e-means (CPU, faiss) T=2 | 59.76 | 32.7318 | -0.16% | 32.7227 | 0.9463 | 1.000 |
| NEO-e-means (CPU, faiss) T=3 | 90.25 | 32.7460 | -0.12% | 32.7437 | 0.9510 | 1.000 |
| NEO-e-means (CPU, faiss) T=5 | 131.85 | 32.7502 | -0.11% | 32.7449 | 0.9506 | 1.000 |
| NEO-e-means (A100, TF32) T=1 | 2.46 | 33.1555 | +1.13% | 33.1397 | 0.7197 | 1.000 |
| NEO-e-means (A100, TF32) T=2 | 2.98 | 32.7319 | -0.16% | 32.7271 | 0.9461 | 1.000 |
| NEO-e-means (A100, TF32) T=3 | 4.04 | 32.7522 | -0.10% | 32.7514 | 0.9474 | 1.000 |
| NEO-e-means (A100, TF32) T=5 | 5.46 | 32.7511 | -0.10% | 32.7487 | 0.9503 | 1.000 |
| NEO-e-means (A100, FP32) T=3 | 3.97 | 32.7494 | -0.11% | 32.7454 | 0.9489 | 1.000 |
| NEO-e-means threshold (CPU) T=3 | 90.97 | 32.7497 | -0.11% | 32.7474 | 0.9444 | 1.000 |
| NEO-e-means threshold (A100, TF32) T=3 | 3.60 | 32.7462 | -0.12% | 32.7444 | 0.9477 | 1.000 |
| NEO-K-Means (full batch, 25 it, CPU) | 708.00 | 32.7850 | +0.00% | 32.8002 | 0.8510 | 1.000 |

### n = 100,000,000, k = 4096 (1 seed)

| method | time (s) | train obj | rel. to NEO-K-Means | test obj | avg F1 | outlier F1 |
|---|---|---|---|---|---|---|
| e-means (faiss GPU, Triton) + NEO assign T=3 | 945.92 | 33.0156 | - | 32.9767 | 0.6797 | 1.000 |
| NEO-e-means (CPU, faiss) T=1 | 1111.83 | 32.5332 | - | 32.4892 | 0.6779 | 1.000 |
| NEO-e-means (A100, TF32) T=1 | 32.70 | 32.5352 | - | 32.4921 | 0.6781 | 1.000 |
| NEO-e-means (A100, TF32) T=2 | 35.57 | 32.2134 | - | 32.1719 | 0.8500 | 1.000 |
| NEO-e-means (A100, TF32) T=3 | 48.54 | 32.1328 | - | 32.0893 | 0.9316 | 1.000 |
| NEO-e-means (A100, FP32) T=3 | 83.28 | 32.1328 | - | 32.0892 | 0.9333 | 1.000 |
| NEO-e-means threshold (A100, TF32) T=3 | 47.30 | 32.1409 | - | 32.0969 | 0.9306 | 1.000 |

## CPU only (A100 server, 32 OpenMP threads on a ~30-core quota, faiss kernels)

alpha=0.1, beta=0.01, n=1e6, one seed. Time is training (+ NEO assignment for e-means); objective = NEO objective per point (lower is better).

| d | k | method | time (s) | train obj | avg F1 |
|---|---|---|---|---|---|
| 32 | 256 | e-means (faiss CPU) + NEO assign T=3 | 3.67 | 33.8673 | 0.8113 |
| 32 | 256 | NEO-e-means (CPU, faiss) T=1 | 1.84 | 33.4679 | 0.8136 |
| 32 | 256 | NEO-e-means (CPU, faiss) T=3 | 2.95 | 33.2452 | 0.9544 |
| 32 | 256 | NEO-e-means (CPU, pure NumPy, no faiss) T=1 | 1.77 | 33.4679 | 0.8136 |
| 32 | 256 | NEO-e-means (CPU, pure NumPy, no faiss) T=3 | 2.79 | 33.2452 | 0.9544 |
| 32 | 256 | NEO-e-means threshold (CPU) T=3 | 3.25 | 33.2403 | 0.9475 |
| 32 | 256 | NEO-K-Means (full batch, 10 it, CPU) | 8.66 | 33.6351 | 0.7878 |
| 32 | 4096 | e-means (faiss CPU) + NEO assign T=3 | 15.11 | 33.0399 | 0.5426 |
| 32 | 4096 | NEO-e-means (CPU, faiss) T=1 | 4.27 | 34.0024 | 0.2678 |
| 32 | 4096 | NEO-e-means (CPU, faiss) T=3 | 8.63 | 32.3818 | 0.5724 |
| 32 | 4096 | NEO-e-means threshold (CPU) T=3 | 9.47 | 32.3764 | 0.5750 |
| 32 | 4096 | NEO-K-Means (full batch, 10 it, CPU) | 27.63 | 33.1186 | 0.3918 |
| 128 | 1024 | e-means (faiss CPU) + NEO assign T=3 | 7.69 | 136.2946 | 0.0842 |
| 128 | 1024 | NEO-e-means (CPU, faiss) T=1 | 3.61 | 138.2909 | 0.0450 |
| 128 | 1024 | NEO-e-means (CPU, faiss) T=3 | 7.02 | 135.6844 | 0.0902 |
| 128 | 1024 | NEO-e-means (CPU, pure NumPy, no faiss) T=1 | 3.90 | 138.2909 | 0.0450 |
| 128 | 1024 | NEO-e-means (CPU, pure NumPy, no faiss) T=3 | 8.45 | 135.6844 | 0.0902 |
| 128 | 1024 | NEO-e-means threshold (CPU) T=3 | 7.23 | 135.6688 | 0.0942 |
| 128 | 1024 | NEO-K-Means (full batch, 10 it, CPU) | 19.79 | 135.9576 | 0.0683 |
| 128 | 16384 | e-means (faiss CPU) + NEO assign T=3 | 101.58 | 128.4039 | 0.0494 |
| 128 | 16384 | NEO-e-means (CPU, faiss) T=1 | 9.45 | 134.8123 | 0.0302 |
| 128 | 16384 | NEO-e-means (CPU, faiss) T=3 | 23.72 | 126.7656 | 0.0536 |
| 128 | 16384 | NEO-e-means threshold (CPU) T=3 | 23.88 | 127.1004 | 0.0573 |
| 768 | 1024 | e-means (faiss CPU) + NEO assign T=3 | 22.55 | 828.3759 | 0.0770 |
| 768 | 1024 | NEO-e-means (CPU, faiss) T=1 | 9.23 | 834.5053 | 0.0202 |
| 768 | 1024 | NEO-e-means (CPU, faiss) T=3 | 18.59 | 826.5861 | 0.0762 |
| 768 | 1024 | NEO-e-means threshold (CPU) T=3 | 20.81 | 826.7481 | 0.0769 |
| 768 | 1024 | NEO-K-Means (full batch, 10 it, CPU) | 37.58 | 827.0814 | 0.0765 |

### Thread scaling (n=1e6, d=64, k=1024, T=3; OpenMP and BLAS threads limited)

| threads | e-means (s) | NEO-e-means (s) | ratio |
|---|---|---|---|
| 1 | 14.15 | 9.54 | 0.67 |
| 4 | 12.44 | 5.90 | 0.47 |
| 8 | 10.53 | 6.01 | 0.57 |
| 16 | 10.52 | 5.92 | 0.56 |
| 32 | 12.84 | 5.82 | 0.45 |

## Real multi-label data (paper Table 2 protocol, min-max scaled features)

| dataset | method | F1 best-of-5 | F1 mean +- std (20 seeds) | paper NEO F1 |
|---|---|---|---|---|
| yeast | k-means | 0.186 | 0.189 +- 0.003 | 0.366 |
| yeast | e-means | 0.185 | 0.189 +- 0.004 | 0.366 |
| yeast | NEO-K-Means [heuristic] | 0.370 | 0.367 +- 0.001 | 0.366 |
| yeast | NEO-e-means batch [heuristic] | 0.373 | 0.368 +- 0.002 | 0.366 |
| yeast | NEO-e-means threshold [heuristic] | 0.346 | 0.350 +- 0.002 | 0.366 |
| yeast | NEO-K-Means [oracle] | 0.359 | 0.356 +- 0.004 | 0.366 |
| yeast | NEO-e-means batch [oracle] | 0.364 | 0.358 +- 0.003 | 0.366 |
| yeast | NEO-e-means threshold [oracle] | 0.339 | 0.342 +- 0.003 | 0.366 |
| music (emotions) | k-means | 0.500 | 0.465 +- 0.027 | 0.550 |
| music (emotions) | e-means | 0.454 | 0.458 +- 0.021 | 0.550 |
| music (emotions) | NEO-K-Means [heuristic] | 0.551 | 0.552 +- 0.001 | 0.550 |
| music (emotions) | NEO-e-means batch [heuristic] | 0.554 | 0.553 +- 0.003 | 0.550 |
| music (emotions) | NEO-e-means threshold [heuristic] | 0.553 | 0.552 +- 0.003 | 0.550 |
| music (emotions) | NEO-K-Means [oracle] | 0.528 | 0.525 +- 0.004 | 0.550 |
| music (emotions) | NEO-e-means batch [oracle] | 0.523 | 0.524 +- 0.005 | 0.550 |
| music (emotions) | NEO-e-means threshold [oracle] | 0.520 | 0.522 +- 0.004 | 0.550 |
| scene | k-means | 0.597 | 0.592 +- 0.030 | 0.626 |
| scene | e-means | 0.601 | 0.594 +- 0.008 | 0.626 |
| scene | NEO-K-Means [heuristic] | 0.508 | 0.501 +- 0.019 | 0.626 |
| scene | NEO-e-means batch [heuristic] | 0.492 | 0.491 +- 0.001 | 0.626 |
| scene | NEO-e-means threshold [heuristic] | 0.492 | 0.490 +- 0.001 | 0.626 |
| scene | NEO-K-Means [oracle] | 0.607 | 0.599 +- 0.030 | 0.626 |
| scene | NEO-e-means batch [oracle] | 0.594 | 0.602 +- 0.011 | 0.626 |
| scene | NEO-e-means threshold [oracle] | 0.593 | 0.606 +- 0.009 | 0.626 |

## Revival ablation (5 seeds)

| dataset | method | F1 | NEO objective / n |
|---|---|---|---|
| yeast | NEO-K-Means | 0.358 +- 0.001 | 5.63620 |
| yeast | NEO-e-means neo-cost | 0.357 +- 0.005 | 5.63783 |
| yeast | NEO-e-means primary-cost | 0.342 +- 0.004 | 5.69690 |
| yeast | NEO-e-means mass | 0.357 +- 0.005 | 5.63783 |
| yeast | NEO-e-means none | 0.357 +- 0.005 | 5.63783 |
| music (emotions) | NEO-K-Means | 0.524 +- 0.002 | 1.70198 |
| music (emotions) | NEO-e-means neo-cost | 0.525 +- 0.004 | 1.70269 |
| music (emotions) | NEO-e-means primary-cost | 0.521 +- 0.016 | 1.74291 |
| music (emotions) | NEO-e-means mass | 0.525 +- 0.004 | 1.70269 |
| music (emotions) | NEO-e-means none | 0.525 +- 0.004 | 1.70269 |
| scene | NEO-K-Means | 0.583 +- 0.042 | 7.91303 |
| scene | NEO-e-means neo-cost | 0.605 +- 0.008 | 7.88730 |
| scene | NEO-e-means primary-cost | 0.605 +- 0.008 | 7.88730 |
| scene | NEO-e-means mass | 0.607 +- 0.007 | 7.88892 |
| scene | NEO-e-means none | 0.616 +- 0.006 | 7.95449 |
| synth n=1e5 k=64 alpha=0.1 | NEO-K-Means | 0.941 +- 0.007 | 33.81051 |
| synth n=1e5 k=64 alpha=0.1 | NEO-e-means neo-cost | 0.971 +- 0.005 | 33.71904 |
| synth n=1e5 k=64 alpha=0.1 | NEO-e-means primary-cost | 0.975 +- 0.000 | 33.71410 |
| synth n=1e5 k=64 alpha=0.1 | NEO-e-means mass | 0.955 +- 0.014 | 33.75434 |
| synth n=1e5 k=64 alpha=0.1 | NEO-e-means none | 0.950 +- 0.018 | 33.78075 |
| synth n=1e5 k=64 alpha=1 | NEO-K-Means | 0.724 +- 0.020 | 58.43565 |
| synth n=1e5 k=64 alpha=1 | NEO-e-means neo-cost | 0.875 +- 0.010 | 58.63380 |
| synth n=1e5 k=64 alpha=1 | NEO-e-means primary-cost | 0.879 +- 0.005 | 58.65345 |
| synth n=1e5 k=64 alpha=1 | NEO-e-means mass | 0.872 +- 0.008 | 58.64158 |
| synth n=1e5 k=64 alpha=1 | NEO-e-means none | 0.872 +- 0.008 | 58.66763 |
| synth n=1e5 k=64 alpha=3 | NEO-K-Means | 0.596 +- 0.005 | 116.45623 |
| synth n=1e5 k=64 alpha=3 | NEO-e-means neo-cost | 0.755 +- 0.007 | 118.02154 |
| synth n=1e5 k=64 alpha=3 | NEO-e-means primary-cost | 0.773 +- 0.002 | 118.05893 |
| synth n=1e5 k=64 alpha=3 | NEO-e-means mass | 0.754 +- 0.008 | 118.02232 |
| synth n=1e5 k=64 alpha=3 | NEO-e-means none | 0.752 +- 0.011 | 118.06496 |

## Separation sweep (n=20k, d=32, k=16): where the NEO objective stops matching the ground truth

| nearest-center dist | method | train obj | avg F1 | outlier F1 |
|---|---|---|---|---|
| 2 sigma | truth | 32.152 | 0.9954 | 1.000 |
| 2 sigma | neokm | 32.138 | 0.6534 | 0.997 |
| 2 sigma | emeans@T5 | 32.113 | 0.6776 | 1.000 |
| 2 sigma | neoem@T5 | 32.044 | 0.6912 | 1.000 |
| 3 sigma | truth | 33.299 | 0.9955 | 1.000 |
| 3 sigma | neokm | 33.464 | 0.8927 | 0.997 |
| 3 sigma | emeans@T5 | 33.391 | 0.9313 | 1.000 |
| 3 sigma | neoem@T5 | 33.264 | 0.9561 | 1.000 |
| 4 sigma | truth | 34.356 | 0.9955 | 1.000 |
| 4 sigma | neokm | 34.706 | 0.9219 | 0.997 |
| 4 sigma | emeans@T5 | 34.393 | 0.9832 | 1.000 |
| 4 sigma | neoem@T5 | 34.299 | 0.9838 | 1.000 |
| 6 sigma | truth | 36.146 | 0.9956 | 1.000 |
| 6 sigma | neokm | 37.733 | 0.8836 | 0.997 |
| 6 sigma | emeans@T5 | 36.181 | 0.9945 | 1.000 |
| 6 sigma | neoem@T5 | 35.961 | 0.9864 | 1.000 |
| 9 sigma | truth | 39.660 | 0.9958 | 1.000 |
| 9 sigma | neokm | 42.560 | 0.8711 | 0.997 |
| 9 sigma | emeans@T5 | 39.723 | 0.9948 | 1.000 |
| 9 sigma | neoem@T5 | 38.422 | 0.9465 | 1.000 |
| 14 sigma | truth | 48.719 | 0.9959 | 1.000 |
| 14 sigma | neokm | 55.267 | 0.8509 | 0.997 |
| 14 sigma | emeans@T5 | 48.826 | 0.9956 | 1.000 |
| 14 sigma | neoem@T5 | 43.497 | 0.9502 | 1.000 |

## Tiny beta: batch-rank vs threshold assignment (n=200k, d=16, k=64, alpha=0.1, T=3)

`moving outliers / beta n` is the number of unassigned rows during the last training epoch divided by the budget (ideal ~1; NEO leaves at most beta n).

| beta | batch | mode | finalize | train obj | avg F1 | outlier F1 | moving outliers / beta n |
|---|---|---|---|---|---|---|---|
| 0.01 | 256 | batch | True | 16.9465 | 0.9506 | 1.000 | 1.00 |
| 0.01 | 256 | batch | False | 16.9630 | 0.9548 | 1.000 | 1.00 |
| 0.01 | 256 | threshold | True | 16.8904 | 0.9766 | 1.000 | 1.00 |
| 0.01 | 256 | threshold | False | 16.9054 | 0.9802 | 1.000 | 1.00 |
| 0.01 | 1024 | batch | True | 16.9042 | 0.9700 | 1.000 | 1.00 |
| 0.01 | 1024 | batch | False | 16.9193 | 0.9733 | 1.000 | 1.00 |
| 0.01 | 1024 | threshold | True | 16.8904 | 0.9763 | 1.000 | 1.00 |
| 0.01 | 1024 | threshold | False | 16.9053 | 0.9796 | 1.000 | 1.00 |
| 0.01 | 2048 | batch | True | 16.9279 | 0.9647 | 1.000 | 1.00 |
| 0.01 | 2048 | batch | False | 16.9348 | 0.9699 | 1.000 | 1.00 |
| 0.01 | 2048 | threshold | True | 16.8904 | 0.9759 | 1.000 | 1.00 |
| 0.01 | 2048 | threshold | False | 16.9054 | 0.9792 | 1.000 | 1.00 |
| 0.001 | 256 | batch | True | 16.9194 | 0.9636 | 1.000 | 1.00 |
| 0.001 | 256 | batch | False | 16.9287 | 0.9713 | 1.000 | 1.00 |
| 0.001 | 256 | threshold | True | 16.8933 | 0.9773 | 1.000 | 1.00 |
| 0.001 | 256 | threshold | False | 16.9080 | 0.9809 | 1.000 | 1.00 |
| 0.001 | 1024 | batch | True | 16.8933 | 0.9772 | 1.000 | 1.00 |
| 0.001 | 1024 | batch | False | 16.9076 | 0.9808 | 1.000 | 1.00 |
| 0.001 | 1024 | threshold | True | 16.8933 | 0.9764 | 1.000 | 1.00 |
| 0.001 | 1024 | threshold | False | 16.9075 | 0.9799 | 1.000 | 1.00 |
| 0.001 | 2048 | batch | True | 16.8933 | 0.9772 | 1.000 | 0.99 |
| 0.001 | 2048 | batch | False | 16.9075 | 0.9808 | 1.000 | 0.99 |
| 0.001 | 2048 | threshold | True | 16.8933 | 0.9767 | 1.000 | 1.00 |
| 0.001 | 2048 | threshold | False | 16.9076 | 0.9802 | 1.000 | 1.00 |
| 0.0002 | 256 | batch | True | 16.8925 | 0.9768 | 1.000 | 0.88 |
| 0.0002 | 256 | batch | False | 16.9076 | 0.9808 | 1.000 | 0.88 |
| 0.0002 | 256 | threshold | True | 16.8924 | 0.9769 | 1.000 | 1.03 |
| 0.0002 | 256 | threshold | False | 16.9074 | 0.9806 | 1.000 | 1.03 |
| 0.0002 | 1024 | batch | True | 16.8924 | 0.9768 | 1.000 | 0.86 |
| 0.0002 | 1024 | batch | False | 16.9066 | 0.9806 | 1.000 | 0.86 |
| 0.0002 | 1024 | threshold | True | 16.8925 | 0.9763 | 1.000 | 1.00 |
| 0.0002 | 1024 | threshold | False | 16.9072 | 0.9798 | 1.000 | 1.00 |
| 0.0002 | 2048 | batch | True | 16.8924 | 0.9770 | 1.000 | 0.92 |
| 0.0002 | 2048 | batch | False | 16.9065 | 0.9807 | 1.000 | 0.92 |
| 0.0002 | 2048 | threshold | True | 16.8925 | 0.9759 | 1.000 | 0.99 |
| 0.0002 | 2048 | threshold | False | 16.9076 | 0.9793 | 1.000 | 0.99 |

