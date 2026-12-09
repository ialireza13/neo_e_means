"""Drive the experiment suites; results are appended to results/<suite>.jsonl.

  python experiments/run_suite.py scale   # n = 1e4 .. 1e7, all methods
  python experiments/run_suite.py beta    # batch vs threshold mode for tiny beta
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
sys.path.insert(0, ROOT)


def ensure_data(n, d, k, alpha, beta, data_seed=0, n_test=20000, nn_dist=4.0, center_scale=None):
    import numpy as np
    from neo_e_means import make_neo_blobs
    sys.path.insert(0, HERE)
    os.makedirs(os.path.join(ROOT, "data_cache"), exist_ok=True)
    c = dict(n=n, d=d, k=k, alpha=alpha, beta=beta, data_seed=data_seed, nn_dist=nn_dist,
             center_scale=center_scale)
    path = data_path(c)
    if os.path.exists(path):
        return c
    X, U, C, iso = make_neo_blobs(n, d, k, alpha, beta, seed=data_seed, nn_dist=nn_dist,
                                  center_scale=center_scale)
    Xt, _, _, isot = make_neo_blobs(n_test, d, k, alpha, beta, seed=data_seed + 1000, centers=C)
    np.savez(path, X=X, U_data=U.data, U_indices=U.indices, U_indptr=U.indptr, iso=iso,
             Xt=Xt, isot=isot, centers=C)
    return c


def data_path(c):
    return os.path.join(ROOT, "data_cache", "blobs_n%d_d%d_k%d_a%g_b%g_s%d_nn%s_cs%s.npz" % (
        c["n"], c["d"], c["k"], c["alpha"], c["beta"], c.get("data_seed", 0),
        c.get("nn_dist"), c.get("center_scale")))


def run(cfg, out):
    env = dict(os.environ)
    if cfg.get("threads"):  # limit OpenMP (faiss) *and* BLAS threads
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[v] = str(cfg["threads"])
    r = subprocess.run([PY, os.path.join(HERE, "run_one.py"), json.dumps(cfg)],
                       capture_output=True, text=True, cwd=ROOT, env=env)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode or not line:
        print("FAILED", cfg, r.stderr[-2000:], flush=True)
        return None
    res = json.loads(line[-1])
    with open(out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print("%-14s n=%-9d k=%-5d T=%-4s seed=%d  %7.2fs  train %.5f  test %.5f  F1 %.4f  out %.3f"
          % (cfg["method"], cfg["n"], cfg["k"], cfg.get("T", "-"), cfg["seed"], res["time"],
             res["train_obj"], res["test_obj"], res["f1"], res["outlier"]), flush=True)
    return res


def scale():
    out = os.path.join(ROOT, "results", "scale.jsonl")
    sizes = [(10 ** 4, 32, 16, 3), (10 ** 5, 32, 64, 3), (10 ** 6, 32, 256, 3), (10 ** 7, 32, 1024, 1)]
    if len(sys.argv) > 2:
        sizes = [s for s in sizes if str(s[0]) in sys.argv[2:]]
    for n, d, k, seeds in sizes:
        base = ensure_data(n, d, k, 0.1, 0.01)
        for seed in range(seeds):
            for meth, Ts in [("kmeans", [None]), ("neokm", [None]), ("emeans", [5]),
                             ("neoem", [1, 2, 3, 5]), ("neoem-thr", [3]),
                             ("neoem-mps", [1, 2, 3, 5])]:
                for T in Ts:
                    cfg = dict(base, method=meth, seed=seed)
                    if T is not None:
                        cfg["T"] = T
                    run(cfg, out)


def scale_gpu():
    """Full scaling on the A100 server: n = 1e4 .. 1e8, CPU (faiss) and CUDA methods.

    Args: optional sizes (e.g. 10000000) and --from-seed=S. Full-batch NEO-K-Means takes
    ~3.75 h per run at n=1e7 on the 30-core quota, so it runs once there and not at 1e8;
    at 1e8 only one-pass CPU NEO-e-means and the GPU methods run.
    """
    out = os.path.join(ROOT, "results", "scale_a100.jsonl")
    sizes = [(10 ** 4, 32, 16, 3), (10 ** 5, 32, 64, 3), (10 ** 6, 32, 256, 3),
             (10 ** 7, 32, 1024, 2), (10 ** 8, 32, 4096, 1)]
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    from_seed = int(next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("--from-seed=")), 0))
    if args:
        sizes = [s for s in sizes if str(s[0]) in args]
    full = [("kmeans", [None]), ("neokm", [None]), ("emeans", [5]), ("emeans-cuda", [5]),
            ("neoem", [1, 2, 3, 5]), ("neoem-thr", [3]), ("neoem-cuda", [1, 2, 3, 5]),
            ("neoem-thr-cuda", [3]), ("neoem-cuda-fp32", [3])]
    huge = [("neoem-cuda", [1, 2, 3]), ("neoem-thr-cuda", [3]), ("neoem-cuda-fp32", [3]),
            ("emeans-cuda", [3]), ("neoem", [1])]
    for n, d, k, seeds in sizes:
        base = ensure_data(n, d, k, 0.1, 0.01)
        for seed in range(from_seed, seeds):
            for meth, Ts in (huge if n >= 10 ** 8 else full):
                if meth == "neokm" and n >= 10 ** 7 and seed > 0:
                    continue
                for T in Ts:
                    cfg = dict(base, method=meth, seed=seed)
                    if T is not None:
                        cfg["T"] = T
                    run(cfg, out)


def scale_neokm():
    """Re-run full-batch NEO-K-Means for the scaling table with the exact small-m search."""
    out = os.path.join(ROOT, "results", "scale_neokm.jsonl")
    for n, d, k, seeds in [(10 ** 4, 32, 16, 3), (10 ** 5, 32, 64, 3), (10 ** 6, 32, 256, 3),
                           (10 ** 7, 32, 1024, 2)]:
        base = ensure_data(n, d, k, 0.1, 0.01)
        for seed in range(seeds):
            run(dict(base, method="neokm", seed=seed), out)


def cpu():
    """CPU-only comparison on the server: dimension, k and thread scaling."""
    out = os.path.join(ROOT, "results", "cpu.jsonl")
    grid = [(10 ** 6, 32, 256), (10 ** 6, 32, 4096), (10 ** 6, 128, 1024), (10 ** 6, 768, 1024),
            (10 ** 6, 128, 16384)]
    for n, d, k in grid:
        base = ensure_data(n, d, k, 0.1, 0.01)
        for meth, Ts in [("emeans", [3]), ("neoem", [1, 3]), ("neoem-thr", [3]), ("neokm", [None])]:
            if meth == "neokm" and k > 4096:
                continue
            for T in Ts:
                cfg = dict(base, method=meth, seed=0, iters=10)
                if T is not None:
                    cfg["T"] = T
                run(cfg, out)
    cpu_threads()


def cpu_threads():
    out = os.path.join(ROOT, "results", "cpu_threads.jsonl")
    base = ensure_data(10 ** 6, 64, 1024, 0.1, 0.01)
    for th in (1, 4, 8, 16, 32):
        for meth in ("emeans", "neoem"):
            run(dict(base, method=meth, seed=0, T=3, threads=th), out)


def cpu_numpy():
    """CPU without faiss (pure NumPy/BLAS kernels, the minimal install)."""
    out = os.path.join(ROOT, "results", "cpu.jsonl")
    for n, d, k in [(10 ** 6, 32, 256), (10 ** 6, 128, 1024)]:
        base = ensure_data(n, d, k, 0.1, 0.01)
        for T in (1, 3):
            run(dict(base, method="neoem-numpy", seed=0, T=T), out)


def beta():
    out = os.path.join(ROOT, "results", "beta.jsonl")
    for b in (0.01, 0.001, 0.0002):
        base = ensure_data(200000, 16, 64, 0.1, b)
        for seed in range(3):
            for B in (256, 2048, None):
                for meth in ("neoem", "neoem-thr"):
                    for fin in (True, False):
                        cfg = dict(base, method=meth, seed=seed, T=3, finalize=fin)
                        if B:
                            cfg["batch_size"] = B
                        run(cfg, out)


def separation():
    """Where the NEO objective stops matching the ground truth (k=16, d=32)."""
    out = os.path.join(ROOT, "results", "separation.jsonl")
    for nn in (2.0, 3.0, 4.0, 6.0, 9.0, 14.0):
        base = ensure_data(20000, 32, 16, 0.1, 0.01, nn_dist=nn)
        for seed in range(5):
            for meth, T in [("neokm", None), ("emeans", 5), ("neoem", 5), ("truth", None)]:
                cfg = dict(base, method=meth, seed=seed)
                if T:
                    cfg["T"] = T
                if meth == "truth" and seed:
                    continue
                run(cfg, out)


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    {"scale": scale, "scale_gpu": scale_gpu, "scale_neokm": scale_neokm, "cpu_numpy": cpu_numpy, "cpu_threads": cpu_threads, "cpu": cpu, "beta": beta,
     "separation": separation}[sys.argv[1]]()
