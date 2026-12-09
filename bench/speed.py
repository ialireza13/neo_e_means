"""End-to-end training time. Usage: speed.py which n d k [T]
which: emeans (faiss NumpyEmeans), neo (NeoEmeans faiss), torch-cpu, torch-mps"""
import os, sys, time, json
which, n, d, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
T = float(sys.argv[5]) if len(sys.argv) > 5 else 3
if which.startswith("torch"):
    os.environ["NEO_EMEANS_NO_FAISS"] = "1"
import numpy as np
from neo_e_means import make_neo_blobs
X, _, _, _ = make_neo_blobs(n, d, k, alpha=0.1, beta=0.01, seed=0)
best = 1e9
for rep in range(2):
    if which == "emeans":
        from faiss.contrib.e_means import NumpyEmeans
        from neo_e_means._recipe import resolve_recipe  # same (HEAD) recipe as NEO-e-means
        B, a0 = resolve_recipe(n, k, d, T)
        m = NumpyEmeans(d, k, nepochs=T, seed=0, closing_handover=False, batch_size=B, alpha0=a0)
    elif which == "neo":
        from neo_e_means import NeoEmeans
        m = NeoEmeans(d, k, 0.1, 0.01, nepochs=T, seed=0)
    else:
        from neo_e_means.torch_backend import NeoEmeansTorch
        m = NeoEmeansTorch(d, k, 0.1, 0.01, nepochs=T, seed=0, device=which.split("-")[1])
    t = time.perf_counter(); m.train(X); best = min(best, time.perf_counter() - t)
print(json.dumps(dict(which=which, n=n, d=d, k=k, T=T, seconds=round(best, 3), batch=m.recipe["batch_size"])))
