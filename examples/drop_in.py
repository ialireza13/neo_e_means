"""Swap faiss e-means for NEO-e-means without changing the calling code.

    python examples/drop_in.py            # NumPy / CPU
    python examples/drop_in.py --torch    # torch tensor on CUDA or Apple MPS
"""
import sys

import numpy as np

USE_TORCH = "--torch" in sys.argv
if USE_TORCH:
    import os
    os.environ.setdefault("NEO_EMEANS_NO_FAISS", "1")  # macOS: faiss and torch both ship libomp

from neo_emeans import Emeans, NumpyEmeans, average_f1, make_neo_blobs, outlier_scores

# 200k points in 32-D, 64 touching clusters, 10% extra memberships, 1% outliers
X, U_true, _, is_outlier = make_neo_blobs(200_000, 32, 64, alpha=0.1, beta=0.01, nn_dist=4)

if USE_TORCH:
    import torch
    from neo_emeans.torch_backend import default_device
    x = torch.from_numpy(X).to(default_device())
    em = Emeans(32, 64, nepochs=3, alpha=0.1, beta=0.01)       # same call as faiss Emeans
else:
    x = X
    em = NumpyEmeans(32, 64, nepochs=3, alpha=0.1, beta=0.01)  # same call as faiss NumpyEmeans

centroids, labels = em.train(x)          # labels: nearest assigned centroid, -1 = outlier
distances, nearest = em.assign(x[:10])   # e-means semantics: nearest centroid of new data

print("recipe:", {k: em.recipe[k] for k in ("batch_size", "alpha0", "total_steps")})
print("assignments per row: %.3f" % (em.memberships.nnz / len(X)))
print("average F1 vs ground truth: %.3f" % average_f1(em.memberships, U_true))
print("outlier detection:", outlier_scores(em.memberships, is_outlier))
print("NEO memberships of new data:", em.assign_neo(X[:1000]).nnz, "pairs for 1000 rows")
