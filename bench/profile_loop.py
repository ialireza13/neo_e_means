import cProfile, pstats, sys, time
import numpy as np
from neo_e_means import NeoEmeans, make_neo_blobs
from faiss.contrib.e_means import NumpyEmeans

n, d, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
X, _, _, _ = make_neo_blobs(n, d, k, alpha=0.1, beta=0.01, seed=0)
ref = NumpyEmeans(d, k, nepochs=3, seed=0, closing_handover=False)
t = time.perf_counter(); ref.train(X); tr = time.perf_counter() - t
B, a0 = ref.recipe["batch_size"], ref.recipe["alpha0"]
em = NeoEmeans(d, k, 0.1, 0.01, nepochs=3, seed=0, batch_size=B, alpha0=a0)
pr = cProfile.Profile(); t = time.perf_counter(); pr.enable(); em.train(X); pr.disable(); tn = time.perf_counter() - t
print("n=%d d=%d k=%d B=%d m=%d  e-means %.2fs  neo-e-means %.2fs  ratio %.2f" % (n, d, k, B, em.m, tr, tn, tn / tr))
pstats.Stats(pr).sort_stats("tottime").print_stats(14)
