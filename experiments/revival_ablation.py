"""Revival ablation: overlap-aware vs primary-only removal cost vs no revival."""
import json, os, sys
import numpy as np
from sklearn.cluster import KMeans
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
from neo_e_means import NeoEmeans, average_f1, make_neo_blobs, neo_kmeans, neo_objective
import real_data as RD

VARIANTS = {"neo-cost": dict(revival="cost", removal_cost="neo"),
            "primary-cost": dict(revival="cost", removal_cost="primary"),
            "mass": dict(revival="mass"), "none": dict(revival=None)}


def sets():
    for name in RD.DATASETS:
        X, Ut = RD.load(name)
        X = ((X - X.min(0)) / (X.max(0) - X.min(0) + 1e-9)).astype("f4")
        deg = np.asarray(Ut.sum(1)).ravel()
        yield name, X, Ut, (deg.sum() - len(X)) / len(X), float((deg == 0).mean()), "kmeans"
    for a in (0.1, 1.0, 3.0):
        X, Ut, _, _ = make_neo_blobs(100000, 32, 64, a, 0.01, seed=0, nn_dist=4)
        yield "synth n=1e5 k=64 alpha=%g" % a, X, Ut, a, 0.01, "random"


def main(seeds=5):
    rows = []
    for name, X, Ut, a, b, init_kind in sets():
        n, d = X.shape; k = Ut.shape[1]
        res = {}
        for s in range(seeds):
            if init_kind == "kmeans":
                km = KMeans(k, n_init=1, random_state=s).fit(X)
                init = km.cluster_centers_.astype("f4"); lab = km.labels_
                C, U, h = neo_kmeans(X, k, a, b, init_labels=lab)
            else:
                init = X[np.random.RandomState(s).permutation(n)[:k]]
                C, U, h = neo_kmeans(X, k, a, b, init_centroids=init, max_iter=25)
            res.setdefault("NEO-K-Means", []).append((average_f1(U, Ut), neo_objective(X, C, U) / n))
            for v, kw in VARIANTS.items():
                m = NeoEmeans(d, k, a, b, nepochs=5, seed=s, **kw)
                C, U = m.train(X, init_centroids=init)
                res.setdefault("NEO-e-means " + v, []).append((average_f1(U, Ut), neo_objective(X, C, U) / n))
        print(name, "alpha=%.3f beta=%.4f" % (a, b), flush=True)
        for meth, v in res.items():
            v = np.array(v)
            rows.append(dict(dataset=name, method=meth, f1=v[:, 0].mean(), f1_std=v[:, 0].std(), obj=v[:, 1].mean()))
            print("   %-26s F1 %.3f +- %.3f   obj %.5f" % (meth, v[:, 0].mean(), v[:, 0].std(), v[:, 1].mean()), flush=True)
    json.dump(rows, open(os.path.join(ROOT, "results", "revival_ablation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
