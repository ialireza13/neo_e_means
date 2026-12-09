"""Reproduce the vector-data protocol of the NEO-K-Means paper (Table 2, synth1-3)
and compare NEO-e-means on it; also draws the Figure-1-style scatter for synth2.

Protocol (Section 5.2): initialize from k-means, estimate alpha/beta with the
Section 2.5 heuristics, run each method 5 times, keep the run with the best
objective and report its average F1. synth2 is the authors' own file; synth1
and synth3 are regenerated with the paper's recipe (their exact files are not
distributed).
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from faiss.contrib.e_means import NumpyEmeans
from sklearn.cluster import KMeans

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neo_e_means import (PAPER_SYNTH, NeoEmeans, average_f1, estimate_alpha_beta,  # noqa: E402
                        labels_to_csr, make_neo_blobs, neo_assign, neo_kmeans, neo_objective,
                        outlier_scores)


def datasets():
    D = sio.loadmat(os.path.join(ROOT, "external/neo-k-means/neo_k_means_vector/synth2.mat"))
    out = {"synth2 (paper file)": (D["X"].astype("f4"), sp.csr_matrix(D["ground_C"]).astype(bool))}
    for name in ("synth1", "synth3"):
        p = PAPER_SYNTH[name]
        X, U, _, _ = make_neo_blobs(p["n"], p["d"], p["k"], p["alpha"], p["beta"],
                                    center_scale=3.0, seed=1)
        out[name + " (regenerated)"] = (X, U)
    return out


def best_of(runs):
    return min(runs, key=lambda r: r[0])


def main():
    rows, keep = [], {}
    for name, (X, Ut) in datasets().items():
        n, k = len(X), Ut.shape[1]
        iso = np.asarray(Ut.sum(1)).ravel() == 0
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        a, b = estimate_alpha_beta(X, km.cluster_centers_, 1.9, 6)
        res = {}
        res["k-means"] = best_of([(KMeans(k, n_init=1, random_state=s).fit(X).inertia_,
                                   labels_to_csr(KMeans(k, n_init=1, random_state=s).fit(X).labels_, k))
                                  for s in range(5)])
        em_runs = []
        for s in range(5):
            C, lab = NumpyEmeans(X.shape[1], k, nepochs=5, seed=s).train(X)
            em_runs.append((float(((X - C[lab]) ** 2).sum()), labels_to_csr(lab, k), C))
        res["e-means"] = best_of(em_runs)[:2]
        Ce = best_of(em_runs)[2]
        Upost, info = neo_assign(X, Ce, a, b, return_info=True)
        res["e-means + NEO assign"] = (info["objective"], Upost)
        nk = []
        for s in range(5):  # k-means init with different seeds, as in the paper
            lab = KMeans(k, n_init=1, random_state=s).fit(X).labels_
            C, U, h = neo_kmeans(X, k, a, b, init_labels=lab)
            nk.append((h[-1], U, C))
        res["NEO-K-Means"] = best_of(nk)[:2]
        keep[name] = dict(X=X, Ut=Ut, neokm=best_of(nk)[1], emeans=res["e-means"][1])
        for mode in ("batch", "threshold"):
            ne = []
            for s in range(5):
                em = NeoEmeans(X.shape[1], k, a, b, nepochs=5, seed=s, assign_mode=mode)
                init = KMeans(k, n_init=1, random_state=s).fit(X).cluster_centers_
                C, U = em.train(X, init_centroids=init)  # k-means init, as for NEO-K-Means
                ne.append((neo_objective(X, C, U), U))
            res["NEO-e-means (%s)" % mode] = best_of(ne)
            keep[name]["neoem_" + mode] = best_of(ne)[1]
        for meth, (obj, U) in res.items():
            o = outlier_scores(U, iso)
            rows.append(dict(dataset=name, method=meth, n=n, alpha=a, beta=b,
                             f1=average_f1(U, Ut), outlier_f1=o["f1"], n_unassigned=o["n_pred"],
                             n_outliers=o["n_true"]))
            print("%-22s %-24s F1 %.3f  outliers %d/%d (F1 %.2f)" % (
                name, meth, rows[-1]["f1"], o["n_pred"], o["n_true"], o["f1"]))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "paper_synth.json"), "w") as f:
        json.dump(rows, f, indent=1)
    figure(keep["synth2 (paper file)"])


def figure(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X = d["X"]
    panels = [("Ground truth", d["Ut"]), ("e-means (disjoint)", d["emeans"]),
              ("NEO-K-Means", d["neokm"]), ("NEO-e-means", d["neoem_batch"])]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), sharex=True, sharey=True)
    for ax, (title, U) in zip(axs, panels):
        U = sp.csr_matrix(U)
        deg = np.asarray(U.sum(1)).ravel()
        first = np.asarray(U.argmax(1)).ravel()
        col = np.where(deg == 0, 3, np.where(deg > 1, 2, first))
        colors = np.array(["#d62728", "#1f77b4", "#2ca02c", "#000000"])
        for c, lab in zip(range(4), ["cluster 1", "cluster 2", "both", "unassigned"]):
            sel = col == c
            ax.scatter(X[sel, 0], X[sel, 1], s=5 if c < 3 else 25, c=colors[c],
                       marker="o" if c < 3 else "x", label=lab)
        ax.set_title(title)
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("synth2 (n=1000, the NEO-K-Means paper's own data)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", "synth2_figure1.png"), dpi=130)


if __name__ == "__main__":
    main()
