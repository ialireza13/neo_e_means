"""Compare overlap_rule="likelihood" and "ratio" on make_overlap_blobs (not run in CI).

Usage: python bench/overlap_rules.py [n] [seeds]

Trains NeoEmeans(overlap="auto") with each rule, centroids initialised at random rows, and
reports membership recovery against the generating memberships: average F1 (matching
clusters to truth), extra memberships per row against the truth, and the chosen eps. The
cluster ids are matched by ``average_f1``; nothing here uses the labels to pick eps.
"""
import sys

import numpy as np

from neo_e_means import NeoEmeans, average_f1, make_overlap_blobs, overlap_stats


def run(n, seed, nn_dist, alpha_true, d=16, k=8):
    X, Ut, _, _ = make_overlap_blobs(n, d, k, alpha=alpha_true, beta=0.0, nn_dist=nn_dist,
                                     seed=seed)
    C0 = X[np.random.RandomState(seed).permutation(n)[:k]]
    out = {}
    for rule in ("likelihood", "ratio"):
        m = NeoEmeans(d, k, 1.0, 0.0, seed=seed, overlap="auto", overlap_rule=rule)
        _, U = m.train(X, C0)
        out[rule] = dict(f1=average_f1(U, Ut), extra=overlap_stats(U)["assign_per_row"] - 1,
                         eps=m.overlap_info["eps"])
    return out, overlap_stats(Ut)["assign_per_row"] - 1


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    print("rule        nn_dist alpha_true | mean F1   extra/row (true)  eps(by seed)")
    for nn_dist in (4.0, 6.0, 8.0):
        for alpha_true in (0.2, 0.5, 1.0):
            res = {"likelihood": [], "ratio": []}
            true_extra = []
            for s in range(seeds):
                r, te = run(n, s, nn_dist, alpha_true)
                true_extra.append(te)
                for rule in res:
                    res[rule].append(r[rule])
            for rule, rs in res.items():
                print("%-11s %7.1f %10.1f | %.3f    %.3f (%.3f)    %s" % (
                    rule, nn_dist, alpha_true, np.mean([r["f1"] for r in rs]),
                    np.mean([r["extra"] for r in rs]), np.mean(true_extra),
                    [r["eps"] for r in rs]))


if __name__ == "__main__":
    main()
