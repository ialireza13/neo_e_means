"""Aggregate results/*.jsonl into tables (results/summary.md) and plots."""
import collections
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def label(c):
    m = c["method"]
    return m + ("@T%g" % c["T"] if "T" in c and m not in ("kmeans", "neokm", "truth") else "")


def agg(rows, keyf):
    g = collections.defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    return g


def scale_table(rows):
    out = ["## Scaling (d=32, alpha=0.1, beta=0.01, nearest-center distance 4 sigma)", "",
           "Objective = exact NEO objective of the final centroids per point (lower is better); "
           "rel = relative to full-batch NEO-K-Means (25 iterations, same random init). "
           "Times are training only (+ post-hoc NEO assignment for k-means/e-means).", ""]
    for n in sorted({r["cfg"]["n"] for r in rows}):
        sub = [r for r in rows if r["cfg"]["n"] == n]
        k = sub[0]["cfg"]["k"]
        g = agg(sub, lambda r: label(r["cfg"]))
        ref = np.mean([r["train_obj"] for r in g.get("neokm", [])]) if "neokm" in g else None
        out += ["### n = %s, k = %d (%d seed%s)" % (f"{n:,}", k, len(g.get("neokm", [1])),
                                                    "s" if len(g.get("neokm", [1])) > 1 else ""), "",
                "| method | time (s) | train obj | rel. to NEO-K-Means | test obj | avg F1 | outlier F1 |",
                "|---|---|---|---|---|---|---|"]
        for m, rs in sorted(g.items(), key=lambda kv: (kv[0].split("@")[0], kv[0])):
            t = np.mean([r["time"] for r in rs])
            tr = np.mean([r["train_obj"] for r in rs])
            te = np.mean([r["test_obj"] for r in rs])
            f1 = np.mean([r["f1"] for r in rs])
            of = np.mean([r["outlier"] for r in rs])
            rel = "%+.2f%%" % (100 * (tr / ref - 1)) if ref else "-"
            out.append("| %s | %.2f | %.4f | %s | %.4f | %.4f | %.3f |" % (m, t, tr, rel, te, f1, of))
        out.append("")
    return out


def separation_table(rows):
    out = ["## Separation sweep (n=20k, d=32, k=16): where the NEO objective stops matching the "
           "ground truth", "",
           "| nearest-center dist | method | train obj | avg F1 | outlier F1 |", "|---|---|---|---|---|"]
    for nn in sorted({r["cfg"]["nn_dist"] for r in rows}):
        g = agg([r for r in rows if r["cfg"]["nn_dist"] == nn], lambda r: label(r["cfg"]))
        for m in ("truth", "neokm", "emeans@T5", "neoem@T5"):
            rs = g.get(m, [])
            if rs:
                out.append("| %g sigma | %s | %.3f | %.4f | %.3f |" % (
                    nn, m, np.mean([r["train_obj"] for r in rs]), np.mean([r["f1"] for r in rs]),
                    np.mean([r["outlier"] for r in rs])))
    return out + [""]


def beta_table(rows):
    out = ["## Tiny beta: batch-rank vs threshold assignment (n=200k, d=16, k=64, alpha=0.1, T=3)",
           "", "`moving outliers / beta n` is the number of unassigned rows during the last "
           "training epoch divided by the budget (ideal ~1; NEO leaves at most beta n).", "",
           "| beta | batch | mode | finalize | train obj | avg F1 | outlier F1 | moving outliers / beta n |",
           "|---|---|---|---|---|---|---|---|"]
    g = agg(rows, lambda r: (r["cfg"]["beta"], r["cfg"].get("batch_size") or r.get("batch"),
                             r["cfg"]["method"], r["cfg"].get("finalize", True)))
    for key in sorted(g, key=lambda t: (-t[0], t[1], t[2], not t[3])):
        rs = g[key]
        b, B, m, fin = key
        n = rs[0]["cfg"]["n"]
        mov = np.mean([r["moving"][-1]["assign"] for r in rs])  # assignments, not outliers
        out.append("| %g | %s | %s | %s | %.4f | %.4f | %.3f | %s |" % (
            b, B, "threshold" if "thr" in m else "batch", fin,
            np.mean([r["train_obj"] for r in rs]), np.mean([r["f1"] for r in rs]),
            np.mean([r["outlier"] for r in rs]),
            "%.2f" % np.mean([r.get("moving_out", np.nan) for r in rs])
            if "moving_out" in rs[0] else "-"))
    return out + [""]


def plots(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = sorted({r["cfg"]["n"] for r in rows})
    fig, axs = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 3.6))
    axs = np.atleast_1d(axs)
    style = {"neokm": ("NEO-K-Means (full batch)", "#d62728", "s"),
             "kmeans": ("k-means + NEO assign", "#7f7f7f", "v"),
             "emeans": ("e-means + NEO assign", "#9467bd", "^"),
             "neoem": ("NEO-e-means (CPU, faiss)", "#1f77b4", "o"),
             "neoem-mps": ("NEO-e-means (M5 GPU, MPS)", "#2ca02c", "o"),
             "neoem-thr": ("NEO-e-means threshold (CPU)", "#17becf", "D")}
    for ax, n in zip(axs, ns):
        sub = [r for r in rows if r["cfg"]["n"] == n]
        ref = np.mean([r["train_obj"] for r in sub if r["cfg"]["method"] == "neokm"])
        for meth, (lab, col, mk) in style.items():
            g = agg([r for r in sub if r["cfg"]["method"] == meth], lambda r: r["cfg"].get("T", 0))
            pts = sorted((np.mean([r["time"] for r in rs]),
                          100 * (np.mean([r["train_obj"] for r in rs]) / ref - 1), T)
                         for T, rs in g.items())
            if pts:
                xs, ys, Ts = zip(*pts)
                ax.plot(xs, ys, marker=mk, color=col, label=lab, lw=1.2, ms=5)
                if meth in ("neoem", "neoem-mps"):
                    for x_, y_, T in pts:
                        ax.annotate("%g" % T, (x_, y_), fontsize=7, xytext=(3, 3),
                                    textcoords="offset points", color=col)
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_title("n = %s, k = %d" % (f"{n:,}", sub[0]["cfg"]["k"]))
        ax.set_xlabel("training time (s)")
    axs[0].set_ylabel("NEO objective vs NEO-K-Means@25 (%)")
    axs[-1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "scale_time_vs_objective.png"), dpi=130)


def main():
    lines = ["# NEO-e-means toy experiments", ""]
    ps = os.path.join(R, "paper_synth.json")
    if os.path.exists(ps):
        rows = json.load(open(ps))
        lines += ["## Paper protocol on synth1-3 (best of 5 runs by objective)", "",
                  "| dataset | method | avg F1 | unassigned / true outliers | outlier F1 |",
                  "|---|---|---|---|---|"]
        for r in rows:
            lines.append("| %s | %s | %.3f | %d / %d | %.2f |" % (
                r["dataset"], r["method"], r["f1"], r["n_unassigned"], r["n_outliers"],
                r["outlier_f1"]))
        lines.append("")
    sc = load("scale.jsonl")
    if sc:
        lines += scale_table(sc)
        plots(sc)
    sep = load("separation.jsonl")
    if sep:
        lines += separation_table(sep)
    bt = load("beta.jsonl")
    if bt:
        lines += beta_table(bt)
    open(os.path.join(R, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
