"""Aggregate results/*.jsonl into tables (results/summary.md) and plots."""
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "results")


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


NAMES = {"kmeans": "k-means (Lloyd 25 it, faiss CPU) + NEO assign",
         "neokm": "NEO-K-Means (full batch, 25 it, CPU)",
         "emeans": "e-means (faiss CPU) + NEO assign",
         "emeans-cuda": "e-means (faiss GPU, Triton) + NEO assign",
         "neoem": "NEO-e-means (CPU, faiss)",
         "neoem-thr": "NEO-e-means threshold (CPU)",
         "neoem-numpy": "NEO-e-means (CPU, pure NumPy, no faiss)",
         "neoem-cuda": "NEO-e-means (A100, TF32)",
         "neoem-thr-cuda": "NEO-e-means threshold (A100, TF32)",
         "neoem-cuda-fp32": "NEO-e-means (A100, FP32)",
         "neoem-mps": "NEO-e-means (Apple M5, MPS)"}


def pretty(lbl):
    base, _, T = lbl.partition("@")
    return NAMES.get(base, base) + (" T=%s" % T[1:] if T else "")


def scale_table(rows, title):
    out = ["## %s (d=32, alpha=0.1, beta=0.01, nearest-center distance 4 sigma)" % title, "",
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
            out.append("| %s | %.2f | %.4f | %s | %.4f | %.4f | %.3f |" % (pretty(m), t, tr, rel, te, f1, of))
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
        out.append("| %g | %s | %s | %s | %.4f | %.4f | %.3f | %s |" % (
            b, B, "threshold" if "thr" in m else "batch", fin,
            np.mean([r["train_obj"] for r in rs]), np.mean([r["f1"] for r in rs]),
            np.mean([r["outlier"] for r in rs]),
            "%.2f" % np.mean([r.get("moving_out", np.nan) for r in rs])
            if "moving_out" in rs[0] else "-"))
    return out + [""]


def cpu_table(rows):
    out = ["## CPU only (A100 server, 32 OpenMP threads on a ~30-core quota, faiss kernels)", "",
           "alpha=0.1, beta=0.01, n=1e6, one seed. Time is training (+ NEO assignment for e-means); "
           "objective = NEO objective per point (lower is better).", "",
           "| d | k | method | time (s) | train obj | avg F1 |", "|---|---|---|---|---|---|"]
    grid = [r for r in rows if not r["cfg"].get("threads")]
    for key in sorted({(r["cfg"]["d"], r["cfg"]["k"]) for r in grid}):
        sub = [r for r in grid if (r["cfg"]["d"], r["cfg"]["k"]) == key]
        for r in sorted(sub, key=lambda r: (r["cfg"]["method"], r["cfg"].get("T", 0))):
            out.append("| %d | %d | %s | %.2f | %.4f | %.4f |" % (
                key[0], key[1], pretty(label(r["cfg"])).replace("25 it", "%d it" % r["cfg"].get("iters", 25)),
                r["time"], r["train_obj"], r["f1"]))
    th = load("cpu_threads.jsonl") or [r for r in rows if r["cfg"].get("threads")]
    if th:
        out += ["", "### Thread scaling (n=1e6, d=64, k=1024, T=3; OpenMP and BLAS threads limited)", "",
                "| threads | e-means (s) | NEO-e-means (s) | ratio |", "|---|---|---|---|"]
        g = agg(th, lambda r: (r["cfg"]["threads"], r["cfg"]["method"]))
        for t in sorted({r["cfg"]["threads"] for r in th}):
            e = g.get((t, "emeans"), [{}])[0].get("time", np.nan)
            nm = g.get((t, "neoem"), [{}])[0].get("time", np.nan)
            out.append("| %d | %.2f | %.2f | %.2f |" % (t, e, nm, nm / e))
    return out + [""]


def plots(rows, fname="scale_time_vs_objective.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = sorted({r["cfg"]["n"] for r in rows if r["cfg"]["method"] == "neokm"})  # needs the reference
    fig, axs = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 3.6))
    axs = np.atleast_1d(axs)
    style = {"neokm": ("NEO-K-Means (full batch, CPU)", "#d62728", "s"),
             "kmeans": ("k-means + NEO assign (CPU)", "#7f7f7f", "v"),
             "emeans": ("e-means + NEO assign (CPU)", "#9467bd", "^"),
             "emeans-cuda": ("e-means + NEO assign (A100)", "#e377c2", "^"),
             "neoem": ("NEO-e-means (CPU)", "#1f77b4", "o"),
             "neoem-cuda": ("NEO-e-means (A100, TF32)", "#2ca02c", "o"),
             "neoem-cuda-fp32": ("NEO-e-means (A100, FP32)", "#bcbd22", "P"),
             "neoem-mps": ("NEO-e-means (M5 GPU, MPS)", "#2ca02c", "o"),
             "neoem-thr": ("NEO-e-means threshold (CPU)", "#17becf", "D"),
             "neoem-thr-cuda": ("NEO-e-means threshold (A100)", "#8c564b", "D")}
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
                if meth in ("neoem", "neoem-mps", "neoem-cuda"):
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
    fig.savefig(os.path.join(R, fname), dpi=130)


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
    sc = load("scale_a100.jsonl")
    nk = load("scale_neokm.jsonl")  # NEO-K-Means re-run with the exact small-m search
    if nk:
        done = {r["cfg"]["n"] for r in nk}
        sc = [r for r in sc if not (r["cfg"]["method"] == "neokm" and r["cfg"]["n"] in done)] + nk
    # A config run twice keeps its last result; scale_rerun.jsonl holds re-runs of single
    # configs whose first timing was disturbed.
    sc = list({json.dumps(r["cfg"], sort_keys=True): r for r in sc + load("scale_rerun.jsonl")}.values())
    if sc:
        lines += scale_table(sc, "Scaling on an A100 80GB server (30-core CPU quota)")
        plots(sc, "scale_a100_time_vs_objective.png")
    cp = load("cpu.jsonl")
    if cp:
        lines += cpu_table(cp)
    real = os.path.join(R, "real.json")
    if os.path.exists(real):
        rows = json.load(open(real))
        lines += ["## Real multi-label data (paper Table 2 protocol, min-max scaled features)", "",
                  "| dataset | method | F1 best-of-5 | F1 mean +- std (20 seeds) | paper NEO F1 |",
                  "|---|---|---|---|---|"]
        for r in rows:
            lines.append("| %s | %s | %.3f | %.3f +- %.3f | %.3f |" % (
                r["dataset"], r["method"], r["f1_best_of_5"], r["f1_mean"], r["f1_std"],
                r["paper_neo"]))
        lines.append("")
    rev = os.path.join(R, "revival_ablation.json")
    if os.path.exists(rev):
        rows = json.load(open(rev))
        lines += ["## Revival ablation (5 seeds)", "",
                  "| dataset | method | F1 | NEO objective / n |", "|---|---|---|---|"]
        for r in rows:
            lines.append("| %s | %s | %.3f +- %.3f | %.5f |" % (
                r["dataset"], r["method"], r["f1"], r["f1_std"], r["obj"]))
        lines.append("")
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
