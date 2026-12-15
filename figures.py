"""Makes the four figures of the report from the saved results.

    python figures.py      ->  figures/dv_mse.pdf, spectrum.pdf, knn.pdf, noise.pdf
"""

import os

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import core as C
from knn import KNNUtility

os.makedirs(C.FIGURES, exist_ok=True)
# figures are made at their printed size (text width 5.5 in), so all text is 8 pt (7 pt for ticks and legends)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "mathtext.fontset": "dejavuserif"})
load = lambda *p: np.load(os.path.join(C.RESULTS, *p), allow_pickle=True).item()
STYLE = [("msr", "MSR", dict(c="gray", marker="o")), ("kb", "Kernel Banzhaf", dict(c="tab:blue", marker="s")),
         ("ours", "Ours", dict(c="tab:red", marker="^"))]


def mse_figure():
    """Figure 1: MSE against the budget, n = 1000, deterministic logistic regression."""
    n = 1000
    fig, ax = plt.subplots(1, 4, figsize=(5.9, 1.5), gridspec_kw=dict(wspace=0.5))
    for a, (name, title) in zip(ax, [("digits", "Digits"), ("fashion", "Fashion-MNIST"),
                                          ("synth", "Synthetic"), ("adult", "Adult")]):
        d = load("main", f"{name}_n{n}_lr.npy")
        Ts = sorted({k[0] for k in d})
        for k, lab, st in STYLE:
            a.plot([t / n for t in Ts], [d[t, k]["mse"] for t in Ts], ms=2.5, lw=0.9, label=lab, **st)
        a.set_yscale("log"); a.set_xscale("log", base=2); a.set_xticks([2, 4, 8], ["2", "4", "8"])
        a.set_title(title, pad=2)
        a.set_xlabel("$T/n$")
    ax[0].set_ylabel("MSE")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.savefig(os.path.join(C.FIGURES, "dv_mse.pdf"), bbox_inches="tight", metadata={"CreationDate": None})


def spectrum_figure():
    """Figure 2: predicted vs measured MSE, and the composition of each utility."""
    rows = load("spectrum.npy")
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 2.2), gridspec_kw=dict(width_ratios=[1.3, 2.8], wspace=0.3))
    for key, lab, st in [("msr", "MSR", dict(c="gray", marker="o")), ("pair", "paired sampling", dict(c="tab:blue", marker="s"))]:
        ax[0].scatter([r["pred_" + key] for r in rows.values()], [r[key] for r in rows.values()], s=12, label=lab, **st)
    lo, hi = 1e-7, 1e-4
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=0.6)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi)
    ax[0].set_xlabel("predicted MSE"); ax[0].set_ylabel("measured MSE"); ax[0].set_title("(a) theory vs. experiment")
    ax[0].legend(frameon=False, loc="upper left", handletextpad=0.1, borderaxespad=0.2)

    abbr = {"digits": "D", "fashion": "F", "synth": "S", "adult": "A"}
    groups = ["lr", "sgd", "det", "noisy"]
    keys = [k for u in groups for k in rows if k[2] == u]
    pos = np.array([i + 1.5 * min(groups.index(k[2]), 2) for i, k in enumerate(keys)], float)
    labels = [abbr[k[0]] + {"lr": "\n" + str(k[1] // 100), "sgd": "\n" + str(k[1] // 100), "det": "", "noisy": "*"}[k[2]]
              for k in keys]
    parts = [("main effects", "E1", "#9ecae1"), ("even interactions", "Eeven", "#c6dbef"),
             ("odd interactions ($\\geq$3)", "Eodd3", "tab:red"), ("training noise", "s2", "#bdbdbd")]
    bottom = np.zeros(len(keys))
    tot = np.array([sum(max(rows[k][f], 0) for _, f, _ in parts) for k in keys])
    for lab, f, c in parts:
        v = np.array([max(rows[k][f], 0) for k in keys]) / tot
        ax[1].bar(pos, v, bottom=bottom, color=c, label=lab, width=0.75)
        bottom += v
    ax[1].set_xticks(pos, labels, fontsize=6)
    for us, lab in [(["lr"], "LR, deterministic"), (["sgd"], "LR, SGD"), (["det", "noisy"], "MLP, fixed / random")]:
        sel = [i for i, k in enumerate(keys) if k[2] in us]
        ax[1].text(pos[sel].mean(), 1.03, lab, ha="center", fontsize=7)
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("share of $V$")
    ax[1].set_title("(b) composition of the utility", pad=12)
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    fig.savefig(os.path.join(C.FIGURES, "spectrum.pdf"), bbox_inches="tight", metadata={"CreationDate": None})


def knn_figure():
    """Figure 3: KNN utility, error against budget and one run of MSR and ours at T = 2N."""
    n = 1000
    d = load("knn.npy")
    rows, exact, noisy = d["rows"], d["exact"], d["noisy"]
    X, y, Xv, yv, *_ = C.dataset("digits", n)
    U = KNNUtility(X, y, Xv[:100], yv[:100], K=5)
    T = 2 * C.hadamard_size(n)
    est = {}
    for k in ["msr", "ours"]:
        make, f = C.METHODS[k]
        m = make(n, T, np.random.default_rng(10 ** 6 * T))  # run r = 0 of run_knn.py
        est[k] = f(m, U.batch(m))
        print(f"KNN, one run at T = 2N: {k} spearman {spearmanr(est[k], exact)[0]:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(5.35, 2.1), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1]))
    Ts = sorted({t for t, _ in rows})
    for k, lab, st in STYLE:
        ax[0].plot([t / n for t in Ts], [rows[t, k]["mse"] for t in Ts], ms=3, lw=1, label=lab, **st)
    ax[0].set_yscale("log"); ax[0].set_ylim(top=1e-4)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks([2, 4, 8], ["2", "4", "8"])
    ax[0].set_xlabel("trainings per point $T/n$"); ax[0].set_ylabel("MSE to exact values")
    ax[0].set_title("(a) error vs. budget"); ax[0].legend(frameon=False, loc="upper right", handlelength=1.5, borderaxespad=0.2)
    allv = np.concatenate([exact, est["msr"], est["ours"]])
    pad = 0.05 * (allv.max() - allv.min())
    lim = (allv.min() - pad, allv.max() + pad)
    for a, k, title, c in [(ax[1], "msr", "(b) MSR, $T = 2N$", "gray"), (ax[2], "ours", "(c) Ours, $T = 2N$", "tab:red")]:
        a.plot(lim, lim, "k--", lw=0.6)
        a.scatter(exact[~noisy], est[k][~noisy], s=5, c=c, alpha=0.6, lw=0, label="correct label")
        a.scatter(exact[noisy], est[k][noisy], s=12, c="k", marker="x", lw=0.7, label="flipped label")
        a.set_xlim(lim); a.set_ylim(lim); a.set_aspect("equal")
        a.locator_params(nbins=4)
        a.set_xlabel("exact value"); a.set_title(title)
        a.legend(frameon=False, loc="lower right")
    ax[1].set_ylabel("estimate")
    fig.savefig(os.path.join(C.FIGURES, "knn.pdf"), bbox_inches="tight", metadata={"CreationDate": None})


def noise_figure():
    """Figure 4: gain over the best baseline as Gaussian noise is added, with the theoretical curve."""
    d = load("noise.npy")
    V, T = d["V"], d["T"]
    shares = sorted(k[0] for k in d if isinstance(k, tuple) and k[1] == "ours")
    best = lambda r: min(d[r, k] for k in C.BASELINES)
    gain = np.array([best(r) / d[r, "ours"] for r in shares])
    rr = np.logspace(-3, 1, 200)
    pred = (best(0) + 4 * rr * V / T) / (d[0, "ours"] + 4 * rr * V / T)  # every estimator gains 4 sigma^2 / T
    fig, ax = plt.subplots(figsize=(3.0, 1.9))
    ax.plot(rr / (1 + rr), pred, "k-", lw=0.8, label="theory")
    ax.plot([r / (1 + r) for r in shares], gain, "^", c="tab:red", ms=5, label="measured")
    ax.set_xlabel(r"noise share $\rho_{\mathrm{noise}} = \sigma^2 / (\mathrm{Var}\,U + \sigma^2)$")
    ax.set_ylabel("gain over best baseline")
    ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.legend(frameon=False)
    fig.savefig(os.path.join(C.FIGURES, "noise.pdf"), bbox_inches="tight", metadata={"CreationDate": None})


if __name__ == "__main__":
    mse_figure()
    spectrum_figure()
    knn_figure()
    noise_figure()
