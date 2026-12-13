"""Prints the numbers of Tables 2-4 of the report (as LaTeX rows) from the saved results,
plus the no-foldover ablation, the KNN numbers and the data-cleaning check.

    python tables.py
"""

import os

import numpy as np

import core as C

NAMES = {"digits": "Digits", "fashion": "Fashion", "synth": "Synthetic", "adult": "Adult"}
load = lambda *p: np.load(os.path.join(C.RESULTS, *p), allow_pickle=True).item()


def best(r, T, key, baselines=C.BASELINES, low=True):
    vals = [r[T, s][key] for s in baselines]
    return min(vals) if low else max(vals)


print("Table 2: logistic regression, T = 2N (gain = best baseline MSE / ours)")
for d in NAMES:
    for n in [500, 1000]:
        lr, sgd = load("main", f"{d}_n{n}_lr.npy"), load("main", f"{d}_n{n}_sgd.npy")
        T = 2 * C.hadamard_size(n)
        cells = [f"${best(lr, T, 'mse') / lr[T, 'ours']['mse']:.1f}\\times$",
                 f"${best(lr, T, 'rho', low=False):.2f} \\to {lr[T, 'ours']['rho']:.2f}$",
                 f"${best(lr, T, 'auc', low=False):.3f} \\to {lr[T, 'ours']['auc']:.3f}$",
                 f"${best(sgd, T, 'mse') / sgd[T, 'ours']['mse']:.1f}\\times$",
                 f"${best(sgd, T, 'rho', low=False):.2f} \\to {sgd[T, 'ours']['rho']:.2f}$"]
        print(f"{NAMES[d] if n == 500 else '':9s} & {n:4d} & " + " & ".join(cells) + " \\\\")

print("\nTable 3: MLP, n = 1000 (gain at T = 2N, 4N, 8N; Spearman and AUC at 2N)")
for mode, init in [("det", "fixed"), ("noisy", "random")]:
    for d in NAMES:
        f = os.path.join(C.RESULTS, "main", f"{d}_n1000_{mode}.npy")
        if not os.path.exists(f):
            continue
        r = load("main", f"{d}_n1000_{mode}.npy")
        Ts = sorted({k[0] for k in r})
        gains = " & ".join(f"${best(r, T, 'mse') / r[T, 'ours']['mse']:.1f}\\times$" for T in Ts)
        T = Ts[0]
        print(f"{NAMES[d]:9s} & {init} & {gains} & ${best(r, T, 'rho', low=False):.2f} \\to {r[T, 'ours']['rho']:.2f}$"
              f" & ${best(r, T, 'auc', low=False):.3f} \\to {r[T, 'ours']['auc']:.3f}$ \\\\")

print("\nTable 4: weighted Banzhaf, best of MSR/GELS/OFA divided by ours at the smallest budget")
cols = [(500, "lr", 0.2), (500, "lr", 1 / 3), (500, "lr", 2 / 3), (500, "lr", 0.8),
        (1000, "lr", 1 / 3), (1000, "lr", 2 / 3), (500, "sgd", 1 / 3), (500, "sgd", 0.8)]
for d in NAMES:
    cells = []
    for n, util, w in cols:
        r = load("weighted", f"{d}_n{n}_{util}_w{w:.3f}.npy")
        T = min(k[0] for k in r)
        cells.append(f"{best(r, T, 'mse', ['msr', 'gels', 'ofa']) / r[T, 'ours']['mse']:.1f}")
    print(f"{NAMES[d]:9s} & " + " & ".join(cells) + " \\\\")

print("\nAblation, Digits n = 500, LR, T = 2N: gain with foldover / without")
r = load("main", "digits_n500_lr.npy")
T = 2 * C.hadamard_size(500)
print(f"  ours {best(r, T, 'mse') / r[T, 'ours']['mse']:.1f}x, design without foldover {best(r, T, 'mse') / r[T, 'design']['mse']:.1f}x")

print("\nKNN utility, T = 2N")
r = load("knn.npy")["rows"]
T = 2 * C.hadamard_size(1000)
print(f"  gain {best(r, T, 'mse') / r[T, 'ours']['mse']:.1f}x, spearman {best(r, T, 'rho', low=False):.2f} -> {r[T, 'ours']['rho']:.2f}")

print("\nData cleaning, LR: test accuracy after removing the 10% lowest-valued points, T = 2N")
for d in NAMES:
    for n in [500, 1000]:
        r = load("main", f"{d}_n{n}_lr.npy")
        T = 2 * C.hadamard_size(n)
        accs = {s: r[T, s]["acc"] for s in ["msr", "msr_pair", "kb", "ours"]}
        print(f"  {d:8s} n={n:4d}  " + "  ".join(f"{s} {a:.4f}" for s, a in accs.items())
              + f"  (spread {100 * (max(accs.values()) - min(accs.values())):.1f} points)")
