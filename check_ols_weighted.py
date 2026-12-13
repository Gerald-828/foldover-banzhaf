"""Weighted values: random Bernoulli(w) subsets with least squares on 0/1 indicators, against our
Rao-Hamming design (needs the reference values from run_weighted.py).

    python check_ols_weighted.py DATASET N W
"""

import os
import sys

import numpy as np
from scipy.stats import spearmanr

import core as C

name, n, w = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
X, y, Xv, yv, Xt, yt, noisy = C.dataset(name, n)
U = C.LRUtility(X, y, Xv, yv)
ref = np.load(os.path.join(C.RESULTS, "weighted", f"{name}_n{n}_lr_w{w:.3f}_ref.npz"))["b"]
q = 3 if abs(w * 3 - round(w * 3)) < 1e-9 else 5
N = q ** int(np.ceil(np.log((q - 1) * n + 1) / np.log(q)))


def ols01(m, u):  # coefficients of the 0/1 inclusion indicators
    Z = np.concatenate([np.ones((len(u), 1)), m.astype(float)], 1)
    return np.linalg.lstsq(Z, u, rcond=None)[0][1:]


for T in [N, 2 * N]:
    for s, make, est in [("msr+ols", lambda g: C.msr_masks(n, T, g, w), ols01),
                         ("ours", lambda g: C.rao_hamming(n, T, g, w, q), C.diff_means)]:
        E, rho = [], []
        for r in range(6):
            m = make(np.random.default_rng(10 ** 6 * T + r))
            b = est(m, C.evaluate(U, m))
            E.append(np.mean((b - ref) ** 2))
            rho.append(spearmanr(b, ref)[0])
        print(f"{name} n={n} w={w:.3f} T={T} {s:8s} MSE {np.mean(E):.2e}  spearman {np.mean(rho):.3f}", flush=True)
