"""Nearest-neighbour utility with exact Banzhaf values (Digits, n = 1000, K = 5).

    python run_knn.py [R]

Part 1: MSE to the exact values at T = 2N, 4N, 8N.  Saves results/knn.npy.
Part 2: the same utility plus Gaussian noise of variance sigma^2 = r Var(U) per training, T = 2N.
        Saves results/noise.npy.
"""

import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import core as C
from knn import KNNUtility

R = int(sys.argv[1]) if len(sys.argv) > 1 else 10
n = 1000
X, y, Xv, yv, Xt, yt, noisy = C.dataset("digits", n)
U = KNNUtility(X, y, Xv[:100], yv[:100], K=5)
t0 = time.time()
exact = U.exact_banzhaf()
print(f"exact values in {time.time() - t0:.1f}s, AUC {roc_auc_score(noisy, -exact):.3f}", flush=True)
N = C.hadamard_size(n)

rows = {}
for T in [2 * N, 4 * N, 8 * N]:
    for k, (make, est) in C.METHODS.items():
        E, rho, A = [], [], []
        for r in range(R):
            m = make(n, T, np.random.default_rng(10 ** 6 * T + r))
            b = est(m, U.batch(m))
            E.append(np.mean((b - exact) ** 2))
            rho.append(spearmanr(b, exact)[0])
            A.append(roc_auc_score(noisy, -b))
        rows[T, k] = dict(mse=np.mean(E), mse_se=np.std(E) / np.sqrt(R), rho=np.mean(rho), auc=np.mean(A))
    best = min(rows[T, k]["mse"] for k in C.BASELINES)
    for k in C.METHODS:
        q = rows[T, k]
        print(f"  T={T} ({T / n:.1f}n) {k:8s} MSE {q['mse']:.2e} (best baseline / this: {best / q['mse']:5.1f}x)"
              f"  spearman {q['rho']:.3f}  AUC {q['auc']:.3f}", flush=True)
np.save(os.path.join(C.RESULTS, "knn.npy"), dict(rows=rows, exact=exact, noisy=noisy), allow_pickle=True)

# noise: every estimator gets the same extra 4 sigma^2 / T, so the gain shrinks towards 1
V = U.batch(np.random.default_rng(7).random((4096, n)) < 0.5).var()
T = 2 * N
methods = {k: C.METHODS[k] for k in ["msr", "msr_pair", "kb", "ours"]}
rows = {}
for share in [0, 0.01, 0.03, 0.1, 0.3, 1, 3]:
    sig = np.sqrt(share * V)
    for k, (make, est) in methods.items():
        E = []
        for rep in range(R):
            m = make(n, T, np.random.default_rng(10 ** 6 * T + rep))
            u = U.batch(m) + sig * np.random.default_rng(rep + 77).normal(size=len(m))
            E.append(np.mean((est(m, u) - exact) ** 2))
        rows[share, k] = np.mean(E)
    best = min(rows[share, k] for k in C.BASELINES)
    print(f"sigma^2 / Var(U) = {share:4.2f}: gain {best / rows[share, 'ours']:.1f}x", flush=True)
rows["V"], rows["T"] = V, T
np.save(os.path.join(C.RESULTS, "noise.npy"), rows, allow_pickle=True)
