"""Main experiment: Banzhaf values of logistic regression and MLP utilities.

    python run_main.py DATASET N UTILITY [R]

DATASET: digits | fashion | synth | adult
UTILITY: lr (logistic regression, deterministic) | sgd (logistic regression by SGD, fresh seed per
         training) | det (MLP, fixed initialization) | noisy (MLP, fresh initialization)

Reference values: average of ours and Kernel Banzhaf, 65,536 trainings each (computed once and
cached). Then every method in core.METHODS is run R times at T = 2N, 4N, 8N.
Saves results/main/{DATASET}_n{N}_{UTILITY}.npy.
"""

import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import core as C

OUT = os.path.join(C.RESULTS, "main")
os.makedirs(OUT, exist_ok=True)


def reference(U, n, path):
    if os.path.exists(path):
        return np.load(path)["b"]
    g = np.random.default_rng(999)
    m1 = C.ours_masks(n, 65536, g)
    m2 = C.fold(C.msr_masks)(n, 65536, g)
    b1 = C.diff_means(m1, C.evaluate(U, m1))
    b2 = C.ols(m2, C.evaluate(U, m2))
    np.savez(path, b=(b1 + b2) / 2, b1=b1, b2=b2)
    print(f"reference: correlation of the two halves {np.corrcoef(b1, b2)[0, 1]:.3f}", flush=True)
    return (b1 + b2) / 2


def main(name, n, util, R=10):
    X, y, Xv, yv, Xt, yt, noisy = C.dataset(name, n)
    U = C.make_utility(util, X, y, Xv, yv)
    cleaning = util in ("lr", "sgd")  # data cleaning is only reported for logistic regression
    t0 = time.time()
    ref = reference(U, n, os.path.join(OUT, f"{name}_n{n}_{util}_ref.npz"))
    msg = f"{name} n={n} {util}: reference AUC {roc_auc_score(noisy, -ref):.3f}"
    if cleaning:
        acc_all = LogisticRegression(max_iter=1000).fit(X, y).score(Xt, yt)
        msg += f", test acc all data {acc_all:.4f}, after removing 10% by reference {C.removal_acc(X, y, Xt, yt, ref):.4f}"
    print(msg, flush=True)

    N = C.hadamard_size(n)
    rows = {}
    for T in [2 * N, 4 * N, 8 * N]:
        for s, (make, est) in C.METHODS.items():
            E, A, S, acc = [], [], [], []
            for r in range(R):
                m = make(n, T, np.random.default_rng(10 ** 6 * T + r))
                b = est(m, C.evaluate(U, m))
                E.append(np.mean((b - ref) ** 2))
                A.append(roc_auc_score(noisy, -b))
                S.append(spearmanr(b, ref)[0])
                if cleaning:
                    acc.append(C.removal_acc(X, y, Xt, yt, b))
            rows[T, s] = dict(mse=np.mean(E), mse_all=np.array(E), auc=np.mean(A),
                              auc_se=np.std(A) / np.sqrt(R), rho=np.mean(S))
            if cleaning:
                rows[T, s].update(acc=np.mean(acc), acc_se=np.std(acc) / np.sqrt(R))
            np.save(os.path.join(OUT, f"{name}_n{n}_{util}.npy"), rows, allow_pickle=True)
        best = min(rows[T, s]["mse"] for s in C.BASELINES)
        for s in C.METHODS:
            q = rows[T, s]
            print(f"  T={T:5d} ({T / n:.1f}n) {s:8s} MSE {q['mse']:.2e} (best baseline / this: {best / q['mse']:5.1f}x)"
                  f"  spearman {q['rho']:.3f}  AUC {q['auc']:.3f}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *[int(a) for a in sys.argv[4:]])
