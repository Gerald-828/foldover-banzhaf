"""Weighted Banzhaf values (Li & Yu 2023): Rao-Hamming designs against MSR, GELS and OFA.

    python run_weighted.py DATASET N UTILITY W [R]

UTILITY: lr | sgd.  W: inclusion probability, one of 0.2, 1/3, 1/2, 2/3, 0.8 (q = 5, 3, 2, 3, 5).
For W = 1/2 the design is the Hadamard foldover design and the paired baselines are added.
Reference values: average of ours and MSR, 65,536 trainings each.
Saves results/weighted/{DATASET}_n{N}_{UTILITY}_w{W:.3f}.npy.
"""

import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import baselines as B
import core as C

OUT = os.path.join(C.RESULTS, "weighted")
os.makedirs(OUT, exist_ok=True)
FIELD = {0.5: 2, 1 / 3: 3, 2 / 3: 3, 0.2: 5, 0.8: 5}  # w -> prime q with w q an integer


def design(w):
    q = FIELD[min(FIELD, key=lambda a: abs(a - w))]
    if q == 2:
        return q, C.ours_masks
    return q, lambda n, T, g: C.rao_hamming(n, T, g, w, q)


def main(name, n, util, w, R=10):
    X, y, Xv, yv, Xt, yt, noisy = C.dataset(name, n)
    U = C.make_utility(util, X, y, Xv, yv)
    q, ours = design(w)
    t0 = time.time()
    ref_path = os.path.join(OUT, f"{name}_n{n}_{util}_w{w:.3f}_ref.npz")
    if os.path.exists(ref_path):
        ref = np.load(ref_path)["b"]
    else:
        g = np.random.default_rng(999)
        m1, m2 = ours(n, 65536, g), C.msr_masks(n, 65536, g, w)
        b1, b2 = C.diff_means(m1, C.evaluate(U, m1)), C.diff_means(m2, C.evaluate(U, m2))
        ref = (b1 + b2) / 2
        np.savez(ref_path, b=ref, b1=b1, b2=b2)
        print(f"reference: correlation of the two halves {np.corrcoef(b1, b2)[0, 1]:.3f}", flush=True)

    const = B.ofa_constants(U, n, C.evaluate)  # 2n + 2 trainings that OFA gets for free
    S = {"msr": (lambda n, T, g: C.msr_masks(n, T, g, w), C.diff_means),
         "gels": (lambda n, T, g: B.gels_masks(n, T, g, w), lambda m, u: B.gels_est(m, u, w)),
         "ofa": (lambda n, T, g: B.ofa_masks(n, T, g, w), lambda m, u: B.ofa_est(m, u, w, const))}
    if q == 2:
        S.update({"msr_pair": C.METHODS["msr_pair"], "kb": C.METHODS["kb"],
                  "gels_pair": (lambda n, T, g: B.gels_masks(n, T, g, w, True), lambda m, u: B.gels_est(m, u, w)),
                  "ofa_pair": (lambda n, T, g: B.ofa_masks(n, T, g, w, True), lambda m, u: B.ofa_est(m, u, w, const))})
    S["ours"] = (ours, C.diff_means)

    N = q ** int(np.ceil(np.log((q - 1) * n + 1) / np.log(q)))  # size of one design replicate
    rows = {}
    for T in ([2 * N, 4 * N] if q == 2 else [N, 2 * N]):
        for s, (make, est) in S.items():
            E, A, rho = [], [], []
            for r in range(R):
                m = make(n, T, np.random.default_rng(10 ** 6 * T + r))
                b = est(m, C.evaluate(U, m[:, :n]))  # GELS adds a null player as column n
                E.append(np.mean((b - ref) ** 2))
                A.append(roc_auc_score(noisy, -b))
                rho.append(spearmanr(b, ref)[0])
            rows[T, s] = dict(mse=np.mean(E), auc=np.mean(A), auc_se=np.std(A) / np.sqrt(R), rho=np.mean(rho))
            np.save(os.path.join(OUT, f"{name}_n{n}_{util}_w{w:.3f}.npy"), rows, allow_pickle=True)
        best = min(rows[T, s]["mse"] for s in S if s != "ours")
        for s in S:
            v = rows[T, s]
            print(f"  w={w:.3f} T={T:5d} ({T / n:.1f}n) {s:9s} MSE {v['mse']:.2e} (best baseline / this: "
                  f"{best / v['mse']:5.1f}x)  spearman {v['rho']:.3f}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), *[int(a) for a in sys.argv[5:]])
