"""Exactness check: a noiseless utility with main effects and pairwise interactions only.
Our estimator (and Kernel Banzhaf) should recover the values up to rounding.

    python check_exact.py
"""

import numpy as np

import core as C

n, R, n_pairs = 1000, 10, 20000
g0 = np.random.default_rng(0)
a = g0.normal(size=n)
J = g0.choice(n, (n_pairs, 2))
J = J[J[:, 0] != J[:, 1]]
b = g0.normal(size=len(J))


def U(masks):
    x = 2 * masks.astype(float) - 1
    return 3.0 + x @ a + (x[:, J[:, 0]] * x[:, J[:, 1]]) @ b


exact = 2 * a
T = 2 * C.hadamard_size(n)
for k, (make, est) in C.METHODS.items():
    E = [np.mean((est(m, U(m)) - exact) ** 2) for m in (make(n, T, np.random.default_rng(r)) for r in range(R))]
    print(f"{k:8s} RMSE {np.mean(E) ** 0.5:.1e}")
