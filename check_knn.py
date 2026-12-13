"""Checks the closed form for the exact KNN Banzhaf values against brute force over all 2^12 subsets.

    python check_knn.py
"""

import itertools

import numpy as np
from sklearn.datasets import load_digits

import core as C
from knn import KNNUtility

X, y = load_digits(return_X_y=True)
X, y = X / 16.0, (y >= 5).astype(int)
g = np.random.default_rng(3)
idx = g.permutation(len(y))
tr, va = idx[:12], idx[12:62]
ytr = y[tr].copy()
flip = g.choice(12, 2, replace=False)
ytr[flip] = 1 - ytr[flip]

U = KNNUtility(X[tr], ytr, X[va], y[va], K=3)
masks = np.array(list(itertools.product([False, True], repeat=12)))
brute = C.diff_means(masks, U.batch(masks))
print("max |closed form - brute force|:", np.abs(U.exact_banzhaf() - brute).max(), " scale:", np.abs(brute).max())
