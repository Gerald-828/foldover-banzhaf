"""Data sets, utilities, subset designs and estimators shared by all experiments.

A subset of the n training points is a boolean mask of length n. A design returns T masks, one per
model training, and an estimator turns the T observed utilities into n Banzhaf values.
"""

import csv
import os

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import hadamard
from sklearn.datasets import load_digits, make_classification
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")


# ---------------------------------------------------------------- data

def _load(name):
    if name == "digits":  # 0-4 vs 5-9
        X, y = load_digits(return_X_y=True)
        return X / 16.0, (y >= 5).astype(int)
    if name == "fashion":  # T-shirt vs shirt, PCA to 32 dimensions
        import torchvision
        ds = torchvision.datasets.FashionMNIST(DATA, train=True, download=True)
        keep = (ds.targets == 0) | (ds.targets == 6)
        X = ds.data[keep].reshape(int(keep.sum()), -1).float().numpy() / 255.0
        y = (ds.targets[keep] == 6).int().numpy()
        return PCA(32, random_state=0).fit_transform(X), y
    if name == "synth":
        return make_classification(n_samples=4000, n_features=20, n_informative=8, flip_y=0.0,
                                   class_sep=1.0, random_state=0)
    if name == "adult":  # UCI Adult, numeric columns standardized, categorical columns one-hot
        rows = [r for r in csv.reader(open(os.path.join(DATA, "adult.data")), skipinitialspace=True)
                if len(r) == 15]
        y = np.array([r[14] == ">50K" for r in rows], int)
        cols = []
        for j in range(14):
            v = [r[j] for r in rows]
            if j in (0, 2, 4, 10, 11, 12):
                cols.append(np.array(v, float)[:, None])
            else:
                cats = sorted(set(v))
                cols.append((np.array(v)[:, None] == np.array(cats)[None]).astype(float))
        return StandardScaler().fit_transform(np.concatenate(cols, 1)), y
    raise ValueError(name)


def dataset(name, n, n_val=500, n_test=2000, noise=0.1, seed=0):
    """Random train/validation/test split with a fraction `noise` of the training labels flipped.
    Returns X, y, Xv, yv, Xt, yt and the boolean vector of flipped points."""
    X, y = _load(name)
    g = np.random.default_rng(seed)
    idx = g.permutation(len(y))
    n_test = min(n_test, len(y) - n - n_val)
    tr, va, te = idx[:n], idx[n:n + n_val], idx[n + n_val:n + n_val + n_test]
    ytr = y[tr].copy()
    flip = g.choice(n, int(noise * n), replace=False)
    ytr[flip] = 1 - ytr[flip]
    noisy = np.zeros(n, bool)
    noisy[flip] = True
    return X[tr], ytr, X[va], y[va], X[te], y[te], noisy


# ---------------------------------------------------------------- utilities

class LRUtility:
    """U(S) = mean validation log-likelihood of logistic regression trained on S (deterministic)."""

    def __init__(self, X, y, Xv, yv):
        self.X, self.y, self.Xv, self.yv = X, y, Xv, yv
        p = yv.mean()
        self.base = p * np.log(p) + (1 - p) * np.log(1 - p)  # used when S has < 2 points or one class

    def fit(self, X, y):
        return LogisticRegression(C=1.0, max_iter=300).fit(X, y)

    def __call__(self, mask):
        if mask.sum() < 2 or len(np.unique(self.y[mask])) < 2:
            return self.base
        m = self.fit(self.X[mask], self.y[mask])
        pr = np.clip(m.predict_proba(self.Xv)[np.arange(len(self.yv)), self.yv], 1e-12, 1)
        return np.log(pr).mean()


class SGDUtility(LRUtility):
    """Same, but trained by SGD with a fresh random seed every call (a noisy utility)."""

    def fit(self, X, y):
        seed = int(np.random.default_rng().integers(2 ** 31))
        return SGDClassifier(loss="log_loss", alpha=1e-2, max_iter=10, tol=None, random_state=seed).fit(X, y)


def evaluate(U, masks, jobs=8):
    """Utilities of many masks; uses U.batch if the utility has one, otherwise parallel calls."""
    if hasattr(U, "batch"):
        return U.batch(masks)
    return np.array(Parallel(n_jobs=jobs, batch_size=64)(delayed(U)(m) for m in masks))


def make_utility(kind, X, y, Xv, yv):
    if kind == "lr":
        return LRUtility(X, y, Xv, yv)
    if kind == "sgd":
        return SGDUtility(X, y, Xv, yv)
    from mlp import MLPUtility  # kind = "det" or "noisy"
    return MLPUtility(X, y, Xv, yv, mode=kind)


# ---------------------------------------------------------------- designs

def hadamard_size(n):
    """Smallest power of two N >= n + 1."""
    return 1 << int(np.ceil(np.log2(n + 1)))


def msr_masks(n, T, g, w=0.5):
    """T independent subsets, each point included with probability w (MSR)."""
    return g.random((T, n)) < w


def design_masks(n, T, g):
    """Randomized Hadamard design: random distinct non-constant columns, random signs, shuffled rows.
    Independent replicates of N rows until T rows."""
    N = hadamard_size(n)
    H = hadamard(N)[:, 1:]
    out = []
    for _ in range(int(np.ceil(T / N))):
        cols = g.choice(N - 1, n, replace=False)
        sgn = g.choice([-1, 1], n)
        rows = g.permutation(N)
        out.append((H[np.ix_(rows, cols)] * sgn) > 0)
    return np.concatenate(out)[:T]


def fold(make):
    """Foldover: T/2 masks from `make` followed by their complements."""
    def f(n, T, g):
        m = make(n, T // 2, g)
        return np.concatenate([m, ~m])
    return f


ours_masks = fold(design_masks)


def rao_hamming(n, T, g, w, q):
    """Rao-Hamming orthogonal array over GF(q), q prime: row a in GF(q)^m, column = projective point
    p_i, level (a . p_i + c_i) mod q with a random shift c_i, point included iff level < w q.
    Uses the smallest m with (q^m - 1) / (q - 1) >= n; replicates fill the budget T."""
    k = int(round(w * q))
    assert abs(k / q - w) < 1e-9
    m = 1
    while (q ** m - 1) // (q - 1) < n:
        m += 1
    N = q ** m
    A = np.array(np.unravel_index(np.arange(N), (q,) * m)).T
    P = A[1:]
    P = P[np.array([p[np.flatnonzero(p)[0]] == 1 for p in P])]
    out = []
    for _ in range(int(np.ceil(T / N))):
        cols = P[g.choice(len(P), n, replace=False)]
        lev = (A @ cols.T + g.integers(q, size=n)) % q
        out.append(lev[g.permutation(N)] < k)
    return np.concatenate(out)[:T]


# ---------------------------------------------------------------- estimators

def diff_means(masks, u):
    """mean of U over subsets containing i minus mean over subsets without i."""
    inc = masks.astype(float)
    n_in = inc.sum(0)
    n_out = len(u) - n_in
    return (inc.T @ u) / np.maximum(n_in, 1) - ((1 - inc).T @ u) / np.maximum(n_out, 1)


def ols(masks, u):
    """Least squares on +-1 indicators (Kernel Banzhaf when used with complementary pairs)."""
    Z = np.concatenate([np.ones((len(u), 1)), 2.0 * masks - 1], 1)
    return 2 * np.linalg.lstsq(Z, u, rcond=None)[0][1:]


# Banzhaf estimators compared in the paper: name -> (design, estimator)
METHODS = {
    "msr": (msr_masks, diff_means),            # MSR (Wang & Jia 2023)
    "msr_pair": (fold(msr_masks), diff_means),  # paired sampling
    "kb": (fold(msr_masks), ols),               # Kernel Banzhaf (Liu et al. 2024)
    "design": (design_masks, diff_means),       # ablation: design without foldover
    "ours": (ours_masks, diff_means),
}
BASELINES = ["msr", "msr_pair", "kb"]


def removal_acc(X, y, Xt, yt, values, frac=0.1):
    """Test accuracy after removing the fraction `frac` of training points with the lowest values."""
    keep = np.argsort(values)[int(frac * len(values)):]
    return LogisticRegression(C=1.0, max_iter=500).fit(X[keep], y[keep]).score(Xt, yt)
