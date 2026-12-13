"""Re-implementations of the estimators of Li & Yu for (weighted) Banzhaf values, following
github.com/watml/fastpvalue (GELS, ICLR 2024) and github.com/watml/one-for-all (OFA, NeurIPS 2024).
Each scheme returns masks (one row per utility evaluation) and an estimator mapping utilities to values."""

import numpy as np
from scipy.stats import binom


def card_weights(n, w):
    """p_k = P(|S| = k), S ~ Bernoulli(w) subset of the n - 1 other players, k = 0..n-1."""
    return binom.pmf(np.arange(n), n - 1, w)


def _sized_subsets(n, T, g, p_size, sizes, paired):
    M = T // 2 if paired else T
    s = g.choice(sizes, M, p=p_size)
    m = np.argsort(g.random((M, n)), 1) < s[:, None]
    return np.concatenate([m, ~m]) if paired else m


# ---------------------------------------------------------------- GELS (Li & Yu, ICLR 2024)
def gels_masks(n, T, g, w=0.5, paired=False):
    p = card_weights(n, w)
    s = np.arange(1, n + 1)
    q = p / (s / (n + 1) * (n + 1 - s) / n)
    return _sized_subsets(n + 1, T, g, q / q.sum(), s, paired)  # column n is the null player


def gels_est(masks, u, w=0.5):
    n = masks.shape[1] - 1
    p = card_weights(n, w)
    scalar = (p / np.arange(n, 0, -1) * n).sum()
    inc = masks.astype(float)
    m = (inc.T @ u) / np.maximum(inc.sum(0), 1)
    return scalar * (m[:n] - m[n])


# ---------------------------------------------------------------- OFA (Li & Yu, NeurIPS 2024)
def ofa_masks(n, T, g, w=0.5, paired=False):
    p = card_weights(n, w)
    s = np.arange(2, n - 1)
    q = np.sqrt(p[1:n - 2] ** 2 / s + p[2:n - 1] ** 2 / (n - s))
    return _sized_subsets(n, T, g, q / q.sum(), s, paired)


def ofa_constants(U, n, eval_masks):
    """U(empty), U(full), U({i}), U(D - i): 2n + 2 evaluations, given to OFA for free."""
    I = np.eye(n, dtype=bool)
    m = np.concatenate([np.zeros((1, n), bool), np.ones((1, n), bool), I, ~I])
    v = eval_masks(U, m)
    return v[0], v[1], v[2:2 + n], v[2 + n:]


def ofa_est(masks, u, w, const):
    n = masks.shape[1]
    p = card_weights(n, w)
    v_empty, v_full, v_single, v_remove = const
    s = masks.sum(1)
    est_in, est_out = np.zeros((n, n - 3)), np.zeros((n, n - 3))
    for k in np.unique(s):
        if k < 2 or k > n - 2:
            continue
        sel = s == k
        mk, uk = masks[sel].astype(float), u[sel]
        c_in, c_out = mk.sum(0), (1 - mk).sum(0)
        est_in[:, k - 2] = np.where(c_in > 0, mk.T @ uk / np.maximum(c_in, 1), 0)
        est_out[:, k - 2] = np.where(c_out > 0, (1 - mk).T @ uk / np.maximum(c_out, 1), 0)
    v = (est_in * p[None, 1:n - 2]).sum(1) + v_full * p[-1] + v_single * p[0] \
        + (v_remove.sum() - v_remove) * p[-2] / (n - 1)
    v -= (est_out * p[None, 2:n - 1]).sum(1) + v_empty * p[0] + v_remove * p[-1] \
        + (v_single.sum() - v_single) * p[1] / (n - 1)
    return v
