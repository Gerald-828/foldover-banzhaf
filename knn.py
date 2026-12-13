"""K-nearest-neighbour utility with exact Banzhaf values.

U(S) = mean over validation points v of (1/K) * #{j in the K nearest points of S to v : y_j = y_v}
(fewer than K points: all of S counts).  For one validation point, sort the training points by
distance; point i at position p is in the top K of S + i iff fewer than K of the p - 1 closer points
are in S; it then displaces the (K - c)-th member of S among the farther points.  With every other
point in S independently w.p. 1/2:
  phi_i = (1/K) [ a_p P(c < K) - sum_{k<K} P(c = k) sum_{d>=1} C(d-1, K-k-1) 2^{-d} a_{p+d} ],
c ~ Binomial(p - 1, 1/2), a_q = 1{y at position q = y_v}.
"""
import numpy as np
from scipy.special import comb
from scipy.stats import binom


class KNNUtility:
    def __init__(self, X, y, Xv, yv, K=5):
        self.K, self.n = K, len(y)
        d = ((Xv[:, None] - X[None]) ** 2).sum(-1)
        self.order = np.argsort(d, 1, kind="stable")          # (V, n) training indices by distance
        self.a = (y[self.order] == yv[:, None]).astype(float)  # match indicators in sorted order

    def batch(self, masks):
        """U for many masks at once: (T, n) bool -> (T,)"""
        out = np.zeros(len(masks))
        for v in range(len(self.order)):
            m = masks[:, self.order[v]]
            top = m & (np.cumsum(m, 1) <= self.K)
            out += top @ self.a[v]
        return out / (self.K * len(self.order))

    def exact_banzhaf(self, D=400):
        K, n = self.K, self.n
        phi = np.zeros(n)
        dd = np.arange(1, D + 1)
        kern = np.array([comb(dd - 1, m - 1) * 0.5 ** dd for m in range(1, K + 1)])  # (K, D) for m = K - k
        for v in range(len(self.order)):
            a = self.a[v]
            apad = np.concatenate([a, np.zeros(D)])
            # g[m-1, p] = sum_d kern[m-1, d] a[p + d]   (p 0-based)
            win = np.lib.stride_tricks.sliding_window_view(apad[1:], D)[:n]  # win[p, d-1] = a[p + d]
            g = kern @ win.T  # (K, n)
            p = np.arange(n)  # number of closer points = p
            Pc = np.array([binom.pmf(k, p, 0.5) for k in range(K)])  # (K, n): P(c = k)
            val = a * Pc.sum(0) - sum(Pc[k] * g[K - k - 1] for k in range(K))
            phi[self.order[v]] += val
        return phi / (K * len(self.order))

