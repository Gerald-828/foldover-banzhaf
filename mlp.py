"""Neural-network utility: many one-hidden-layer MLPs trained in parallel, one per subset.

U(S) = mean validation log-likelihood of an MLP (d -> h -> 1, ReLU) trained by full-batch Adam on S.
A batch of subsets (B, n) is trained at once on the GPU: subset membership enters as sample weights,
and the B models share nothing but the data.  mode='det': every model starts from the same
initialization, so U is a deterministic function of S; mode='noisy': every training draws a fresh
initialization, as with random seeds in practice.
"""
import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class MLPUtility:
    def __init__(self, X, y, Xv, yv, h=32, steps=200, lr=0.02, wd=1e-3, mode="det", batch=512, seed=0):
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
        self.X, self.y, self.Xv, self.yv = f(X), f(y), f(Xv), f(yv)
        self.h, self.steps, self.lr, self.wd, self.mode, self.B = h, steps, lr, wd, mode, batch
        d = X.shape[1]
        g = torch.Generator().manual_seed(seed)
        self.init = [torch.randn(d, h, generator=g) / np.sqrt(d), torch.zeros(h),
                     torch.randn(h, generator=g) / np.sqrt(h), torch.zeros(1)]
        self.rng = np.random.default_rng(seed + 1)

    def _params(self, B):
        if self.mode == "det":
            ps = [p.expand(B, *p.shape).clone() for p in self.init]
        else:
            g = torch.Generator().manual_seed(int(self.rng.integers(2 ** 62)))
            d, h = self.init[0].shape
            ps = [torch.randn(B, d, h, generator=g) / np.sqrt(d), torch.zeros(B, h),
                  torch.randn(B, h, generator=g) / np.sqrt(h), torch.zeros(B, 1)]
        return [p.to(DEV).requires_grad_() for p in ps]

    @staticmethod
    def _logits(X, W1, b1, w2, b2):
        H = torch.relu(torch.einsum("nd,bdh->bnh", X, W1) + b1[:, None, :])
        return torch.einsum("bnh,bh->bn", H, w2) + b2

    def _run(self, masks):
        B = len(masks)
        M = torch.tensor(masks, dtype=torch.float32, device=DEV)
        cnt = M.sum(1).clamp(min=1)
        ps = self._params(B)
        opt = torch.optim.Adam(ps, lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            z = self._logits(self.X, *ps)
            nll = torch.nn.functional.binary_cross_entropy_with_logits(z, self.y.expand(B, -1), reduction="none")
            loss = ((nll * M).sum(1) / cnt).sum() + self.wd * (ps[0].pow(2).sum() + ps[2].pow(2).sum())
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = self._logits(self.Xv, *ps)
            ll = -torch.nn.functional.binary_cross_entropy_with_logits(z, self.yv.expand(B, -1), reduction="none")
            return ll.mean(1).cpu().numpy().astype(float)

    def batch(self, masks):
        masks = np.asarray(masks, bool)
        return np.concatenate([self._run(masks[i:i + self.B]) for i in range(0, len(masks), self.B)])
