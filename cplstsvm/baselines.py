"""Baselines used in the experiments.

LSTSVM   : Kumar & Gopal (2009), two classes, eps = 1e-4, c chosen by 5-fold CV (the standard protocol).
GBLSTSVM : Tanveer, Sharma, Quadir & Sajid, Pattern Recognition 170 (2026) 112021. Granular balls from the authors'
           recursive 2-means generator (split while purity < threshold, drop balls with fewer than `num` points);
           planes from their closed form with radii in the targets; normalised-distance decision rule of the paper.
           Linear version only. Re-implemented here from the paper and the authors' released code.
ridge_full_conformal : one-vs-rest least squares classifier with exact full conformal prediction (same rank-one idea).
"""
from collections import Counter
import zlib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold
from .conformal import _lower

C_CV = 10.0 ** np.arange(-5, 6)
PURITIES = np.round(np.arange(0.925, 0.9851, 0.01), 3)
MIN_BALL = (2, 3, 4)


# ----------------------------------------------------------------- twin planes with ball radii (LSTSVM: radius 0)
def twin_planes(Fp, Fn, Rp, Rn, cs, eps=1e-4):
    """Planes for every c in cs. Fp/Fn: rows of class +1 / -1 (points or ball centres); Rp/Rn: radii."""
    H = np.hstack([Fp, np.ones((len(Fp), 1))])
    G = np.hstack([Fn, np.ones((len(Fn), 1))])
    HtH, GtG, I = H.T @ H, G.T @ G, eps * np.eye(H.shape[1])
    r1, r2 = G.T @ (1.0 + Rn), H.T @ (1.0 + Rp)
    Z1 = np.array([-np.linalg.solve(GtG + HtH / c + I, r1) for c in cs])
    Z2 = np.array([np.linalg.solve(HtH + GtG / c + I, r2) for c in cs])
    return Z1, Z2


def _predict(Z1, Z2, X):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    d1 = np.abs(Z1 @ Xb.T) / np.maximum(np.linalg.norm(Z1[:, :-1], axis=1), 1e-300)[:, None]
    d2 = np.abs(Z2 @ Xb.T) / np.maximum(np.linalg.norm(Z2[:, :-1], axis=1), 1e-300)[:, None]
    return np.where(d1 <= d2, 1.0, -1.0)                     # (n_c, m)


# ----------------------------------------------------------------- granular balls
class BallTree:
    """Top-down split tree of the authors' generator: a ball is split by 2-means while its purity is below the
    threshold. Each split does not depend on the threshold, so one tree gives the ball set for every purity."""

    def __init__(self, X, y, seed=0):
        self.X, self.y, self.base, self.nodes = X, y, int(seed), []
        stack = [self._make(np.arange(len(y)))]
        while stack:
            k = stack.pop()
            idx, pur, lab, _ = self.nodes[k]
            if pur < 1.0 and len(idx) > 1:
                a, b = self._split(idx)
                ka, kb = self._make(a), self._make(b)
                self.nodes[k] = (idx, pur, lab, (ka, kb))
                stack.extend([kb, ka])

    def _make(self, idx):
        cnt = Counter(self.y[idx].tolist())
        lab = max(cnt, key=cnt.get)
        self.nodes.append((idx, cnt[lab] / len(idx), lab, None))
        return len(self.nodes) - 1

    def _split(self, idx):
        seed = (zlib.crc32(np.asarray(idx, np.int64).tobytes()) ^ (self.base * 2654435761)) % (2 ** 31 - 1)
        lab = KMeans(n_clusters=2, n_init="auto", random_state=seed).fit(self.X[idx]).labels_
        if (lab == 0).any() and (lab == 1).any():
            return idx[lab == 0], idx[lab == 1]
        return idx[:1], idx[1:]

    def balls(self, purity, num):
        """(centres, radii, labels) of the balls at this purity threshold, dropping balls with < num points."""
        out, stack = [], [0]
        while stack:
            idx, pur, lab, ch = self.nodes[stack.pop()]
            if pur >= purity or len(idx) <= 1 or ch is None:
                if len(idx) >= num:
                    out.append((idx, lab))
            else:
                stack.extend([ch[1], ch[0]])
        C = np.array([self.X[i].mean(0) for i, _ in out])
        R = np.array([np.linalg.norm(self.X[i] - self.X[i].mean(0), axis=1).mean() for i, _ in out])
        return C, R, np.array([l for _, l in out], float)


# ----------------------------------------------------------------- tuned point classifiers (labels +1 / -1)
def fit_predict_lstsvm_gblstsvm(X, y, Xt, seed=0):
    """Tune LSTSVM (c) and GBLSTSVM (purity, num, c) by the same 5-fold CV; return both test predictions."""
    acc_ls = np.zeros(len(C_CV))
    acc_gb = np.zeros((len(PURITIES), len(MIN_BALL), len(C_CV)))
    ok = np.zeros_like(acc_gb)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y):
        Xa, ya = X[tr], y[tr]
        acc_ls += (_predict(*twin_planes(Xa[ya > 0], Xa[ya < 0], np.zeros((ya > 0).sum()), np.zeros((ya < 0).sum()), C_CV), X[va]) == y[va]).mean(1)
        tree = BallTree(Xa, ya, seed)
        for i, p in enumerate(PURITIES):
            for j, m in enumerate(MIN_BALL):
                C, R, L = tree.balls(p, m)
                if len(L) and (L > 0).any() and (L < 0).any():
                    acc_gb[i, j] += (_predict(*twin_planes(C[L > 0], C[L < 0], R[L > 0], R[L < 0], C_CV), X[va]) == y[va]).mean(1)
                    ok[i, j] += 1
    acc_gb = np.where(ok == 5, acc_gb, -1)
    k = int(np.argmax(acc_ls))
    pred_ls = _predict(*twin_planes(X[y > 0], X[y < 0], np.zeros((y > 0).sum()), np.zeros((y < 0).sum()), C_CV[k:k + 1]), Xt)[0]
    i, j, k = np.unravel_index(int(np.argmax(acc_gb)), acc_gb.shape)
    C, R, L = BallTree(X, y, seed).balls(PURITIES[i], MIN_BALL[j])
    pred_gb = _predict(*twin_planes(C[L > 0], C[L < 0], R[L > 0], R[L < 0], C_CV[k:k + 1]), Xt)[0]
    return pred_ls, pred_gb


# ----------------------------------------------------------------- full-conformal ridge classifier
def ridge_full_conformal(Xa, y, Xt, K, lam, mem=2.5e8):
    """One-vs-rest least squares classifier (targets +-1), score max_{k != y} f_k - f_y, exact rank-one full CP."""
    n, D = Xa.shape
    mt = len(Xt)
    Y = -np.ones((n, K)); Y[np.arange(n), y] = 1.0
    Sinv = np.linalg.inv(Xa.T @ Xa + lam * np.eye(D))
    W = Sinv @ (Xa.T @ Y); F = Xa @ W
    p_lc = np.empty((mt, K)); ar = np.arange(n)
    chunk = max(8, int(mem / (8.0 * n * K)))
    for a0 in range(0, mt, chunk):
        X = Xt[a0:a0 + chunk]; mc = len(X)
        U = Sinv @ X.T; h = np.einsum("ji,ij->i", U, X); G = Xa @ U; Ft = X @ W
        for lab in range(K):
            t = -np.ones(K); t[lab] = 1.0
            coef = (t[None, :] - Ft) / (1.0 + h)[:, None]
            Fn = F[:, None, :] + G[:, :, None] * coef[None, :, :]
            own = Fn[ar, :, y]; Fn[ar, :, y] = -np.inf
            s = Fn.max(2) - own
            Ftn = Ft + h[:, None] * coef
            ot = Ftn[:, lab].copy(); Ftn[:, lab] = -np.inf
            ge = s >= _lower(Ftn.max(1) - ot)[None, :]
            r = y == lab
            p_lc[a0:a0 + mc, lab] = (ge[r].sum(0) + 1.0) / (r.sum() + 1.0)
    return p_lc


def ridge_select_lambda(Xa, y, K, grid=10.0 ** np.arange(-5, 6)):
    """Ridge penalty by exact leave-one-out accuracy."""
    Y = -np.ones((len(y), K)); Y[np.arange(len(y)), y] = 1.0
    s, V = np.linalg.eigh(Xa.T @ Xa)
    XV, B = Xa @ V, V.T @ (Xa.T @ Y)
    accs = []
    for l in grid:
        d = 1.0 / (np.maximum(s, 0) + l)
        F = XV @ (B * d[:, None]); h = (XV * XV) @ d
        accs.append((((F - h[:, None] * Y) / np.maximum(1 - h, 1e-12)[:, None]).argmax(1) == y).mean())
    accs = np.array(accs); top = np.flatnonzero(accs >= accs.max() - 1e-12)
    return grid[top[np.argmin(np.abs(np.log10(grid[top])))]]
