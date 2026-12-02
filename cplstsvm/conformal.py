"""Conformal p-values for the twin model.

full_conformal_pvalues : exact full (transductive) conformal prediction by rank-one updates (Proposition 1).
    Adding (x, y) changes plane k by   z_k - u*f/(c+h)  if y == k,   z_k - u*(1+f)/(1+h)  otherwise,
    with u = S_k^{-1} x~, h = x~'u, f = z_k'x~. So all test points and labels cost about one fit.
full_conformal_naive   : reference version that refits for every (test point, label); used in the tests.
split_conformal_pvalues, cross_conformal_pvalues : the cheaper inductive variants (baselines).

All p-values are label-conditional (Mondrian): p_y(x) = (#{i: y_i = y, s_i >= s(x, y)} + 1) / (n_y + 1),
which gives coverage >= 1 - alpha for every class (Theorem 1). Marginal p-values are returned too.
"""
import numpy as np
from .model import TwinLS, scores

TIE_TOL = 1e-9


def _lower(st):
    """Comparison threshold with a tiny relative tolerance. Repeated feature vectors give scores that are equal in
    exact arithmetic but differ by rounding; treating them as ties can only raise a p-value (validity is kept)."""
    return st - TIE_TOL * (1.0 + np.abs(st))


def full_conformal_pvalues(Xa, y, Xt, K, c, eps, mem=2.5e8):
    """Exact transductive conformal p-values. Xa (n, D) and Xt (m, D) are augmented features.
    Returns (p_label_conditional, p_marginal), each (m, K)."""
    m = TwinLS(Xa, y, K, c, eps)
    n = len(y)
    mt = len(Xt)
    F = Xa @ m.Z.T
    rows = [np.flatnonzero(y == g) for g in range(K)]
    p_lc, p_m = np.empty((mt, K)), np.empty((mt, K))
    chunk = max(8, int(mem / (8.0 * n * 2 * K)))
    for a0 in range(0, mt, chunk):
        X = Xt[a0:a0 + chunk]
        mc = len(X)
        Dtr = np.empty((2, K, n, mc))            # [0] plane updated with its own label, [1] with another label
        Dte = np.empty((2, K, mc))
        for k in range(K):
            U = m.Sinv[k] @ X.T
            h = np.einsum("ji,ij->i", U, X)
            ft = X @ m.Z[k]
            G = Xa @ U
            for v, coef in ((0, ft / (c + h)), (1, (1.0 + ft) / (1.0 + h))):
                W = m.Z[k, :-1][:, None] - U[:-1] * coef
                nrm = np.maximum(np.linalg.norm(W, axis=0), 1e-300)
                Dtr[v, k] = np.abs(F[:, k][:, None] - G * coef) / nrm
                Dte[v, k] = np.abs(ft - h * coef) / nrm
        for lab in range(K):
            st = Dte[0, lab] - np.delete(Dte[1], lab, axis=0).min(0)        # test score with tentative label
            total = np.zeros(mc)
            for g in range(K):
                r = rows[g]
                if len(r) == 0:
                    continue
                if g == lab:
                    own = Dtr[0, lab][r]
                    oth = np.delete(Dtr[1][:, r], lab, axis=0).min(0)
                else:
                    own = Dtr[1, g][r]
                    oth = Dtr[0, lab][r]
                    if K > 2:
                        idx = [k for k in range(K) if k not in (g, lab)]
                        oth = np.minimum(oth, Dtr[1][idx][:, r].min(0))
                cnt = ((own - oth) >= _lower(st)[None, :]).sum(0)
                total += cnt
                if g == lab:
                    p_lc[a0:a0 + mc, lab] = (cnt + 1.0) / (len(r) + 1.0)
            p_m[a0:a0 + mc, lab] = (total + 1.0) / (n + 1.0)
    return p_lc, p_m


def full_conformal_naive(Xa, y, Xt, K, c, eps):
    """Same p-values by brute-force refitting (for tests and timing)."""
    n, mt = len(y), len(Xt)
    p_lc, p_m = np.empty((mt, K)), np.empty((mt, K))
    for j in range(mt):
        Xj = np.vstack([Xa, Xt[j]])
        for lab in range(K):
            yj = np.append(y, lab)
            s = scores(TwinLS(Xj, yj, K, c, eps).distances(Xj), yj)
            p_m[j, lab] = ((s[:n] >= _lower(s[n])).sum() + 1.0) / (n + 1.0)
            sl = s[:n][y == lab]
            p_lc[j, lab] = ((sl >= _lower(s[n])).sum() + 1.0) / (len(sl) + 1.0)
    return p_lc, p_m


def inductive_pvalues(cal_scores, cal_y, test_dist, K):
    """p-values from a calibration set: cal_scores (n_cal,), cal_y (n_cal,), test distances (m, K)."""
    mt = len(test_dist)
    p_lc, p_m = np.empty((mt, K)), np.empty((mt, K))
    for lab in range(K):
        st = scores(test_dist, np.full(mt, lab))
        p_m[:, lab] = ((cal_scores[None, :] >= _lower(st)[:, None]).sum(1) + 1.0) / (len(cal_scores) + 1.0)
        sl = cal_scores[cal_y == lab]
        p_lc[:, lab] = ((sl[None, :] >= _lower(st)[:, None]).sum(1) + 1.0) / (len(sl) + 1.0)
    return p_lc, p_m


def split_conformal_pvalues(Xa, y, Xt, K, seed=0, select=None):
    """Split conformal with the same model: 2/3 proper training (tuned there), 1/3 calibration."""
    from sklearn.model_selection import train_test_split
    from .model import select_hyperparameters
    tr, ca = train_test_split(np.arange(len(y)), test_size=1 / 3, stratify=y, random_state=seed)
    c, eps = (select or select_hyperparameters)(Xa[tr], y[tr], K)
    m = TwinLS(Xa[tr], y[tr], K, c, eps)
    return inductive_pvalues(scores(m.distances(Xa[ca]), y[ca]), y[ca], m.distances(Xt), K)


def cross_conformal_pvalues(Xa, y, Xt, K, c, eps, seed=0, folds=10):
    """Cross-conformal prediction (Vovk 2015) with the same model and fixed (c, eps)."""
    from sklearn.model_selection import StratifiedKFold
    mt, n = len(Xt), len(y)
    c_lc, c_m = np.zeros((mt, K)), np.zeros((mt, K))
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y):
        m = TwinLS(Xa[tr], y[tr], K, c, eps)
        sv, Dt = scores(m.distances(Xa[va]), y[va]), m.distances(Xt)
        for lab in range(K):
            st = _lower(scores(Dt, np.full(mt, lab)))
            c_m[:, lab] += (sv[None, :] >= st[:, None]).sum(1)
            c_lc[:, lab] += (sv[None, y[va] == lab] >= st[:, None]).sum(1)
    ny = np.bincount(y, minlength=K)
    return (c_lc + 1.0) / (ny + 1.0), (c_m + 1.0) / (n + 1.0)


def prediction_sets(p, alpha):
    """Boolean (m, K) matrix: label k is in the set of point j iff p[j, k] > alpha."""
    return p > alpha
