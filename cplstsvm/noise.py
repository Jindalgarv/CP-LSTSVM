"""Calibration under label noise (Section 5 of the paper).

If training labels are flipped, the calibration group "observed as class k" contains points of other classes. They
look strange for label k, inflate the upper tail of the scores and make the sets too large. With label-dependent noise
T[l, g] = P(observed = g | true = l), the survival functions of the observed groups mix those of the true classes:
G(t) = W A(t), W[g, l] = P(true = l | observed = g)  (Proposition 3). Unmixing gives A_k = (W^-1 G)_k, which is what the
clean-label p-value estimates.

Two schemes are provided:
  loo   : scores of training points under their exact leave-one-out planes (recommended; no finite-sample guarantee)
  split : scores on a held-out calibration part (Theorem 2 gives a finite-sample guarantee with margin="dkw")
Margins: "none", "se" (zeta standard errors of the unmixed estimate; default zeta = 1), "dkw" (Theorem 2).
The noise model must be supplied: from data alone, class overlap and label noise cannot be told apart.
"""
import numpy as np
from .model import TwinLS, all_label_scores, loo_distances
from .conformal import _lower


def uniform_noise_matrix(K, rate):
    """Each label flipped with probability `rate`, uniformly to the other classes."""
    T = np.full((K, K), rate / (K - 1))
    np.fill_diagonal(T, 1.0 - rate)
    return T


def flip_labels(y, K, rate, rng):
    """Uniform label noise: round(rate * n_k) labels of every class k move to a random other class."""
    y2 = y.copy()
    for k in range(K):
        idx = np.flatnonzero(y == k)
        m = int(round((1.0 - (1.0 - rate)) * len(idx)))      # written as in the paper's runs (same rounding)
        if m:
            pick = rng.choice(idx, m, replace=False)
            y2[pick] = (k + rng.integers(1, K, m)) % K
    return y2


def noise_rng(name, seed, rate):
    """Random generator for the label flips of one (dataset, split, rate); same draws as in the paper."""
    import zlib
    return np.random.default_rng(zlib.crc32(f"{name}|{seed}|uniform|{rate}".encode()))


def reverse_matrix(T, y_obs, K):
    """W[g, l] = P(true = l | observed = g) from T and the observed class frequencies."""
    pt = np.bincount(y_obs, minlength=K) / len(y_obs)
    pi = np.clip(np.linalg.solve(T.T, pt), 1e-6, None)
    pi /= pi.sum()
    W = (T * pi[:, None]).T / np.maximum(pt, 1e-12)[:, None]
    return W / W.sum(1, keepdims=True)


def _survival(cal_scores, cal_y, K, lab, thr):
    """G[g, j] = fraction of calibration points observed as g whose score for label `lab` is >= thr[j]."""
    G, ny = np.zeros((K, len(thr))), np.zeros(K)
    for g in range(K):
        v = np.sort(cal_scores[cal_y == g, lab])
        ny[g] = len(v)
        if len(v):
            G[g] = (len(v) - np.searchsorted(v, thr, side="left")) / len(v)
    return G, ny


def corrected_pvalues(cal_scores, cal_y, test_scores, K, T, margin="se", zeta=1.0):
    """Noise-adaptive label-conditional p-values.
    cal_scores (n, K) and test_scores (m, K) hold s(x, k) for every label k; cal_y are the observed labels."""
    Wi = np.linalg.inv(reverse_matrix(T, cal_y, K))
    out = np.empty((len(test_scores), K))
    for lab in range(K):
        G, ny = _survival(cal_scores, cal_y, K, lab, _lower(test_scores[:, lab]))
        A = Wi[lab] @ G
        n1 = np.maximum(ny, 1.0)
        if margin == "dkw":       # Theorem 2: clip first, then add the margin
            A = np.minimum(np.clip(A, 0, 1) + np.abs(Wi[lab]) @ np.sqrt(np.pi / (8 * n1)), 1.0)
        else:
            if margin == "se":
                Gs = (G * ny[:, None] + 1.0) / (ny[:, None] + 2.0)
                A = A + zeta * np.sqrt(((Wi[lab] ** 2)[:, None] * Gs * (1 - Gs) / n1[:, None]).sum(0))
            A = np.clip(A, 0, 1)
        out[:, lab] = (ny[lab] * A + 1.0) / (ny[lab] + 1.0)
    return out


def loo_noise_pvalues(Xa, y_obs, Xt, K, c, eps, T, margin="se", zeta=1.0):
    """Leave-one-out scheme: calibration scores from exact LOO planes, test scores from the planes fitted on all data."""
    Dl, m = loo_distances(Xa, y_obs, K, c, eps)
    return corrected_pvalues(all_label_scores(Dl), y_obs, all_label_scores(m.distances(Xt)), K, T, margin, zeta)


def split_noise_pvalues(Xa, y_obs, Xt, K, T, margin="se", zeta=1.0, seed=0, select=None):
    """Split scheme: planes from 2/3 of the data, calibration on the remaining 1/3."""
    from sklearn.model_selection import train_test_split
    from .model import select_hyperparameters
    tr, ca = train_test_split(np.arange(len(y_obs)), test_size=1 / 3, stratify=y_obs, random_state=seed)
    c, eps = (select or select_hyperparameters)(Xa[tr], y_obs[tr], K)
    m = TwinLS(Xa[tr], y_obs[tr], K, c, eps)
    return corrected_pvalues(all_label_scores(m.distances(Xa[ca])), y_obs[ca],
                             all_label_scores(m.distances(Xt)), K, T, margin, zeta)
