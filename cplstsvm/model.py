"""The least squares twin model behind CP-LSTSVM.

K classes, one plane per class (K = 2 is the LSTSVM of Kumar & Gopal with c1 = c2 = c, plus a ridge term).
With x~ = [x, 1], plane k minimises

    (1/c) * sum_{y_i = k} (z'x~_i)^2  +  sum_{y_i != k} (z'x~_i + 1)^2  +  eps * ||z||^2

whose solution is  S_k = sum_{y_i != k} x~x~' + (1/c) sum_{y_i = k} x~x~' + eps*I,   z_k = -S_k^{-1} sum_{y_i != k} x~_i.
A point gets the label of the nearest plane: d_k(x) = |z_k'x~| / ||w_k||.

Because S_k and the right-hand side are sums over examples, removing one example is a rank-one update
(Sherman-Morrison). That gives exact leave-one-out predictions at the cost of one fit, used here to choose (c, eps).
"""
import numpy as np

C_GRID = 10.0 ** np.arange(-3, 3)                                   # c in 1e-3 .. 1e2
DELTA_GRID = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)      # ridge eps = delta * n


def augment(X):
    """Append the bias column: x -> [x, 1]."""
    X = np.asarray(X, float)
    return np.hstack([X, np.ones((len(X), 1))])


class TwinLS:
    """Closed-form K-plane least squares twin model on augmented features Xa (n, D) and labels y in 0..K-1."""

    def __init__(self, Xa, y, K, c=1.0, eps=1e-4):
        self.K, self.c, self.eps = K, c, eps
        D = Xa.shape[1]
        T, s = Xa.T @ Xa, Xa.sum(0)
        self.Sinv = np.empty((K, D, D))
        self.Z = np.empty((K, D))
        for k in range(K):
            Xk = Xa[y == k]
            Mk = Xk.T @ Xk
            self.Sinv[k] = np.linalg.inv((T - Mk) + Mk / c + eps * np.eye(D))
            self.Z[k] = -self.Sinv[k] @ (s - Xk.sum(0))
        self.wnorm = np.maximum(np.linalg.norm(self.Z[:, :-1], axis=1), 1e-300)

    def distances(self, Xa):
        """(m, K) normalised distances of each point to each plane."""
        return np.abs(Xa @ self.Z.T) / self.wnorm

    def predict(self, Xa):
        return self.distances(Xa).argmin(1)


def scores(Dm, y):
    """Nonconformity s(x, y) = d_y(x) - min_{k != y} d_k(x) for distance matrix Dm (n, K) and labels y (n,)."""
    n = len(y)
    own = Dm[np.arange(n), y]
    other = Dm.copy()
    other[np.arange(n), y] = np.inf
    return own - other.min(1)


def all_label_scores(Dm):
    """S[i, k] = s(x_i, k) for every label k."""
    o = np.sort(Dm, axis=1)
    other = np.where(Dm == o[:, :1], o[:, 1:2], o[:, :1])
    return Dm - other


def loo_distances(Xa, y, K, c, eps):
    """Exact leave-one-out distances of every training point to every plane (Proposition 2), O(K n D^2)."""
    m = TwinLS(Xa, y, K, c, eps)
    n = len(y)
    Dl = np.empty((n, K))
    for k in range(K):
        U = Xa @ m.Sinv[k]                                   # rows u_i' = (S_k^{-1} x~_i)'
        h = np.einsum("ij,ij->i", U, Xa)                     # leverage x~_i' S_k^{-1} x~_i
        f = Xa @ m.Z[k]
        own = y == k
        w = np.where(own, 1.0 / c, 1.0)                      # weight of example i in plane k
        r = np.where(own, f, 1.0 + f)                        # its residual
        a = w * r / np.maximum(1.0 - w * h, 1e-12)
        wk = m.Z[k, :-1]
        n2 = wk @ wk + 2 * a * (U[:, :-1] @ wk) + a * a * np.einsum("ij,ij->i", U[:, :-1], U[:, :-1])
        Dl[:, k] = np.abs(f + h * a) / np.sqrt(np.maximum(n2, 1e-300))
    return Dl, m


def select_hyperparameters(Xa, y, K, c_grid=C_GRID, delta_grid=DELTA_GRID):
    """(c, eps) maximising exact leave-one-out accuracy; eps = delta * n.
    Ties go to the larger delta (more regularisation), then to the c closest to 1."""
    n = len(y)
    best = (-1.0, 1.0, 1e-3 * n)
    for delta in sorted(delta_grid, reverse=True):
        eps = delta * n
        accs = np.array([(loo_distances(Xa, y, K, c, eps)[0].argmin(1) == y).mean() for c in c_grid])
        top = np.flatnonzero(accs >= accs.max() - 1e-12)
        c = c_grid[top[np.argmin(np.abs(np.log10(np.asarray(c_grid)[top])))]]
        if accs.max() > best[0] + 1e-12:
            best = (accs.max(), c, eps)
    return best[1], best[2]
