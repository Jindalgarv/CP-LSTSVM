"""CPLSTSVM: a scikit-learn style estimator around the exact full conformal twin model."""
import numpy as np
from .model import augment, TwinLS, select_hyperparameters
from .conformal import full_conformal_pvalues, prediction_sets


def random_fourier_features(n_features, n_components=150, seed=12345):
    """Gaussian-kernel map with squared bandwidth d. Fixed seed, no labels: it is the same map for every example."""
    W = np.random.default_rng(seed).normal(size=(n_features, n_components)) / np.sqrt(n_features)

    def phi(X):
        P = X @ W
        return np.hstack([np.cos(P), np.sin(P)]) / np.sqrt(n_components)
    return phi


class CPLSTSVM:
    """Conformal least squares twin SVM.

    Parameters
    ----------
    alpha : float, default 0.1
        Miscoverage level. Prediction sets contain the true label with probability >= 1 - alpha for every class.
    c, eps : float or None
        Twin-model parameters. None (default) selects them by exact leave-one-out accuracy on the training data.
        Fixing both in advance gives the setting covered exactly by Theorem 1.
    kernel : "linear" or "rbf"
        "rbf" uses 150 random Fourier frequencies (301 features with the bias).
    standardize : bool, default True
        z-score features with training statistics.
    """

    def __init__(self, alpha=0.1, c=None, eps=None, kernel="linear", n_components=150, standardize=True):
        self.alpha, self.c, self.eps = alpha, c, eps
        self.kernel, self.n_components, self.standardize = kernel, n_components, standardize

    def _transform(self, X):
        X = np.asarray(X, float)
        if self.standardize:
            X = (X - self.mu_) / self.sd_
        if self.kernel == "rbf":
            X = self.phi_(X)
        return augment(X)

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        self.K_ = len(self.classes_)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ < 1e-12] = 1.0
        if self.kernel == "rbf":
            self.phi_ = random_fourier_features(X.shape[1], self.n_components)
        self.Xa_, self.y_ = self._transform(X), yi
        if self.c is None or self.eps is None:
            self.c_, self.eps_ = select_hyperparameters(self.Xa_, yi, self.K_)
        else:
            self.c_, self.eps_ = self.c, self.eps
        self.model_ = TwinLS(self.Xa_, yi, self.K_, self.c_, self.eps_)
        return self

    def p_values(self, X, marginal=False):
        """(m, K) conformal p-values; label-conditional by default."""
        p_lc, p_m = full_conformal_pvalues(self.Xa_, self.y_, self._transform(X), self.K_, self.c_, self.eps_)
        return p_m if marginal else p_lc

    def predict_set(self, X, alpha=None):
        """(m, K) boolean matrix; column order is self.classes_."""
        return prediction_sets(self.p_values(X), self.alpha if alpha is None else alpha)

    def predict(self, X):
        """Point prediction: the nearest plane (unchanged by conformal prediction)."""
        return self.classes_[self.model_.predict(self._transform(X))]
