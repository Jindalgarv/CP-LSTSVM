"""Experiment 1: CP-LSTSVM against other conformal predictors, clean labels, all 87 datasets.

python experiments/run_conformal_benchmark.py [linear|rbf] [workers] [n_seeds]
Methods (label-conditional p-values): full (CP-LSTSVM, tuned), full_fixed (c=1, delta=1e-3), split, cross10,
ridge_full (full-conformal ridge), and for linear features split conformal logistic regression and random forest.
"""
import sys
import numpy as np
from common import split, features, run
from cplstsvm import (TwinLS, select_hyperparameters, full_conformal_pvalues, split_conformal_pvalues,
                      cross_conformal_pvalues, set_metrics)
from cplstsvm.baselines import ridge_full_conformal, ridge_select_lambda

ALPHAS = (0.05, 0.10, 0.20)


def sklearn_split(model, Xs, y, Xts, K, seed):
    """Split conformal with any probabilistic classifier, score 1 - p_y(x)."""
    from sklearn.model_selection import train_test_split
    tr, ca = train_test_split(np.arange(len(y)), test_size=1 / 3, stratify=y, random_state=seed)
    model.fit(Xs[tr], y[tr])
    P = np.zeros((len(ca), K)); Pt = np.zeros((len(Xts), K))
    P[:, model.classes_] = model.predict_proba(Xs[ca]); Pt[:, model.classes_] = model.predict_proba(Xts)
    sc, yc = 1 - P[np.arange(len(ca)), y[ca]], y[ca]
    p = np.empty((len(Xts), K))
    for lab in range(K):
        st = 1 - Pt[:, lab]
        sl = sc[yc == lab]
        p[:, lab] = ((sl[None, :] >= st[:, None] - 1e-9 * (1 + np.abs(st[:, None]))).sum(1) + 1.0) / (len(sl) + 1.0)
    return p


def job(group, name, seed, kernel):
    Xtr, Xte, ytr, yte = split(name, seed)
    Xa, Xt = features(Xtr, Xte, kernel)
    K, n = int(ytr.max()) + 1, len(ytr)
    c, eps = select_hyperparameters(Xa, ytr, K)
    P = {"full": full_conformal_pvalues(Xa, ytr, Xt, K, c, eps)[0],
         "full_fixed": full_conformal_pvalues(Xa, ytr, Xt, K, 1.0, 1e-3 * n)[0],
         "split": split_conformal_pvalues(Xa, ytr, Xt, K, seed)[0],
         "ridge_full": ridge_full_conformal(Xa, ytr, Xt, K, ridge_select_lambda(Xa, ytr, K))}
    if np.bincount(ytr).min() >= 10:
        P["cross10"] = cross_conformal_pvalues(Xa, ytr, Xt, K, c, eps, seed)[0]
    if kernel == "linear":
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        P["logreg_split"] = sklearn_split(LogisticRegression(max_iter=2000), Xa[:, :-1], ytr, Xt[:, :-1], K, seed)
        P["rf_split"] = sklearn_split(RandomForestClassifier(200, random_state=seed), Xa[:, :-1], ytr, Xt[:, :-1], K, seed)
    acc = 100 * (TwinLS(Xa, ytr, K, c, eps).predict(Xt) == yte).mean()
    return [dict(group=group, dataset=name, seed=seed, K=K, n_train=n, method=m, alpha=a, accuracy_point=acc,
                 **set_metrics(p > a, yte)) for m, p in P.items() for a in ALPHAS]


if __name__ == "__main__":
    kernel = sys.argv[1] if len(sys.argv) > 1 else "linear"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    run(f"conformal_{kernel}", job, seeds, workers, kernel=kernel)
