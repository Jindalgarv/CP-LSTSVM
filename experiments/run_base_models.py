"""Experiment 3: CP-LSTSVM against the base models LSTSVM and GBLSTSVM on the 59 two-class datasets.

python experiments/run_base_models.py [workers] [n_seeds]
Noise 0, 5, 10, 15, 20%: that fraction of each class's training labels is flipped; test labels are clean.
Rows: LSTSVM, GBLSTSVM and the CP-LSTSVM point prediction (accuracy), CP-LSTSVM sets at 95% and 90%.
Common measures: silent error rate (single wrong label, no warning) and worst-class rate.
"""
import sys
import numpy as np
from common import split, features, run
from cplstsvm import TwinLS, select_hyperparameters, full_conformal_pvalues, set_metrics, point_metrics, flip_labels, noise_rng
from cplstsvm.baselines import fit_predict_lstsvm_gblstsvm

RATES = (0.0, 0.05, 0.10, 0.15, 0.20)


def job(group, name, seed):
    Xtr, Xte, ytr, yte = split(name, seed)
    Xa, Xt = features(Xtr, Xte)
    rows = []
    for rate in RATES:
        yn = flip_labels(ytr, 2, rate, noise_rng(name, seed, rate)) if rate > 0 else ytr.copy()
        if np.bincount(yn, minlength=2).min() < 6:
            continue
        base = dict(group=group, dataset=name, seed=seed, noise=rate)
        pm, tm = np.where(yn == 1, 1.0, -1.0), np.where(yte == 1, 1.0, -1.0)
        pred_ls, pred_gb = fit_predict_lstsvm_gblstsvm(Xa[:, :-1], pm, Xt[:, :-1], seed)
        rows.append(dict(base, method="LSTSVM", **point_metrics((pred_ls > 0).astype(int), yte)))
        rows.append(dict(base, method="GBLSTSVM", **point_metrics((pred_gb > 0).astype(int), yte)))
        c, eps = select_hyperparameters(Xa, yn, 2)
        rows.append(dict(base, method="CP-LSTSVM (point)", **point_metrics(TwinLS(Xa, yn, 2, c, eps).predict(Xt), yte)))
        P = full_conformal_pvalues(Xa, yn, Xt, 2, c, eps)[0]
        for a in (0.05, 0.10):
            r = set_metrics(P > a, yte)
            rows.append(dict(base, method=f"CP-LSTSVM {int(100 * (1 - a))}%", accuracy=r["coverage"],
                             worst_class_accuracy=r["worst_class_coverage"], **r))
    return rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    run("base_models", job, seeds, workers, two_class_only=True)
