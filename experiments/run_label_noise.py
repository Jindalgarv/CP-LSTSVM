"""Experiment 2: calibration under label noise, all 87 datasets, linear features, target 90%.

python experiments/run_label_noise.py [workers] [n_seeds]
Training labels are flipped uniformly at 10/20/30% (test labels clean). The noise rate is given to the corrected
methods. Methods: full (no correction), loo (no correction), loo_se1 (LOO correction, 1 standard error, recommended),
split_se1, split_dkw (Theorem 2 margin, finite-sample guarantee).
"""
import sys
import numpy as np
from common import split, features, run
from cplstsvm import (select_hyperparameters, full_conformal_pvalues, loo_distances, all_label_scores,
                      corrected_pvalues, uniform_noise_matrix, loo_noise_pvalues, split_noise_pvalues, set_metrics,
                      flip_labels, noise_rng)

RATES = (0.1, 0.2, 0.3)


def job(group, name, seed):
    Xtr, Xte, ytr, yte = split(name, seed)
    Xa, Xt = features(Xtr, Xte)
    K, rows = int(ytr.max()) + 1, []
    for rate in RATES:
        yn = flip_labels(ytr, K, rate, noise_rng(name, seed, rate))
        if np.bincount(yn, minlength=K).min() < 4:
            continue
        T = uniform_noise_matrix(K, rate)
        c, eps = select_hyperparameters(Xa, yn, K)
        Dl, m = loo_distances(Xa, yn, K, c, eps)
        P = {"full": full_conformal_pvalues(Xa, yn, Xt, K, c, eps)[0],
             "loo": corrected_pvalues(all_label_scores(Dl), yn, all_label_scores(m.distances(Xt)), K, np.eye(K), "none"),
             "loo_se1": loo_noise_pvalues(Xa, yn, Xt, K, c, eps, T, "se", 1.0),
             "split_se1": split_noise_pvalues(Xa, yn, Xt, K, T, "se", 1.0, seed),
             "split_dkw": split_noise_pvalues(Xa, yn, Xt, K, T, "dkw", seed=seed)}
        rows += [dict(group=group, dataset=name, seed=seed, noise=rate, method=k, alpha=0.1,
                      **set_metrics(p > 0.1, yte)) for k, p in P.items()]
    return rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    run("label_noise", job, seeds, workers)
