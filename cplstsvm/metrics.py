"""Evaluation measures for prediction sets and point predictions."""
import numpy as np


def set_metrics(S, y):
    """S: (m, K) boolean prediction sets, y: true labels 0..K-1."""
    m = len(y)
    size = S.sum(1)
    cov = S[np.arange(m), y]
    single = size == 1
    lab = S.argmax(1)
    per_class = [cov[y == k].mean() for k in np.unique(y)]
    return {
        "coverage": 100 * cov.mean(),
        "worst_class_coverage": 100 * min(per_class),
        "single_label_rate": 100 * single.mean(),
        "avg_set_size": size.mean(),
        "empty_rate": 100 * (size == 0).mean(),
        "silent_error_rate": 100 * (single & (lab != y)).mean(),     # one label given, and it is wrong
        "accuracy_when_single": 100 * (lab[single] == y[single]).mean() if single.any() else np.nan,
    }


def point_metrics(pred, y):
    """A point classifier always answers, so its silent error rate is 100 - accuracy."""
    per_class = [(pred[y == k] == k).mean() for k in np.unique(y)]
    acc = 100 * (pred == y).mean()
    return {"accuracy": acc, "worst_class_accuracy": 100 * min(per_class), "silent_error_rate": 100 - acc}
