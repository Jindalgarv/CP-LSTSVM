"""Quickstart: prediction sets with a coverage guarantee on scikit-learn's breast-cancer data.
python examples/quickstart.py
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cplstsvm import CPLSTSVM, set_metrics

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

clf = CPLSTSVM(alpha=0.05).fit(Xtr, ytr)          # c and the ridge term chosen by exact leave-one-out
sets = clf.predict_set(Xte)                        # (n_test, 2) booleans, columns = clf.classes_
pvals = clf.p_values(Xte)                          # label-conditional conformal p-values

print(f"selected c = {clf.c_:g}, ridge eps = {clf.eps_:g}")
print(f"point accuracy        : {100 * (clf.predict(Xte) == yte).mean():.1f}%")
for k, v in set_metrics(sets, yte).items():
    print(f"{k:22s}: {v:.2f}")
print("\nfirst five test points (p-value per class -> set):")
for p, s in zip(pvals[:5], sets[:5]):
    print(np.round(p, 3), "->", [int(c) for c in clf.classes_[s]])
