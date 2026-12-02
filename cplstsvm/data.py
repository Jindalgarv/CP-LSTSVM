"""Benchmark datasets.

'uci'  : every dataset of the UCI-121 collection (Fernandez-Delgado et al. 2014; mirror github.com/SinaAlemohammad/RNTK_UCI)
         with 100 <= n <= 8200, at most 11 classes, at least 30 points in the smallest class and at most 170 features
         (statlog-image dropped: same data as image-segmentation). 74 datasets. Run scripts/download_data.sh first.
'keel' : 13 imbalanced binary KEEL datasets, shipped in data/keel/ (label in the last column).
Labels are returned as integers 0..K-1.
"""
import glob
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CP_DATA", Path(__file__).resolve().parent.parent / "data"))
UCI = ROOT / "uci121"
KEEL = ROOT / "keel"


def _uci_raw(name):
    p = UCI / name
    f = p / f"{name}_R.dat"
    files = [f] if f.exists() else sorted(glob.glob(str(p / f"{name}_*_R.dat")))
    a = pd.concat([pd.read_csv(x, sep="\t", index_col=0) for x in files]).values.astype(float)
    return a[:, :-1], a[:, -1].astype(int)


def uci_names():
    if not UCI.exists():
        return []
    out = []
    for d in sorted(os.listdir(UCI)):
        if not (UCI / d).is_dir() or d in ("statlog-image", "molec-biol-protein-second"):
            continue
        try:
            X, y = _uci_raw(d)
        except Exception:
            continue
        cnt = np.bincount(y)
        cnt = cnt[cnt > 0]
        if 100 <= len(y) <= 8200 and len(cnt) <= 11 and cnt.min() >= 30 and X.shape[1] <= 170:
            out.append(d)
    return out


def keel_names():
    return sorted(p.stem for p in KEEL.glob("*.txt"))


def all_names(two_class_only=False):
    names = [("uci", n) for n in uci_names()] + [("keel", n) for n in keel_names()]
    if two_class_only:
        names = [(g, n) for g, n in names if len(np.unique(load(n)[1])) == 2]
    return names


def load(name):
    """X (n, d) float, y (n,) int in 0..K-1."""
    keel = KEEL / f"{name.replace(' ', '_')}.txt"          # 'vehicle 1' is stored as vehicle_1.txt
    if keel.exists():
        a = np.loadtxt(keel)
        X, y = a[:, :-1], (a[:, -1] > 0).astype(int)
    else:
        X, y = _uci_raw(name)
    return X.astype(float), np.unique(y, return_inverse=True)[1]
