"""Shared protocol: stratified 70/30 splits (seeds 0..9), z-scoring on the training part, optional random features,
resumable runs (one CSV per dataset and split under results/<experiment>/parts/)."""
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from cplstsvm import augment, random_fourier_features          # noqa: E402
from cplstsvm.data import load, all_names                       # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def split(name, seed):
    X, y = load(name)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)


def features(Xtr, Xte, kernel="linear"):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    if kernel == "rbf":
        phi = random_fourier_features(A.shape[1])
        A, B = phi(A), phi(B)
    return augment(A), augment(B)


def run(experiment, job, n_seeds=10, workers=2, two_class_only=False, **kw):
    """Call job(group, name, seed, **kw) -> list of dict rows for every dataset and split; skip finished parts."""
    out = RESULTS / experiment / "parts"
    out.mkdir(parents=True, exist_ok=True)
    names = all_names(two_class_only)
    if os.environ.get("ONLY"):
        names = [x for x in names if x[1] in os.environ["ONLY"].split(",")]
    if not names:
        sys.exit("No datasets found. Run scripts/download_data.sh first (the 13 KEEL sets are in data/keel/).")
    jobs = [(g, n, s) for s in range(n_seeds) for g, n in names if not (out / f"{n}__{s}.csv").exists()]
    print(f"{experiment}: {len(names)} datasets x {n_seeds} splits, {len(jobs)} jobs to run", flush=True)

    t0 = time.time()
    tasks = [(job, str(out), g, n, s, kw) for g, n, s in jobs]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            for k, _ in enumerate(p.imap_unordered(_one, tasks), 1):
                if k % 50 == 0:
                    print(f"  {k}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    else:
        for t in tasks:
            _one(t)
    d = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*.csv"))], ignore_index=True)
    d.to_csv(RESULTS / f"{experiment}.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s -> results/{experiment}.csv", flush=True)
    return d


def _one(task):
    job, out, g, n, s, kw = task
    rows = job(g, n, s, **kw)
    f = Path(out) / f"{n}__{s}.csv"
    pd.DataFrame(rows).to_csv(str(f) + ".tmp", index=False)
    os.replace(str(f) + ".tmp", f)
