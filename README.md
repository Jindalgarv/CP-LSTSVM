# CP-LSTSVM: conformal least squares twin support vector machines

CP-LSTSVM turns a least squares twin SVM (LSTSVM) into a classifier that returns a **set of labels** guaranteed to contain
the true label with probability at least 1 − α, **separately for every class**, for any data distribution and any
sample size. An easy test point gets one label. A point between classes gets two or more labels, which signals that
the model is unsure.

The usual way to get such sets with all the training data ("full conformal prediction") needs one retraining per
test point and candidate label. For the twin model this is unnecessary: the planes depend on the data only through
class-wise sums, so adding a point is a **rank-one update**. The full conformal predictor therefore costs about one
model fit, and the same identity gives exact leave-one-out predictions for choosing the hyperparameters.

## Install

```bash
git clone https://github.com/Jindalgarv/CP-LSTSVM.git
cd CP-LSTSVM
pip install -r requirements.txt
python -m pytest -q             # 5 tests: rank-one == refitting, exact LOO, K=2 == Kumar & Gopal LSTSVM, coverage
```

Python 3.9+, CPU only. No compiled code.

## Quick start

```python
from cplstsvm import CPLSTSVM

clf = CPLSTSVM(alpha=0.05)             # 95% coverage per class; c and the ridge term tuned by exact leave-one-out
clf.fit(X_train, y_train)
sets = clf.predict_set(X_test)         # (n_test, n_classes) booleans; columns follow clf.classes_
pvals = clf.p_values(X_test)           # label-conditional conformal p-values
labels = clf.predict(X_test)           # ordinary nearest-plane prediction
```

`python examples/quickstart.py` runs this on scikit-learn's breast-cancer data.
Options: `kernel="rbf"` (random Fourier features), fixed `c` and `eps` (the setting covered exactly by the theorem),
`standardize=False`.

Noisy training labels, when the flip rate is known:

```python
from cplstsvm import augment, select_hyperparameters, loo_noise_pvalues, uniform_noise_matrix
Xa, Xt = augment(Xtr_scaled), augment(Xte_scaled)
c, eps = select_hyperparameters(Xa, y_noisy, K)
p = loo_noise_pvalues(Xa, y_noisy, Xt, K, c, eps, uniform_noise_matrix(K, 0.2), margin="se")
sets = p > alpha
```

## Repository layout

| Path | Contents |
|---|---|
| `cplstsvm/model.py` | Twin model (closed form), exact leave-one-out, hyperparameter selection |
| `cplstsvm/conformal.py` | Exact full conformal p-values by rank-one updates; brute-force reference; split and cross-conformal |
| `cplstsvm/noise.py` | Label-noise calibration: unmixing, leave-one-out and split schemes, margins |
| `cplstsvm/estimator.py` | `CPLSTSVM` estimator |
| `cplstsvm/baselines.py` | LSTSVM, GBLSTSVM (granular-ball LSTSVM), full-conformal ridge |
| `cplstsvm/metrics.py`, `data.py` | Coverage, set size, silent errors, worst-class rate; benchmark loader |
| `experiments/` | The three experiments of the paper and the table script |
| `results/paper/` | Per-dataset results behind the paper's tables |
| `data/keel/` | 13 imbalanced KEEL datasets; UCI data is downloaded by `scripts/download_data.sh` |

## Reproduce the experiments

```bash
bash scripts/download_data.sh                              # UCI-121 collection (about 760 MB)
python experiments/run_conformal_benchmark.py linear 4     # 87 datasets x 10 splits   (~15 min on 4 cores)
python experiments/run_conformal_benchmark.py rbf 4        #                            (~45 min)
python experiments/run_label_noise.py 4                    # 10/20/30% label noise      (~60 min)
python experiments/run_base_models.py 4                    # LSTSVM, GBLSTSVM, CP-LSTSVM on 59 two-class sets (~60 min)
python experiments/make_tables.py                          # tables -> results/tables.md
```

Every run is resumable (one CSV per dataset and split). `ONLY=wine,glass2 python experiments/...` restricts the
datasets. The protocol: stratified 70/30 splits with seeds 0–9, features z-scored with training statistics, label
noise only on training labels. These scripts reproduce the paper's numbers exactly (checked on a sample of datasets
for every method; the only change is the cross-conformal baseline, which now uses the tuned ridge term).

## Main results

87 benchmark datasets (74 UCI, 13 imbalanced KEEL; 2 to 11 classes), 10 random splits each, 95% target.

| Method (linear features) | Coverage | Single-label sets |
|---|---|---|
| **CP-LSTSVM (full conformal)** | 95.5% | 48.5% |
| Twin model, split conformal | 96.3% | 32.4% |
| Twin model, 10-fold cross-conformal | 95.8% | 47.1% |
| Full-conformal ridge classifier | 95.6% | 47.1% |
| Random forest, split conformal | 96.4% | 39.8% |

With random-feature kernels CP-LSTSVM reaches 53.7% single-label sets (split: 37.6%; ridge: 54.4%; cross-conformal:
55.7%). No dataset falls more than two points below the 95% target. The rank-one predictor is 8–35× (linear) and
41–394× (kernel) faster than refitting, with identical p-values.

Against the base models on the 59 two-class datasets (linear, no noise):

| Measure | LSTSVM | GBLSTSVM | CP-LSTSVM 95% |
|---|---|---|---|
| Wrong answers given with no warning | 16.6% | 20.5% | **4.1%** |
| True label kept for the weakest class | 50.8% | 56.2% | **93.8%** |

The point prediction of CP-LSTSVM is a better-tuned LSTSVM (84.4% accuracy against 83.4%); conformal prediction
itself does not change it. Its contribution is the guarantee and the warning, not higher accuracy.

**Limits.** A ridge classifier given the same treatment is about as efficient. A tuned cross-conformal predictor
matches it in efficiency (and beats it with kernel features), but has no exact finite-sample guarantee. Under label
noise the sets widen; the correction needs the noise rate and its leave-one-out form has no finite-sample guarantee.

## Citation

```
G. Jindal, "Conformal least squares twin support vector machines: exact prediction sets with class-conditional
coverage", manuscript, 2026.
```

Datasets: UCI-121 collection of Fernández-Delgado et al. (JMLR 15, 2014) via the RNTK_UCI mirror; KEEL repository.
GBLSTSVM baseline re-implemented from Tanveer, Sharma, Quadir & Sajid, Pattern Recognition 170 (2026) 112021, and
the authors' released code. MIT licence.
