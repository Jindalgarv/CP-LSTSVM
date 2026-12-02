"""CP-LSTSVM: exact conformal prediction for least squares twin support vector machines."""
from .estimator import CPLSTSVM, random_fourier_features
from .model import TwinLS, augment, select_hyperparameters, loo_distances, scores, all_label_scores
from .conformal import (full_conformal_pvalues, full_conformal_naive, split_conformal_pvalues,
                        cross_conformal_pvalues, inductive_pvalues, prediction_sets)
from .noise import uniform_noise_matrix, flip_labels, noise_rng, loo_noise_pvalues, split_noise_pvalues, corrected_pvalues
from .metrics import set_metrics, point_metrics

__version__ = "1.0.0"
