"""Shared constants for the BBO project.

Hyperparameters live here so the modules can be re-tuned in one place. Default
values match the weekly-round protocol; override per-call when experimenting.
"""

from __future__ import annotations

# Reproducibility
DEFAULT_SEEDS: tuple[int, ...] = (42, 123)

# Gaussian Process
GP_N_RESTARTS: int = 20
GP_ALPHA: float = 1e-6
GP_KERNEL_BOUNDS: tuple[float, float] = (1e-3, 1e3)

# Acquisition functions
UCB_BETA: float = 2.0
PI_EI_XI: float = 0.01

# Candidate sampling
N_CANDIDATES: int = 200_000

# SVM region classifier
SVM_THRESHOLD_PERCENTILE: int = 60
SVM_C: float = 1.0

# Random Forest
RF_N_ESTIMATORS: int = 200
RF_PERMUTATION_REPEATS: int = 20

# Gradient Boosting
GB_N_ESTIMATORS: int = 200
GB_LEARNING_RATE: float = 0.1
GB_MAX_DEPTH: int = 3

# Neural network (small MLP for the gradient diagnostic only)
NN_HIDDEN: tuple[int, int] = (16, 8)
NN_MAX_EPOCHS: int = 200
NN_PATIENCE: int = 20
NN_VAL_SPLIT: float = 0.2
NN_GRAD_PERTURB_EPS: float = 0.05
NN_GRAD_PERTURB_N: int = 10
NN_FEASIBILITY_CV_R2: float = 0.30
NN_FEASIBILITY_MAX_ANGLE_DEG: float = 30.0
