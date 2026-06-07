"""Shared helpers for the BBO modules: candidate sampling.

Inputs are already in [0, 1]^d for every function in this project, so no
input scaling is needed (and would distort the RBF kernel's length-scale
interpretation).
"""

from __future__ import annotations

import numpy as np

from .config import N_CANDIDATES


def sample_candidates(d: int, seed: int, n: int = N_CANDIDATES) -> np.ndarray:
    """Draw `n` uniform random candidates in `[0, 1]^d`.

    A reproducible offset (`seed + 1000`) is added so that the candidate pool
    is not identical to whatever generator the caller used to seed model fits.
    """
    rng = np.random.default_rng(seed + 1000)
    return rng.random((n, d))
