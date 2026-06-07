"""Gaussian Process surrogate + UCB / PI / EI acquisition functions.

The GP is the primary per-function recommender for the BBO loop. The three
acquisitions are run together so disagreement between them acts as a
stability filter: when UCB, PI, and EI converge on the same neighborhood,
the recommendation is treated as high-confidence; when they diverge, manual
override applies.

Public functions:
    fit_gp(X, y, seed)              -> trained GaussianProcessRegressor
    acquisitions(gpr, X_cand, y_best)
                                    -> {"UCB": {...}, "PI": {...}, "EI": {...}}
    kernel_length_scales(gpr)       -> list[float]
    length_scale_drift(curr, prior) -> {"per_dim": [...], ...}
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

from .config import GP_ALPHA, GP_KERNEL_BOUNDS, GP_N_RESTARTS, PI_EI_XI, UCB_BETA


def fit_gp(X: np.ndarray, y: np.ndarray, seed: int) -> GaussianProcessRegressor:
    """Fit a GP with an RBF kernel and ARD-style per-dimension length-scales.

    `normalize_y=True` matters for functions whose outputs span several orders
    of magnitude (notably F5, ~0 to ~2500). `n_restarts_optimizer=20` reduces
    the chance of landing in a local optimum during marginal-likelihood
    maximization.
    """
    d = X.shape[1]
    kernel = ConstantKernel(1.0, GP_KERNEL_BOUNDS) * RBF(
        length_scale=np.ones(d),
        length_scale_bounds=GP_KERNEL_BOUNDS,
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=GP_N_RESTARTS,
        alpha=GP_ALPHA,
        normalize_y=True,
        random_state=seed,
    )
    gpr.fit(X, y)
    return gpr


def acquisitions(
    gpr: GaussianProcessRegressor,
    X_cand: np.ndarray,
    y_best: float,
) -> dict[str, dict]:
    """Compute UCB, PI, and EI scores at every candidate; return the argmax of each.

    `UCB(x) = mu(x) + beta * sigma(x)`              (exploration-leaning)
    `PI(x)  = Phi((mu(x) - y_best - xi) / sigma(x))`  (exploitation-leaning)
    `EI(x)  = (mu - y_best - xi) * Phi(z) + sigma * phi(z)`  (textbook default)

    Returns one record per acquisition with `x`, `value`, `mu`, `sigma`.
    """
    mu, sigma = gpr.predict(X_cand, return_std=True)
    sigma_safe = np.where(sigma > 1e-12, sigma, 1e-12)

    ucb = mu + UCB_BETA * sigma
    z_pi = (mu - y_best - PI_EI_XI) / sigma_safe
    pi = norm.cdf(z_pi)
    ei = (mu - y_best - PI_EI_XI) * norm.cdf(z_pi) + sigma * norm.pdf(z_pi)

    near_zero_sigma = sigma < 1e-12
    pi = np.where(near_zero_sigma, 0.0, pi)
    ei = np.where(near_zero_sigma, 0.0, ei)

    out = {}
    for label, scores in [("UCB", ucb), ("PI", pi), ("EI", ei)]:
        idx = int(np.argmax(scores))
        out[label] = {
            "x": X_cand[idx].round(6).tolist(),
            "value": float(scores[idx]),
            "mu": float(mu[idx]),
            "sigma": float(sigma[idx]),
        }
    return out


def kernel_length_scales(gpr: GaussianProcessRegressor) -> list[float]:
    """Extract the per-dimension RBF length-scales from a fitted GP.

    Smaller length-scales => the GP is more sensitive to that dimension. Used
    for the drift-audit checkpoint between rounds.
    """
    rbf = gpr.kernel_.k2  # k1 = ConstantKernel, k2 = RBF
    ls = np.atleast_1d(rbf.length_scale)
    return ls.tolist()


def length_scale_drift(
    current: list[float],
    prior: list[float] | None,
) -> dict:
    """Compare current length-scales against a prior round's.

    Returns per-dimension ratio + percent change with two flags:
    - `flag_2x`: ratio outside [0.5, 2.0]
    - `flag_50pct`: percent change outside +/- 50%

    A single dimension flagged is informative; multiple flagged across multiple
    functions in the same round suggests the surrogate is still settling.
    """
    if prior is None:
        return {"available": False}
    out = []
    for i, (p, c) in enumerate(zip(prior, current)):
        if p is None:
            out.append({"dim": i + 1, "prior": None, "current": round(c, 4), "ratio": None})
            continue
        ratio = c / p if p != 0 else float("inf")
        pct = (c - p) / p if p != 0 else float("inf")
        out.append({
            "dim": i + 1,
            "prior": p,
            "current": round(c, 4),
            "ratio": round(ratio, 3),
            "pct_change": round(pct, 3),
            "flag_2x": abs(ratio) > 2 or abs(ratio) < 0.5,
            "flag_50pct": abs(pct) > 0.5,
        })
    return {"available": True, "per_dim": out}
