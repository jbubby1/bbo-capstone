"""Small Keras MLP for the gradient-direction diagnostic.

This module is intentionally narrow: a 16-8-1 MLP trained with early stopping,
plus a TensorFlow `GradientTape` extraction of the input gradient at the
current best observation. The NN is NOT a query recommender at the data scale
this project operates at (~14 to ~44 observations per function in 2-8 dims);
it serves as a backprop-gradient demonstration only, with explicit feasibility
checks on CV R^2 and gradient stability under perturbation.

Public functions:
    train_nn(X, y, seed)            -> dict with CV R^2, full-fit gradient,
                                       gradient stability summary
    gradient_at(model, x)           -> np.ndarray of shape (d,)
    gradient_stability(model, x, eps, n_perturb, seed)
                                    -> dict with max_angle_deg, stable bool

TensorFlow is imported lazily so other modules in this package can be used
without a TF install.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.model_selection import KFold

from .config import (
    NN_FEASIBILITY_CV_R2,
    NN_FEASIBILITY_MAX_ANGLE_DEG,
    NN_GRAD_PERTURB_EPS,
    NN_GRAD_PERTURB_N,
    NN_HIDDEN,
    NN_MAX_EPOCHS,
    NN_PATIENCE,
    NN_VAL_SPLIT,
)


def _build_model(seed: int, d: int):
    """Sequential 16-8-1 regression MLP with Adam + MSE."""
    import tensorflow as tf

    tf.random.set_seed(seed)
    np.random.seed(seed)
    h1, h2 = NN_HIDDEN
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d,)),
        tf.keras.layers.Dense(h1, activation="relu"),
        tf.keras.layers.Dense(h2, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
    return model


def gradient_at(model, x: np.ndarray) -> np.ndarray:
    """Input gradient `d(model)/dx` at point `x`, via TensorFlow GradientTape."""
    import tensorflow as tf

    x_var = tf.Variable(np.asarray(x, dtype=np.float32).reshape(1, -1))
    with tf.GradientTape() as tape:
        y_pred = model(x_var, training=False)
    g = tape.gradient(y_pred, x_var)
    return g.numpy().flatten()


def gradient_stability(
    model,
    x: np.ndarray,
    eps: float = NN_GRAD_PERTURB_EPS,
    n_perturb: int = NN_GRAD_PERTURB_N,
    seed: int = 42,
) -> dict:
    """Measure the angular stability of the input gradient under small perturbations.

    Sampling `n_perturb` random unit-direction perturbations of magnitude `eps`,
    compares the perturbed gradient direction against the gradient at `x`. A
    stable gradient (max angle <= 30 degrees) is necessary for the gradient to
    be informative; a wildly varying gradient under tiny input changes means
    the network has overfitted and the diagnostic is not trustworthy.
    """
    rng = np.random.default_rng(seed + 7)
    d = x.shape[0]
    base = gradient_at(model, x)
    base_norm = float(np.linalg.norm(base))
    if base_norm < 1e-12:
        return {
            "base_magnitude": base_norm,
            "max_angle_deg": None,
            "mean_angle_deg": None,
            "stable": False,
            "note": "near-zero gradient at x",
        }
    angles = []
    for _ in range(n_perturb):
        dx = rng.normal(0, 1, size=d)
        dx = dx / (np.linalg.norm(dx) + 1e-12) * eps
        x_p = np.clip(x + dx, 0, 1)
        g_p = gradient_at(model, x_p)
        if np.linalg.norm(g_p) < 1e-12:
            continue
        cos = float(np.dot(base, g_p) / (base_norm * float(np.linalg.norm(g_p))))
        cos = max(-1.0, min(1.0, cos))
        angles.append(float(np.degrees(np.arccos(cos))))
    if not angles:
        return {
            "base_magnitude": base_norm,
            "max_angle_deg": None,
            "mean_angle_deg": None,
            "stable": False,
            "note": "all perturbed gradients near-zero",
        }
    max_a = float(max(angles))
    return {
        "base_magnitude": base_norm,
        "max_angle_deg": round(max_a, 2),
        "mean_angle_deg": round(float(np.mean(angles)), 2),
        "stable": max_a <= NN_FEASIBILITY_MAX_ANGLE_DEG,
    }


def train_nn(X: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """5-fold CV training of the 16-8-1 MLP, then a final full-data fit for gradient extraction.

    Returns CV R^2 statistics, the input gradient at the current-best
    observation, and the gradient-stability summary. The combined feasibility
    rule used by the BBO loop is `cv_r2_mean >= 0.30 AND grad_stability.stable`,
    applied at both seeds (`both-seeds-must-pass`).
    """
    import tensorflow as tf

    d = X.shape[1]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_r2s, cv_epochs = [], []
    for train_idx, test_idx in kf.split(X):
        Xtr, ytr = X[train_idx], y[train_idx]
        Xte, yte = X[test_idx], y[test_idx]
        model = _build_model(seed, d)
        es = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=NN_PATIENCE, restore_best_weights=True
        )
        hist = model.fit(
            Xtr, ytr,
            validation_split=NN_VAL_SPLIT,
            epochs=NN_MAX_EPOCHS,
            batch_size=max(4, len(Xtr) // 4),
            verbose=0,
            callbacks=[es],
        )
        y_pred = model.predict(Xte, verbose=0).flatten()
        ss_res = float(np.sum((yte - y_pred) ** 2))
        ss_tot = float(np.sum((yte - yte.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
        cv_r2s.append(float(r2))
        cv_epochs.append(int(len(hist.history["loss"])))

    model = _build_model(seed, d)
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=NN_PATIENCE, restore_best_weights=True
    )
    hist = model.fit(
        X, y,
        validation_split=NN_VAL_SPLIT,
        epochs=NN_MAX_EPOCHS,
        batch_size=max(4, len(X) // 4),
        verbose=0,
        callbacks=[es],
    )
    full_epochs = int(len(hist.history["loss"]))
    x_best = X[int(np.argmax(y))]
    grad = gradient_at(model, x_best)
    stability = gradient_stability(model, x_best, seed=seed)

    cv_r2_mean = float(np.mean(cv_r2s))
    feasible = cv_r2_mean >= NN_FEASIBILITY_CV_R2 and stability.get("stable", False)

    return {
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": float(np.std(cv_r2s)),
        "cv_r2_per_fold": [round(v, 4) for v in cv_r2s],
        "cv_epochs_per_fold": cv_epochs,
        "full_fit_epochs": full_epochs,
        "grad_at_xbest": [round(v, 4) for v in grad.tolist()],
        "grad_magnitude": float(np.linalg.norm(grad)),
        "grad_stability": stability,
        "feasible": feasible,
    }
