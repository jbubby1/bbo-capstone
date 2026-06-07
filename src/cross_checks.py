"""Cross-check models: SVM region classifier, Random Forest, Gradient Boosting.

The GP is the primary recommender; these models cross-check its choices from
different angles. SVM gives a region-vs-rest classification (useful when the
observation set is bimodal); RF and GB give complementary feature-importance
signals (parallel-bootstrap vs sequential-residual-fitting).

Public functions:
    fit_svm(X, y, seed)             -> dict with CV accuracy and a recommendation
    fit_rf(X, y, seed)              -> dict with OOB R^2, MDI, permutation importance
    fit_gb(X, y, seed)              -> dict with 5-fold CV R^2 and feature importances
    rank_disagreement(rf_mdi, gb_fi)
                                    -> dict highlighting dims where rankings differ
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score
from sklearn.svm import SVC

from .config import (
    GB_LEARNING_RATE,
    GB_MAX_DEPTH,
    GB_N_ESTIMATORS,
    N_CANDIDATES,
    RF_N_ESTIMATORS,
    RF_PERMUTATION_REPEATS,
    SVM_C,
    SVM_THRESHOLD_PERCENTILE,
)
from .utils import sample_candidates


def fit_svm(X: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """SVM region-classification cross-check.

    Binarizes `y` at the 60th percentile (top 40% of observations are the
    "high" class) and fits an RBF-kernel SVM. The recommendation is the
    candidate with the highest decision-function score among predicted-high
    candidates. Useful when the observation set has clear high/low regions;
    less useful on flat or unimodal functions.

    Returns a dict including the CV accuracy, the recommendation x, and a
    `degenerate_labels` flag for cases where one class is too small for CV.
    """
    threshold = np.quantile(y, SVM_THRESHOLD_PERCENTILE / 100.0)
    labels = (y >= threshold).astype(int)
    n_high = int(labels.sum())
    n_low = len(labels) - n_high

    if n_high < 2 or n_low < 2:
        return {
            "degenerate_labels": True,
            "threshold": float(threshold),
            "n_high": n_high,
            "n_low": n_low,
            "cv_accuracy_mean": None,
            "recommendation_x": None,
        }

    clf = SVC(kernel="rbf", C=SVM_C, gamma="scale", random_state=seed)
    n_splits = 5 if n_high >= 5 and n_low >= 5 else max(2, min(n_high, n_low))
    if n_splits < 2:
        cv_mean, cv_std = None, None
    else:
        scores = cross_val_score(clf, X, labels, cv=int(n_splits))
        cv_mean, cv_std = float(scores.mean()), float(scores.std())

    clf.fit(X, labels)
    X_cand = sample_candidates(X.shape[1], seed, n=N_CANDIDATES)
    df_scores = clf.decision_function(X_cand)
    preds = clf.predict(X_cand)
    high_mask = preds == 1
    if high_mask.sum() == 0:
        rec_x, rec_score = None, None
    else:
        best = int(np.argmax(np.where(high_mask, df_scores, -np.inf)))
        rec_x = X_cand[best].round(6).tolist()
        rec_score = float(df_scores[best])

    return {
        "degenerate_labels": False,
        "threshold": float(threshold),
        "n_high": n_high,
        "n_low": n_low,
        "cv_splits": int(n_splits),
        "cv_accuracy_mean": cv_mean,
        "cv_accuracy_std": cv_std,
        "recommendation_x": rec_x,
        "recommendation_score": rec_score,
    }


def fit_rf(X: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    """Random Forest regression with feature importance + feasibility check.

    Returns OOB R^2, MDI (impurity-based) importance, and permutation
    importance. The feasibility flag drops RF for any function with OOB R^2
    <= 0 (sample too small or signal too flat for RF to generalize).

    For 2D inputs, `max_features=None` is used to avoid the `sqrt(2)=1`
    degeneracy that hides one of the two features from each tree split.
    """
    d = X.shape[1]
    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_features="sqrt" if d >= 3 else None,
        random_state=seed,
        oob_score=True,
        n_jobs=-1,
    )
    rf.fit(X, y)
    oob = float(rf.oob_score_) if hasattr(rf, "oob_score_") else None
    mdi = rf.feature_importances_.tolist()
    perm = permutation_importance(rf, X, y, n_repeats=RF_PERMUTATION_REPEATS, random_state=seed)
    feasible = (oob is not None) and (oob > 0.0)
    return {
        "oob_r2": oob,
        "feasible": feasible,
        "mdi": [round(v, 4) for v in mdi],
        "perm_mean": [round(v, 4) for v in perm.importances_mean.tolist()],
        "perm_std": [round(v, 4) for v in perm.importances_std.tolist()],
    }


def fit_gb(X: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    """Gradient Boosting regression with feature importance + feasibility check.

    `GradientBoostingRegressor` does not expose OOB R^2, so 5-fold CV R^2 is
    used as the feasibility proxy; drop GB for any function with CV R^2 <= 0.
    Where both RF and GB are feasible, agreement on the dominant dimension
    is a useful signal; disagreement on mid-rank dims often reflects GB's
    tendency to concentrate importance on a few top dims while RF spreads it.
    """
    n = len(y)
    n_splits = min(5, n)
    if n_splits < 2:
        cv_mean, cv_std = None, None
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        gb_for_cv = GradientBoostingRegressor(
            n_estimators=GB_N_ESTIMATORS,
            learning_rate=GB_LEARNING_RATE,
            max_depth=GB_MAX_DEPTH,
            random_state=seed,
        )
        scores = cross_val_score(gb_for_cv, X, y, cv=kf, scoring="r2", n_jobs=-1)
        cv_mean, cv_std = float(scores.mean()), float(scores.std())

    gb = GradientBoostingRegressor(
        n_estimators=GB_N_ESTIMATORS,
        learning_rate=GB_LEARNING_RATE,
        max_depth=GB_MAX_DEPTH,
        random_state=seed,
    )
    gb.fit(X, y)
    fi = gb.feature_importances_.tolist()
    feasible = (cv_mean is not None) and (cv_mean > 0.0)
    return {
        "cv_r2_mean": cv_mean,
        "cv_r2_std": cv_std,
        "feasible": feasible,
        "feature_importances": [round(v, 4) for v in fi],
        "n_splits": n_splits,
    }


def rank_disagreement(
    rf_mdi: list[float],
    gb_fi: list[float],
    threshold: int = 2,
) -> dict:
    """Compare RF MDI ranking vs GB feature-importance ranking per dimension.

    Returns the per-dim rank pair plus the dimensions whose rank-difference
    exceeds `threshold`. Both RF and GB must be feasible for this to be
    meaningful.
    """
    rf_rank = np.argsort(np.argsort(-np.asarray(rf_mdi)))  # rank 0 = highest importance
    gb_rank = np.argsort(np.argsort(-np.asarray(gb_fi)))
    diffs = []
    flags = []
    for i, (r, g) in enumerate(zip(rf_rank, gb_rank)):
        diff = int(abs(r - g))
        diffs.append({"dim": i + 1, "rf_rank": int(r), "gb_rank": int(g), "abs_diff": diff})
        if diff >= threshold:
            flags.append(i + 1)
    return {"per_dim": diffs, "flagged_dims_diff_ge2": flags}
