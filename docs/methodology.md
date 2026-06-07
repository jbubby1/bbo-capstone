# Methodology

This project is a Bayesian Optimization (BO) loop with cross-checks. The core constraint is one query per function per week, with each query returning a single scalar output (no gradients, no noise estimate, no functional form). Five models work together to choose the next query: a Gaussian Process as the primary recommender, an SVM region classifier, two tree-ensemble feature-importance models (Random Forest and Gradient Boosting), and a small Keras MLP that produces a backpropagation-derived input gradient. The MLP sits in a diagnostic role only at this data scale; it does not currently drive query selection.

## Why a Gaussian Process at the center

The GP earns the central role because it does two things the rest of the methods do not. First, it gives a continuous mean and variance prediction at every candidate point in `[0, 1]^d`, which is what the three acquisition functions need to balance exploration against exploitation. Second, its per-dimension RBF length-scales surface which input dimensions the model considers relevant; this is read alongside the RF and GB feature importances as a cross-check on whether the surrogate is actually picking up the function's structure.

Implementation choices for the GP:
- **Kernel.** `ConstantKernel(1.0) * RBF(length_scale=ones(d))` with bounds `(1e-3, 1e3)` per dimension. This is automatic relevance determination — different length-scales per dimension — which lets the GP rank the inputs by sensitivity.
- **`n_restarts_optimizer=20`** to reduce the chance of landing in a local optimum during marginal-likelihood maximization. A lower number gave kernel instability on the 4D and higher functions in early rounds.
- **`normalize_y=True`** matters for functions whose outputs span several orders of magnitude. F5 spans roughly 0 to 2500 and F1 spans about `1e-241` to `1e-16`; without `normalize_y` the GP's predictions on these were dominated by the constant.
- **`alpha=1e-6`.** The portal returns are deterministic, so noise variance is essentially zero; alpha is only there for numerical stability of the kernel matrix inversion.
- **Two seeds (42 and 123).** Single-seed results are unstable for small `n` in higher dimensions; running both seeds and comparing acquisitions catches GP fits that have drifted to different local optima.

## Why three acquisition functions, not one

The three acquisitions each prioritize differently:
- **UCB** (`mu(x) + beta * sigma(x)`, `beta=2.0`) leans toward exploration — it scores high in regions where the GP is uncertain.
- **PI** (`Phi((mu - y_best - xi) / sigma)`, `xi=0.01`) is the most exploitation-leaning of the three; it scores points just above the current best.
- **EI** (`(mu - y_best - xi) * Phi(z) + sigma * phi(z)`) balances expected improvement magnitude against probability; it is the textbook default.

Running all three together creates a stability filter without changing the candidate sampling. If UCB, PI, and EI all converge on the same neighborhood (within distance 0.1 in input space), the recommendation is treated as high-confidence. If they diverge three ways, the GP fit is considered unreliable for that function this round and a manual override based on prior data patterns and the cross-check models is applied instead.

## SVM region classifier

The SVM is a region classifier, not a regressor. Outputs are binarized at the 60th percentile (the top 40% of observations are the "high" class), and an RBF-kernel SVM with `C=1.0`, `gamma='scale'` is fit. The recommendation is the candidate with the highest decision-function score among predicted-high candidates. This is most useful when observations have a clear high-low region structure — for example when a function has two distinct attractors. It is less useful on flat or unimodal functions, where the GP's continuous regression handles the same signal better.

The SVM has a known limitation: magnitude blindness. On F5, where the best observation was 1088 and the 10th-best was 64, the SVM labels both as "high" and discards the 17x ratio. The GP preserves it. For functions with heavy-tailed output distributions, the SVM signal alone would be misleading.

## Random Forest and Gradient Boosting

These are feature-importance cross-checks, both built on impurity reductions but with different ensemble structures:
- **RF** (`n_estimators=200`, `max_features='sqrt'`, OOB score, MDI + permutation importance with `n_repeats=20`). MDI and permutation importance disagree in known ways on real data, but on this project's continuous-only `[0, 1]` inputs they have agreed on the dominant dimension for every function where RF is feasible.
- **GB** (`n_estimators=200`, `learning_rate=0.1`, `max_depth=3`). 5-fold CV R^2 is used as the feasibility proxy because `GradientBoostingRegressor` does not expose OOB. GB runs only on RF-feasible functions; on functions where both are feasible, agreement on the dominant dimension is treated as a strong signal, and rank disagreement on mid-rank dimensions is logged as a diagnostic about ensemble structure rather than as evidence about the function.

Both have a feasibility stop-rule: drop for any function with negative R^2 (sample too small or signal too flat for the model to generalize). At the latest round, RF is feasible on 6 of 8 functions and GB on 2 of those 6 (F4 and F8). The rest are reported as "declined with rationale" rather than "result unknown".

## Small MLP for the gradient diagnostic

A 16-8-1 dense Keras model trained with Adam, MSE loss, `validation_split=0.2`, `EarlyStopping(patience=20)`, and `restore_best_weights=True`. Combined feasibility is `cv_r2_mean >= 0.30 AND grad_stability.stable` (max angle <= 30 degrees under perturbation), at both seeds (42 and 123). At the data scale this project operates at — 14 to 44 observations across 2D to 8D inputs — the MLP almost always fails one or both criteria. The single borderline case has been F4 at `n/d = 8.5`, where the model produced positive CV R^2 in some rounds and negative in others. The MLP is therefore a diagnostic tool rather than a query recommender at this scale; its role is to demonstrate the gradient-extraction workflow and to surface gradient-direction information when feasibility is met.

## Decision protocol

Each round, per function: refit GP at both seeds, compute UCB / PI / EI, run RF and (if RF-feasible) GB, run SVM, and check whether the GP's three-way acquisition agreement is high (all within distance 0.1), medium (two-way agreement plus one outlier), or low (full three-way disagreement). High → submit the PI point. Medium → use SVM and feature importances as a tiebreaker between PI and EI. Low → manual override anchored on the current best and perturbed in the direction the cross-checks agree on. Every per-function selection cites at least two independent evidence signals.
