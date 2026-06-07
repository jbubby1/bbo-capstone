# Model Card: BBO Cross-Check Optimizer

## 1. Overview

- **Name:** BBO Cross-Check Optimizer
- **Type:** Gaussian Process-based Bayesian Optimization with ensemble cross-checks
- **Version:** R10 (final, June 2026)
- **Developer:** Project author (Imperial College London AI & ML Professional Certificate capstone)
- **Framework:** scikit-learn (GP, SVM, RF, GB), NumPy, Keras/TensorFlow (NN diagnostic)

The system combines a Gaussian Process surrogate with three acquisition functions (UCB, PI, EI), an SVM region classifier, Random Forest and Gradient Boosting feature-importance models, and a small neural network gradient diagnostic. The GP proposes candidates; the cross-checks validate or override those proposals based on independent evidence.

## 2. Intended use

**Primary task:** Maximizing eight unknown black-box functions (dimensions 2 through 8) under extreme budget constraints: one query per function per week, with no gradient information, no noise estimates, and no functional form provided.

**Target user:** The project author. This is a single-user, single-project system tuned to the specific constraints of the ICL capstone portal.

**Appropriate scope:** Low-dimensional (2D-8D) single-objective optimization with very limited evaluation budgets (fewer than 50 evaluations per function).

**Use cases to avoid:**
- High-dimensional optimization (>8D), where the GP's O(n^3) scaling and curse of dimensionality degrade performance.
- High-budget settings where more sophisticated methods (trust-region BO, multi-fidelity) would outperform this approach.
- Multi-objective optimization (the system optimizes a single scalar per function).
- Any deployment where automated query submission is expected. The system produces recommendations; a human reviews and submits.

## 3. Details

The methodology evolved across ten rounds rather than arriving fully formed:

- **R1-R2 (Wk12-13):** Manual queries. Established the portal format and confirmed functions are locally smooth.
- **R3 (Wk14):** First model-based round. GP + UCB/PI + SVM. Produced 5/8 new bests.
- **R4 (Wk15):** Added EI (three-way acquisition stack) and Random Forest. 3/8 new bests including F5's largest single-round gain.
- **R5 (Wk16):** Added Gradient Boosting as a second feature-importance cross-check. Added self-review step.
- **R6 (Wk17):** 3 new bests. Established step-size discipline after an overshoot on F2.
- **R7 (Wk18):** Accidental resubmission of Wk14 inputs. Discovered deterministic/stochastic classification from the duplicated evaluations.
- **R8 (Wk19):** 4 new bests. F4 gradient accelerating. Dimension-switching introduced on F5.
- **R9 (Wk20):** 5 new bests. F4 crossed into positive values (phase transition). F3 validated region-shifting. F5 confirmed dimension-switching outperforms continued single-axis push.
- **R10 (Wk21):** Submitted; results pending. Continued trajectory-based probing with dimension-switching.

The decision protocol uses three-way GP acquisition agreement as the primary signal. High confidence (all three acquisitions within distance 0.1 in input space) triggers automatic submission. Low confidence (full three-way disagreement) triggers manual override informed by the cross-check models and per-function trajectory history. Every query cites at least two independent evidence signals.

Full round-by-round narrative is in [`docs/strategy_evolution.md`](./strategy_evolution.md). Per-method rationale is in [`docs/methodology.md`](./methodology.md).

## 4. Performance

Results across nine completed rounds (tenth submitted, results pending):

| Function | Dim | Best value | Best input | Round | Improvement |
|----------|----:|------------|------------|------:|-------------|
| F1       | 2   | ~7.7e-16   | [0.731, 0.733] | Initial | (no improvement; peak already found) |
| F2       | 2   | 0.6499     | [0.691, 0.440] | R4 | +6% over initial best |
| F3       | 3   | -0.0061    | [0.450, 0.400, 0.450] | R9 | Region-shift: new region outperforms old |
| F4       | 4   | +0.2465    | [0.331, 0.354, 0.374, 0.350] | R9 | Phase transition: crossed zero from -3.26 |
| F5       | 4   | 3888.13    | [0.920, 0.960, 0.900, 0.880] | R9 | 3.6x improvement over initial (1088) |
| F6       | 5   | -0.6203    | [0.728, 0.155, 0.733, 0.694, 0.110] | R8 | +13% over initial best |
| F7       | 6   | 1.896      | [0.076, 0.397, 0.242, 0.224, 0.384, 0.730] | R9 | +39% over initial best |
| F8       | 8   | 9.939      | [0.220, 0.159, 0.132, 0.108, 0.988, 0.420, 0.214, 0.843] | R9 | +3.6% over initial best |

Seven of eight functions improved over the initial seeds. The headline results are F5 (3.6x gain via systematic single-axis optimization then dimension-switching) and F4 (qualitative phase transition from all-negative to positive values).

No formal baseline comparison was conducted (e.g., random search). This is a known limitation; a random-search baseline would quantify how much value the structured approach adds above a no-information strategy.

Full per-round progression is in [`results/per_function_progression.md`](../results/per_function_progression.md).

## 5. Assumptions and limitations

**Core assumption: approximate separability.** The entire approach is built on single-axis probing (moving one variable at a time while holding others fixed). This only works if dimensions do not interact strongly. If two dimensions have a strong interaction, single-axis probes would show flat gradients in both directions even if a diagonal step would improve the outcome. No diagonal moves were tested on any function across ten rounds.

**GP reliability varies by function.** The GP is unreliable on F1 (extreme locality), F3 (noise-dominated surface with GP three-way disagreement), and F8 (broad plateau where GP scattered in higher dimensions). On these functions, manual trajectory analysis drove query selection rather than GP recommendations.

**Noise estimates are thin.** Stochastic function noise magnitudes (F2 ~0.041, F3 ~0.014, F6 ~0.081) are each estimated from a single re-evaluation pair. The true noise could be larger, meaning some observed improvements may be partially noise-driven.

**Scaling constraints.** The GP's O(n^3) complexity has not been a constraint at n=19-49, but would become one past approximately 80-100 observations per function. Sparse GP approximations (inducing points / FITC) would be needed beyond that scale.

**Query clustering.** From approximately Round 5 onward, queries cluster tightly around the current best for each function. Large unexplored regions remain in the search space, particularly on diagonal trajectories the single-axis strategy cannot probe.

## 6. Ethical considerations

**Transparency and reproducibility.** Every query selection has a documented, human-interpretable justification. The DataSoFar document records the provenance of each observation (which week, whether it was a duplicate). The Round Analysis documents record each model's evidence and the reasoning behind each selection. A reviewer with access to these three artifact types (data, analysis, scripts) can follow the logic and reproduce the strategy.

**AI collaboration.** AI tools were used as a collaborator throughout the project for code review, methodology pressure-testing, and documentation drafting, under the author's direction and judgment. The author made all final query-selection decisions.

**Interpretability trade-off.** The single-axis probing strategy was chosen partly because it produces interpretable decision trails. A more aggressive multi-dimensional strategy might find better optima but would sacrifice the ability to explain exactly why each query was chosen. This is an explicit trade-off between performance and transparency.

**No harmful applications.** The optimization targets are synthetic course functions with no real-world consequences. The methodology could in principle be applied to real resource-allocation problems; in such cases, the documented decision trail and self-pressure-test gate would support accountability and auditability.
