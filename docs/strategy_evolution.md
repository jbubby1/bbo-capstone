# Strategy Evolution

How the methodology stack changed across the nine completed rounds (tenth submitted, results pending). Each round started from the previous round's results plus the new portal returns; the round-end state of the stack is what fed the next round's planning.

## R1 (Wk12) — Manual center-biased queries

No models yet. Each function got a hand-picked center-biased query as a broad first probe. Result: zero new bests, which was expected since the initial seed observations dominated. R1's value was procedural: confirming the portal-submission format, building the per-function ledger, and getting one round of timing data.

## R2 (Wk13) — Manual perturbations of R1

Still no models. Queries were small perturbations of the R1 points to check whether the function responses were locally smooth or noisy. They turned out to be deterministic and locally smooth (R1 and R2 outputs agreed within rounding). Zero new bests; this confirmed the project could move to model-based selection in R3 without worrying about output noise.

## R3 (Wk14) — First model-based round (GP + UCB / PI + SVM)

The first round to use a Gaussian Process. UCB and PI acquisitions were both run; the SVM region classifier acted as a tiebreaker. EI was not yet in the stack at this point; it was added in R4 after a closer reading of the lecture material's acquisition-function table. Result: 5 of 8 new bests (F3, F4, F5, F7, F8 all improved). R3 was the round that established BO is doing real work on this project — the gain over manual centering was large enough to be unambiguous.

The round also surfaced what would become the recurring GP failure mode on F4: the GP keeps pushing F4's `x_4` upward across rounds despite top observations all having `x_4 < 0.25`. R3's F4 improvement came from manually overriding `x_4` while accepting the GP's choice on the other three dimensions.

## R4 (Wk15) — RF added; EI added; small NN added (and failed)

Three additions to the stack:
- **Expected Improvement (EI)** alongside UCB and PI, making the acquisition stack three-way. The decision protocol shifted from "two-way agreement" to "three-way agreement within distance 0.1" as the high-confidence signal.
- **Random Forest regression with feature importance** (MDI + permutation), with an `OOB R^2 > 0` feasibility stop-rule. Feasible on 5 of 8 functions in R4.
- **Small Keras MLP** for F7 and F8 specifically, intended as a backprop-gradient diagnostic. Both functions failed the feasibility checks (CV R^2 < 0 and unstable gradient direction under perturbation). The NN was demoted to "pedagogical only" at this data scale, with a re-test scheduled for any function whose `n` grew enough to plausibly cross the threshold later.

R4's submission outcome: 3 of 8 new bests (F2, F5, F8). F5 alone produced a 37% gain over R3 — the GP had identified a steep ridge in the high-x_2 / high-x_3 / high-x_4 region, and PI's choice along that ridge was the single largest single-round improvement of the project.

## R5 (Wk16) — GB added; F4 NN re-test; self-review step added

Three additions:
- **Gradient Boosting regression** as a second feature-importance cross-check, with 5-fold CV R^2 as the feasibility proxy. Feasible on 2 of the 6 RF-feasible functions (F4 and F8). Where both RF and GB were feasible, they agreed on the dominant dimension; where they disagreed on mid-rank dims (F8 dims 2/4/5/6/8) the disagreement reflects ensemble structure (parallel bootstrap vs sequential residual-fitting) rather than function structure.
- **F4 conditional NN re-test** at `n=34` (the data-scale carryforward from R4). The 16-8-1 architecture produced split outcomes across seeds (CV R^2 -0.45 / +0.35), failing the both-seeds-must-pass criterion. F4 stays on the GP + RF + manual-x_4-override protocol; the next re-test is scheduled at `n=44`.
- **A self-review step** between per-function selection and write-up. Catches anchoring on the first-considered choice for each function. R5 outcome: surfaced two close-call alternatives (F8 `x_3`-lower probe; F4 `x_2`-probe) that did not change R5's submissions but were carried into the next round's planning as candidates.

R5's submission outcome: 2 of 8 new bests (F4 improved to -2.703; F5 continued its upward trajectory to 3079).

## R6 (Wk17) — Step-size discipline; pre-submission script refresh

R6 refined the methodology rather than expanding it. The main addition was a pre-submission script-refresh step: M1 (GP+SVM) and M2 (RF+GB) scripts now run between per-function planning and portal submission, producing an 8-row reconciliation table that catches stale reasoning. This caught an F2 revision mid-round (the GP's three-way-HIGH was at a point the fresh fit no longer supported).

R6's outcome: 3 of 8 new bests (F5 continued to 3480; F6 improved to -0.702 via x5 trajectory; F7 improved to 1.822 via x6 downward bracketing). The F2 probe at x2=0.420 returned 0.595 (worse than 0.650), teaching the step-size discipline lesson: narrow peaks require single-axis perturbations of 0.01 or less, not multi-axis moves.

## R7 (Wk18) — Submission error; deterministic vs stochastic discovery

R7 did not produce new exploration data. Through a formatting error, the Wk14 inputs were accidentally resubmitted instead of the intended Round 7 queries. The intended queries were preserved and submitted successfully as R8.

The accidental re-evaluation was not wasted: it revealed that five functions (F1, F4, F5, F7, F8) are deterministic (identical inputs produce identical outputs) and three (F2, F3, F6) are stochastic (different outputs on re-evaluation). The noise magnitudes estimated from these single re-evaluation pairs are approximately 0.041 (F2), 0.014 (F3), and 0.081 (F6). This information directly shaped subsequent strategies on the stochastic functions — improvements smaller than the noise magnitude cannot be reliably interpreted.

## R8 (Wk19) — Gradient acceleration on F4; dimension-switching on F5

R8 submitted the originally-intended R7 queries. Four new bests: F4 accelerated to -1.651 (from -2.703), F5 continued to 3668, F6 improved to -0.620 via x5 trajectory, and F7 improved to 1.862 via x6 bracketing.

The F4 gradient was accelerating: the per-unit rate went from 27.9 to 35.1 across the last two steps. F5 introduced dimension-switching: after six weeks focused on x1 with diminishing returns (multipliers: 1.371, 1.249, 1.130, 1.054), R8's probe was the last x1 step before switching to x2 in R9.

## R9 (Wk20) — Phase transition on F4; region-shift on F3; dimension-switching validated

R9 was the most productive round since the initial data, with 5 of 8 new bests:

- **F4 crossed into positive values** (+0.247 from -1.651). The function transitioned from all-negative to positive at x4 approximately 0.337 — a qualitative phase change after nine rounds of monotonic improvement along x4.
- **F3 found a better region** (-0.006 vs old best -0.023). Abandoning noise-limited local search near [0.326, 0.294, 0.410] in favor of the fundamentally different point [0.450, 0.400, 0.450] paid off.
- **F5 validated dimension-switching** (3888 via x2=0.960). The x2 step gave a multiplier of 1.060 versus x1's latest 1.054, both at equal step sizes of 0.020 — an apples-to-apples confirmation that x2 currently has a steeper gradient.
- **F7** continued to 1.896 (5th consecutive improvement along x6).
- **F8** showed the first gradient among untested dimensions (x6 gave +0.010).

## R10 (Wk21) — Submitted; results pending

R10 continued the trajectory-based single-axis probing with dimension-switching. Key choices: F4 pushed x4 aggressively to 0.450 (+0.100); F5 switched to probing x4 (untested since Wk14); F7 probed x6=0.715 to complete the downward bracket; F6 switched from resolved x5 to testing x1; F8 surveyed x7 (4th of 8 dimensions tested). All eight queries confirmed at the self-pressure-test gate.

## What did not work

Three things that are absent from the current stack and the reasons they did not earn their place:

- **Naive Bayes** (covered in the same lecture block as the in-scope methods). For continuous-input regression with 14-44 observations, Naive Bayes does not have a natural application; the conditional-independence assumption does not buy anything when there is no class label.
- **Logistic regression** as a region-classifier alternative to SVM. SVM is comparably cheap and the RBF kernel handles non-linear region boundaries naturally; logistic regression on a binarized output added a modeling assumption (linearity in inputs) that did not fit the data.
- **NN as a query recommender** at any data scale reached so far. The MLP fails feasibility on most functions and is borderline at best (F4) on the others; using its gradient direction to drive a query when the underlying CV R^2 is below threshold would mean trusting a network that cannot generalize. The NN therefore stays a diagnostic. At the final round (R10), F4 has n=39 (n/d=9.75), still below the n=44 threshold originally set for the next re-test. The NN has been effectively deferred indefinitely for this project.
