# BBO Capstone — Bayesian Optimization with Cross-Checks

A Bayesian Optimization loop on eight unknown black-box functions of varying dimensionality (2D to 8D), with one query per function per week. Result after nine completed rounds (tenth submitted, results pending): new bests on seven of eight functions, with the headline gains on F5 (initial best 1088 to 3888, a 3.6x improvement) and F4 (crossed from negative into positive values — a qualitative phase transition).

**Documentation:** This repository includes a [datasheet](./docs/datasheet.md) documenting the observation data set and a [model card](./docs/model_card.md) documenting the optimization approach.

## Table of contents

1. [The project](#1-the-project)
2. [Strategy evolution](#2-strategy-evolution)
3. [Repository structure](#3-repository-structure)
4. [Getting started](#4-getting-started)
5. [Methodology and references](#5-methodology-and-references)
6. [Future directions](#6-future-directions)
7. [About this project](#7-about-this-project)
8. [License](#8-license)

## 1. The project

The setting is the Stage 2 capstone of the Imperial College London AI & ML Professional Certificate. Eight unknown functions of dimensions 2, 2, 3, 4, 4, 5, 6, 8 are presented through a course portal. Each function is a maximization problem; one query per function per week is allowed; each query returns a single scalar output with no gradient information, no noise estimate, and no functional form. Initial seed observations were provided (10, 10, 15, 30, 20, 20, 30, 40 points across F1 through F8); nine weekly rounds have been completed at the time of this snapshot (tenth submitted, returns pending).

The approach is a Bayesian Optimization loop with cross-checks. A Gaussian Process surrogate sits at the center; three acquisition functions (UCB, PI, EI) propose candidates; an SVM region classifier and two tree-ensemble feature-importance models (Random Forest and Gradient Boosting) cross-check the GP's recommendations from different angles; a small Keras MLP serves as a backpropagation-derived gradient diagnostic. The decision protocol uses three-way GP acquisition agreement as the primary signal: high-confidence (all three within distance 0.1 in input space) triggers automatic submission; low-confidence (full three-way disagreement) triggers a manual override informed by the cross-check models and the per-function pattern history.

Best results across the nine completed rounds:

| Function | Dim | Best value | Best input | Round |
|----------|----:|-----------:|------------|------:|
| F1       | 2   | ~7.71e-16 (essentially zero across the sampled region) | [0.731024, 0.733000] | Initial |
| F2       | 2   | **0.6499**  | [0.690512, 0.440313] | R4 |
| F3       | 3   | **-0.0061** | [0.450000, 0.400000, 0.450000] | R9 |
| F4       | 4   | **+0.2465** | [0.330835, 0.353889, 0.374426, 0.350000] | R9 |
| F5       | 4   | **3888.13** | [0.920000, 0.960000, 0.900000, 0.880000] | R9 |
| F6       | 5   | **-0.6203** | [0.728186, 0.154693, 0.732552, 0.693997, 0.110000] | R8 |
| F7       | 6   | **1.896**   | [0.075557, 0.397443, 0.242185, 0.223930, 0.384303, 0.730000] | R9 |
| F8       | 8   | **9.939**   | [0.219793, 0.158694, 0.131735, 0.107864, 0.988213, 0.420000, 0.213591, 0.843417] | R9 |

Bold rows are functions where a new best was attained by the optimization loop. The full per-round progression is in [`results/per_function_progression.md`](./results/per_function_progression.md), with PNG plots in [`results/plots/`](./results/plots/).

## 2. Strategy evolution

The methodology stack grew across the rounds rather than landing fully-formed. A one-paragraph summary:

- **R1 (Wk12)** — manual center-biased queries; established the portal-submission format.
- **R2 (Wk13)** — manual perturbations of R1; confirmed the portal returns are deterministic and locally smooth, which made model-based selection viable from R3 onward.
- **R3 (Wk14)** — first model-based round (GP + UCB / PI + SVM); 5 of 8 new bests.
- **R4 (Wk15)** — added EI to make the acquisition stack three-way; added Random Forest cross-check; added small Keras MLP for F7 / F8 (failed feasibility, demoted to diagnostic). 3 of 8 new bests including the F5 step from 1798 to 2465.
- **R5 (Wk16)** — added Gradient Boosting as second feature-importance cross-check; conditional F4 NN re-test (still failing); added a self-review step.
- **R6 (Wk17)** — pre-submission script-refresh step added; step-size discipline lesson from F2 overshoot. 3 of 8 new bests (F5, F6, F7).
- **R7 (Wk18)** — accidental resubmission of Wk14 inputs (submission error). Discovered deterministic vs stochastic classification. No new exploration data.
- **R8 (Wk19)** — submitted R7's intended queries; 4 of 8 new bests. F4 gradient accelerating; dimension-switching introduced on F5.
- **R9 (Wk20)** — 5 of 8 new bests. F4 crossed into positive values (phase transition). F3 validated region-shifting. F5 confirmed dimension-switching.
- **R10 (Wk21)** — submitted; results pending. Continued trajectory-based single-axis probing with dimension-switching.

Full round-by-round narrative including what did NOT work (Naive Bayes, logistic regression, NN as recommender) is in [`docs/strategy_evolution.md`](./docs/strategy_evolution.md).

## 3. Repository structure

```
.
├── README.md                  this file
├── LICENSE                    MIT
├── requirements.txt           pinned major versions
├── .gitignore
├── data/
│   └── DATA_SOURCES.md        where the observation data lives + schema
├── src/                       importable BBO modules
│   ├── __init__.py
│   ├── config.py              hyperparameter constants
│   ├── data.py                inline observation history (8 functions, R1-R9)
│   ├── gp_optimizer.py        GP + UCB / PI / EI
│   ├── cross_checks.py        SVM + RF + GB
│   ├── nn_diagnostic.py       small Keras MLP + gradient extraction
│   └── utils.py               candidate sampling
├── notebooks/
│   └── showcase.ipynb         end-to-end demo on F4
├── results/
│   ├── per_function_progression.md
│   └── plots/
│       ├── F1_progression.png ... F8_progression.png
│       └── generate_plots.py  re-run after appending a new round to src/data.py
└── docs/
    ├── datasheet.md           data set documentation (Gebru et al. framework)
    ├── model_card.md          optimization approach documentation
    ├── methodology.md         per-method rationale
    ├── strategy_evolution.md  R1-R10 narrative
    ├── references.md          engaged-with + looking-ahead + software
    └── workflow.md            Mermaid weekly-cycle diagram
```

The project is small (a few hundred lines of code, 19 to 49 observations per function); the layout follows ML portfolio convention so a reviewer can find each piece in the expected place.

## 4. Getting started

```bash
git clone <repo-url> bbo-capstone
cd bbo-capstone

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# Run the showcase notebook (real data, end-to-end on F4):
jupyter notebook notebooks/showcase.ipynb

# Or run the per-function data summary directly:
python -m src.data

# Re-generate progression plots after appending a new round:
python results/plots/generate_plots.py
```

Tested with Python 3.10; package versions pinned to compatible major versions in [`requirements.txt`](./requirements.txt). TensorFlow is required only by [`src/nn_diagnostic.py`](./src/nn_diagnostic.py); the GP / RF / GB / SVM stack and the showcase notebook do not require it.

## 5. Methodology and references

The five models, their roles, the three-way acquisition agreement decision protocol, and the feasibility stop-rules are documented in [`docs/methodology.md`](./docs/methodology.md). A formal model card documenting the approach, its performance, assumptions, limitations, and ethical considerations is in [`docs/model_card.md`](./docs/model_card.md).

The references that have shaped the methodology — Calandra et al. (2014) on GP+UCB+ARD bipedal-locomotion as the closest published parallel; KeltaZ (2024) on no-best-acquisition-function and BO's known challenges; Strang (2018) on generalization as the essential MLP requirement — are listed in [`docs/references.md`](./docs/references.md), along with the looking-ahead reading list (Brochu et al., Snoek et al., Jones et al., Rasmussen and Williams) and software references (PyTorch, BoTorch, Optuna).

The weekly cycle, with the fan-out from the observation table to the three model groups and the fan-in at the decision diamond, is diagrammed in [`docs/workflow.md`](./docs/workflow.md).

## 6. Future directions

- **Random-search baseline.** The single highest-leverage thing missing from the project's current evidence base. Running the same per-function budget against uniform random sampling would give a quantitative read on how much value the structured BO loop is adding above a no-information baseline.
- **Diagonal/multi-dimensional probes.** The single-axis probing strategy cannot detect ridges that cut across coordinate axes. F8 in particular, with its broad plateau and 4 untested dimensions, might benefit from a combined multi-dimensional perturbation to test for interaction effects.
- **PyTorch / BoTorch / Optuna comparison.** A from-scratch BO implementation alongside a maintained library implementation on the same eight functions would surface which choices the hand-built stack is making well and which it is making poorly.
- **Higher-dimensional functions.** The 6D and 8D functions are where the GP gets least reliable; this matches Calandra et al.'s observation that BO is "currently limited to optimizing 10-20 parameters". A trust-region BO variant or a different surrogate would be the natural next thing to try beyond 8D.

## 7. About this project

This is a coursework portfolio repository for the Imperial College London AI & ML Professional Certificate capstone. The work is mine; AI tools were used as a collaborator throughout — for code review, methodology pressure-testing, and documentation drafting — under my direction and judgment.

## 8. License

MIT, see [`LICENSE`](./LICENSE).
