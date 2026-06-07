# Data Sources

## Where the data lives

The observation data for this project lives **inline as Python lists** in [`src/data.py`](../src/data.py). There are no separate `.npy` files. Each function `F1`...`F8` has a list of `(x, y)` records: the initial seed observations followed by the weekly portal queries in chronological order.

Loading:

```python
from src.data import get_all_data, get_dimensions, get_current_bests

data = get_all_data()           # {"F1": (X, y), "F2": (X, y), ...}
X_f4, y_f4 = data["F4"]         # X.shape = (n, 4); y.shape = (n,)
dims = get_dimensions()         # {"F1": 2, "F2": 2, ..., "F8": 8}
bests = get_current_bests()     # {"F1": (best_x_list, best_y_float), ...}
```

## What the data is

Eight unknown black-box functions of varying input dimensionality:

| Function | Input dim | Initial obs | Weekly queries (R1..R9) | Total obs at R9 close |
|----------|-----------|-------------|-------------------------|------------------------|
| F1       | 2         | 10          | 9                       | 19                     |
| F2       | 2         | 10          | 9                       | 19                     |
| F3       | 3         | 15          | 9                       | 24                     |
| F4       | 4         | 30          | 9                       | 39                     |
| F5       | 4         | 20          | 9                       | 29                     |
| F6       | 5         | 20          | 9                       | 29                     |
| F7       | 6         | 30          | 9                       | 39                     |
| F8       | 8         | 40          | 9                       | 49                     |

All inputs are normalized to the unit cube `[0, 1]^d`. Outputs are scalar; sign and scale vary per function (some are negative-only; F5 spans 0 to 3888; F1 spans roughly `1e-241` to `1e-16`). All functions are maximization problems.

Five functions are deterministic (identical inputs produce identical outputs): F1, F4, F5, F7, F8. Three are stochastic (re-evaluation produces slightly different outputs): F2 (noise ~0.041), F3 (noise ~0.014), F6 (noise ~0.081). This was discovered via an accidental Wk18 resubmission of Wk14 inputs.

## Source

The data is from the Imperial College London AI & ML Professional Certificate capstone project. Initial observations were provided by the course; weekly query outputs were returned by the course portal in response to one query per function per week. All values are recorded verbatim from the portal as they were returned.

## Adding new query results

When a new round closes, append to the appropriate `_F{n}` list in `src/data.py` with a comment marking the round (e.g. `# Wk21`). Keep the order: initial observations first (best-y first within initial), then weekly queries in chronological order. The helpers `get_all_data()`, `get_dimensions()`, and `get_current_bests()` will pick up the new entries automatically.

Note: R10 (Wk21) queries have been submitted but portal returns are pending. The data through R9 (Wk20) is complete.

## Reproducibility note for clones

The full observation history is embedded in `src/data.py`, so a fresh clone can run all the analyses in this repo and reproduce the per-function progressions in `results/per_function_progression.md` exactly. The showcase notebook (`notebooks/showcase.ipynb`) uses this same data on the F4 function as its end-to-end demonstration.
