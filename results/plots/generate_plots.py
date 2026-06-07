"""Generate per-function best-so-far progression plots.

Reads the inline observation history from src/data.py, computes the cumulative
best-y at each round (initial -> R1 -> R2 -> ... -> R9), and writes one PNG
per function into the same directory as this script. Re-run this after a new
round is appended to src/data.py.

Usage (from the repo root):
    python results/plots/generate_plots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data import _RECORDS  # noqa: E402  (path injection above)

# How many initial observations precede the weekly queries, per function.
N_INITIAL = {"F1": 10, "F2": 10, "F3": 15, "F4": 30, "F5": 20, "F6": 20, "F7": 30, "F8": 40}

ROUND_LABELS = ["Initial", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"]

OUT_DIR = Path(__file__).resolve().parent


def cumulative_best(records: list[tuple[list[float], float]], n_initial: int) -> list[float]:
    """Best y after the initial set, then after each weekly round in turn."""
    ys = [r[1] for r in records]
    out = [max(ys[:n_initial])]
    for k in range(1, len(ys) - n_initial + 1):
        out.append(max(ys[: n_initial + k]))
    return out


def plot_function(name: str, records: list[tuple[list[float], float]]) -> Path:
    n_init = N_INITIAL[name]
    bests = cumulative_best(records, n_init)
    rounds = list(range(len(bests)))
    labels = ROUND_LABELS[: len(bests)]

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(rounds, bests, marker="o", linewidth=1.8)
    ax.set_xticks(rounds)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Round")
    ax.set_ylabel("Best value (higher is better)")
    ax.set_title(f"{name} — best-so-far progression")
    ax.grid(True, alpha=0.3)

    if name == "F1":
        ax.set_yscale("symlog", linthresh=1e-15)
    fig.tight_layout()

    out_path = OUT_DIR / f"{name}_progression.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    for name in ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]:
        path = plot_function(name, _RECORDS[name])
        bests = cumulative_best(_RECORDS[name], N_INITIAL[name])
        print(f"  {name}: wrote {path.name}; bests = {[f'{v:+.4g}' for v in bests]}")


if __name__ == "__main__":
    main()
