"""BBO capstone project: per-function modules for the optimization loop.

Public API:
    from src.data import get_all_data, get_dimensions, get_current_bests
    from src.gp_optimizer import fit_gp, acquisitions, kernel_length_scales
    from src.cross_checks import fit_svm, fit_rf, fit_gb, rank_disagreement
    from src.nn_diagnostic import train_nn, gradient_at, gradient_stability
    from src.utils import sample_candidates
"""

__version__ = "0.1.0"
