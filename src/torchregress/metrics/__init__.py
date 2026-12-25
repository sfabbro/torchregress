"""Scores for regression: point predictions, intervals and predictive distributions.

Every metric is a function that takes the prediction first and the target second and
returns a tensor. ``mask`` and ``weights`` work as in the losses, and
``reduction="none"`` gives one score per row. :func:`report` runs every metric that
applies to a prediction.
"""

from .bootstrap import block_bootstrap_ci
from .calibration import (
    calibration_error,
    dependence_error,
    hpd_coverage,
    hpd_level,
    multivariate_ranks,
    pit,
    pit_ks,
    rank_pvalues,
    sbc_ranks,
    tarp_level,
)
from .conditional import (
    conditional_coverage,
    conditional_coverage_gap,
    coverage_by_group,
    worst_slab_coverage,
)
from .distribution import (
    cde_loss,
    crps,
    dawid_sebastiani,
    energy_score,
    nll,
    pinball,
    reduced_chi2,
    variogram_score,
)
from .interval import coverage, interval_score, interval_width
from .point import (
    bias,
    concordance_index,
    mae,
    mse,
    nmad,
    outlier_fraction,
    r2,
    rmse,
    tail_mask,
)
from .report import report
from .uncertainty import risk_coverage_curve, uncertainty_decomposition

__all__ = [
    # Point predictions
    "bias",
    "concordance_index",
    "mae",
    "mse",
    "nmad",
    "outlier_fraction",
    "r2",
    "rmse",
    "tail_mask",
    # Distributions
    "cde_loss",
    "crps",
    "dawid_sebastiani",
    "energy_score",
    "nll",
    "pinball",
    "reduced_chi2",
    "variogram_score",
    # Intervals
    "coverage",
    "interval_score",
    "interval_width",
    # Calibration
    "calibration_error",
    "dependence_error",
    "hpd_coverage",
    "hpd_level",
    "multivariate_ranks",
    "pit",
    "pit_ks",
    "rank_pvalues",
    "sbc_ranks",
    "tarp_level",
    # Conditional coverage
    "conditional_coverage",
    "conditional_coverage_gap",
    "coverage_by_group",
    "worst_slab_coverage",
    # Uncertainty
    "risk_coverage_curve",
    "uncertainty_decomposition",
    # Bootstrap
    "block_bootstrap_ci",
    # Everything at once
    "report",
]
