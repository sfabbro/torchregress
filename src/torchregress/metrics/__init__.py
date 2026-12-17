"""
Metrics for evaluating regression models.

Point-error classes live in ``torchmetrics``. Calibration metrics live in
``torchregress.calibration``.
"""

from .censored import (
    censoring_rate,
    concordance_index,
    interval_overlap_rate,
    observed_mae,
)
from .decision import (
    RejectionPolicy,
    RiskCoverageCurve,
    risk_coverage_curve,
)
from .density import (
    block_bootstrap_ci,
    block_bootstrap_indices,
    paired_bootstrap_ci,
    pit_cvm,
)
from .distribution import (
    ContinuousRankedProbabilityScore,
    DawidSebastianiScore,
    EnergyScore,
    NLLScore,
    PinballScore,
    VariogramScore,
    conditional_density_estimation_loss,
    crps,
    dawid_sebastiani,
    distribution_metrics_report,
    energy_score,
    ensemble_mixture,
    hpd_coverage,
    hpd_level,
    kolmogorov_smirnov_uniform_statistic,
    nll,
    pinball,
    pit,
    variogram_score,
    wasserstein2,
)
from .ensemble import (
    EnsembleIntervalMetrics,
    ensemble_interval_bounds,
    ensemble_interval_metrics,
    ensemble_mean,
    ensemble_statistics,
    ensemble_std,
    ensemble_variance_decomposition,
    uncertainty_decomposition,
)
from .interval import (
    Coverage,
    IntervalScore,
    IntervalWidth,
    coverage,
    interval_metrics_report,
    interval_score,
    interval_width,
)
from .multivariate import (
    MultivariateMAE,
    MultivariateRMSE,
)
from .ood import (
    EntropyScore,
    KernelDensityScore,
    MahalanobisDistance,
    TypicalityScore,
    entropy_score,
    kernel_density_score,
    mahalanobis_distance,
    ood_metrics_report,
    typicality_score,
)
from .ordinal import (
    mean_absolute_class_error,
    ordinal_accuracy,
    quadratic_weighted_kappa,
)
from .point import (
    HuberMetric,
    MedianAbsoluteDeviation,
    MedianAbsoluteError,
    NormalizedRMSE,
    OutlierFraction,
    TrimmedMeanSquaredError,
    attenuation_factor,
    huber_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_deviation,
    median_absolute_error,
    normalized_rmse,
    r2_score,
    regression_metrics_report,
    rmse,
    tail_mae,
    tail_rmse,
    trimmed_mean_squared_error,
)
from .representation import (
    frozen_readout_metrics,
    neighbour_target_gap,
    representation_geometry_report,
    target_ordering,
)
from .sbi import (
    sbc_rank_histogram,
    sbc_uniformity_pvalue,
    simulation_based_calibration_ranks,
    tarp_coverage,
)
from .tac import (
    TaskAgnosticCorrelations,
    task_agnostic_correlations,
)
from .uncertain import (
    consistency_error,
    noisy_target_gaussian_nll,
    pseudo_label_acceptance_rate,
    uncertain_gt_metrics_report,
)

__all__ = [
    "frozen_readout_metrics",
    # Simulation-based inference calibration (SBC / TARP)
    "simulation_based_calibration_ranks",
    "sbc_rank_histogram",
    "sbc_uniformity_pvalue",
    "tarp_coverage",
    # Censored
    "censoring_rate",
    "observed_mae",
    "concordance_index",
    "interval_overlap_rate",
    # Distribution
    "ContinuousRankedProbabilityScore",
    "DawidSebastianiScore",
    "EnergyScore",
    "NLLScore",
    "PinballScore",
    "VariogramScore",
    "conditional_density_estimation_loss",
    "crps",
    "dawid_sebastiani",
    "distribution_metrics_report",
    "energy_score",
    "ensemble_mixture",
    "hpd_coverage",
    "hpd_level",
    "kolmogorov_smirnov_uniform_statistic",
    "nll",
    "pinball",
    "pit",
    "pit_cvm",
    "variogram_score",
    "wasserstein2",
    "paired_bootstrap_ci",
    "block_bootstrap_ci",
    "block_bootstrap_indices",
    # Decision
    "RiskCoverageCurve",
    "RejectionPolicy",
    "risk_coverage_curve",
    # Ensemble
    "EnsembleIntervalMetrics",
    "ensemble_interval_bounds",
    "ensemble_interval_metrics",
    "ensemble_mean",
    "ensemble_std",
    "ensemble_statistics",
    "ensemble_variance_decomposition",
    "uncertainty_decomposition",
    # Interval
    "Coverage",
    "IntervalScore",
    "IntervalWidth",
    "coverage",
    "interval_metrics_report",
    "interval_score",
    "interval_width",
    # Multivariate
    "MultivariateMAE",
    "MultivariateRMSE",
    "TaskAgnosticCorrelations",
    "task_agnostic_correlations",
    # OOD
    "EntropyScore",
    "KernelDensityScore",
    "MahalanobisDistance",
    "TypicalityScore",
    "entropy_score",
    "kernel_density_score",
    "mahalanobis_distance",
    "typicality_score",
    "ood_metrics_report",
    # Ordinal
    "ordinal_accuracy",
    "mean_absolute_class_error",
    "quadratic_weighted_kappa",
    # Point
    "HuberMetric",
    "MedianAbsoluteError",
    "MedianAbsoluteDeviation",
    "NormalizedRMSE",
    "OutlierFraction",
    "TrimmedMeanSquaredError",
    "attenuation_factor",
    "mean_squared_error",
    "mean_absolute_error",
    "median_absolute_error",
    "huber_loss",
    "rmse",
    "r2_score",
    "trimmed_mean_squared_error",
    "median_absolute_deviation",
    "normalized_rmse",
    "tail_mae",
    "tail_rmse",
    "regression_metrics_report",
    # Uncertain/weak ground-truth metrics
    "noisy_target_gaussian_nll",
    "consistency_error",
    "pseudo_label_acceptance_rate",
    "uncertain_gt_metrics_report",
    "neighbour_target_gap",
    "representation_geometry_report",
    "target_ordering",
]
