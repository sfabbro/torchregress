---
icon: lucide/ruler
---

# Metrics

Point, interval, distributional, calibration, ensemble and OOD scores.

```python
import torchregress.metrics
```

<!-- generated below: scripts/gen_api_pages.py -->

## Representation geometry

<small>`torchregress.metrics.representation`</small>

::: torchregress.metrics.frozen_readout_metrics
    options:
      heading_level: 3

::: torchregress.metrics.neighbour_target_gap
    options:
      heading_level: 3

::: torchregress.metrics.nmad
    options:
      heading_level: 3

::: torchregress.metrics.representation_geometry_report
    options:
      heading_level: 3

::: torchregress.metrics.target_ordering
    options:
      heading_level: 3

## Generic calibration and binned-distribution diagnostics

<small>`torchregress.metrics.density`</small>

::: torchregress.metrics.binned_cdf
    options:
      heading_level: 3

::: torchregress.metrics.crps_from_binned_cdf
    options:
      heading_level: 3

::: torchregress.metrics.paired_bootstrap_ci
    options:
      heading_level: 3

::: torchregress.metrics.block_bootstrap_ci
    options:
      heading_level: 3

::: torchregress.metrics.block_bootstrap_indices
    options:
      heading_level: 3

::: torchregress.metrics.pit_cvm
    options:
      heading_level: 3

## Sbi

<small>`torchregress.metrics.sbi`</small>

::: torchregress.metrics.simulation_based_calibration_ranks
    options:
      heading_level: 3

::: torchregress.metrics.sbc_rank_histogram
    options:
      heading_level: 3

::: torchregress.metrics.sbc_uniformity_pvalue
    options:
      heading_level: 3

::: torchregress.metrics.tarp_coverage
    options:
      heading_level: 3

## Metrics for censored and interval-censored regression tasks

<small>`torchregress.metrics.censored`</small>

::: torchregress.metrics.censoring_rate
    options:
      heading_level: 3

::: torchregress.metrics.observed_mae
    options:
      heading_level: 3

::: torchregress.metrics.concordance_index
    options:
      heading_level: 3

::: torchregress.metrics.interval_overlap_rate
    options:
      heading_level: 3

## Distribution

<small>`torchregress.metrics.distribution`</small>

::: torchregress.metrics.ContinuousRankedProbabilityScore
    options:
      heading_level: 3

::: torchregress.metrics.DawidSebastianiScore
    options:
      heading_level: 3

::: torchregress.metrics.EnergyScore
    options:
      heading_level: 3

::: torchregress.metrics.PinballMetric
    options:
      heading_level: 3

::: torchregress.metrics.VarioScore
    options:
      heading_level: 3

::: torchregress.metrics.VariogramScore
    options:
      heading_level: 3

::: torchregress.metrics.WassersteinGaussian
    options:
      heading_level: 3

::: torchregress.metrics.conditional_density_estimation_loss
    options:
      heading_level: 3

::: torchregress.metrics.continuous_ranked_probability_score
    options:
      heading_level: 3

::: torchregress.metrics.crps_from_samples
    options:
      heading_level: 3

::: torchregress.metrics.dss_score
    options:
      heading_level: 3

::: torchregress.metrics.energy_score
    options:
      heading_level: 3

::: torchregress.metrics.gaussian_nll
    options:
      heading_level: 3

::: torchregress.metrics.crps_gaussian
    options:
      heading_level: 3

::: torchregress.metrics.highest_posterior_density_coverage
    options:
      heading_level: 3

::: torchregress.metrics.highest_posterior_density_level
    options:
      heading_level: 3

::: torchregress.metrics.model_hpd_level
    options:
      heading_level: 3

::: torchregress.metrics.sample_hpd_coverage
    options:
      heading_level: 3

::: torchregress.metrics.sample_hpd_level
    options:
      heading_level: 3

::: torchregress.metrics.kolmogorov_smirnov_uniform_statistic
    options:
      heading_level: 3

::: torchregress.metrics.pinball_loss
    options:
      heading_level: 3

::: torchregress.metrics.pinball_metric
    options:
      heading_level: 3

::: torchregress.metrics.probability_integral_transform
    options:
      heading_level: 3

::: torchregress.metrics.vario_score
    options:
      heading_level: 3

::: torchregress.metrics.variogram_score
    options:
      heading_level: 3

::: torchregress.metrics.wasserstein_gaussian_p2
    options:
      heading_level: 3

::: torchregress.metrics.distribution_metrics_report
    options:
      heading_level: 3

## Decision

<small>`torchregress.metrics.decision`</small>

::: torchregress.metrics.RiskCoverageCurve
    options:
      heading_level: 3

::: torchregress.metrics.RejectionPolicy
    options:
      heading_level: 3

::: torchregress.metrics.risk_coverage_curve
    options:
      heading_level: 3

## Ensemble forecasting metrics and uncertainty decomposition

<small>`torchregress.metrics.ensemble`</small>

::: torchregress.metrics.GaussianNLLEnsemble
    options:
      heading_level: 3

::: torchregress.metrics.EnsembleIntervalMetrics
    options:
      heading_level: 3

::: torchregress.metrics.gaussian_nll_ensemble
    options:
      heading_level: 3

::: torchregress.metrics.ensemble_interval_bounds
    options:
      heading_level: 3

::: torchregress.metrics.ensemble_interval_metrics
    options:
      heading_level: 3

::: torchregress.metrics.ensemble_mean
    options:
      heading_level: 3

::: torchregress.metrics.ensemble_std
    options:
      heading_level: 3

::: torchregress.metrics.ensemble_statistics
    options:
      heading_level: 3

::: torchregress.metrics.ensemble_variance_decomposition
    options:
      heading_level: 3

::: torchregress.metrics.uncertainty_decomposition
    options:
      heading_level: 3

## Interval

<small>`torchregress.metrics.interval`</small>

::: torchregress.metrics.IntervalScore
    options:
      heading_level: 3

::: torchregress.metrics.MeanPredictionIntervalWidth
    options:
      heading_level: 3

::: torchregress.metrics.PredictionIntervalCoverageProbability
    options:
      heading_level: 3

::: torchregress.metrics.Sharpness
    options:
      heading_level: 3

::: torchregress.metrics.interval_score
    options:
      heading_level: 3

::: torchregress.metrics.sharpness
    options:
      heading_level: 3

::: torchregress.metrics.prediction_interval_coverage_probability
    options:
      heading_level: 3

::: torchregress.metrics.interval_metrics_report
    options:
      heading_level: 3

## Multivariate regression metrics for vector-valued outputs

<small>`torchregress.metrics.multivariate`</small>

::: torchregress.metrics.MultivariateMAE
    options:
      heading_level: 3

::: torchregress.metrics.MultivariateRMSE
    options:
      heading_level: 3

## Tac

<small>`torchregress.metrics.tac`</small>

::: torchregress.metrics.TaskAgnosticCorrelations
    options:
      heading_level: 3

::: torchregress.metrics.task_agnostic_correlations
    options:
      heading_level: 3

## Ood

<small>`torchregress.metrics.ood`</small>

::: torchregress.metrics.EntropyScore
    options:
      heading_level: 3

::: torchregress.metrics.KernelDensityScore
    options:
      heading_level: 3

::: torchregress.metrics.MahalanobisDistance
    options:
      heading_level: 3

::: torchregress.metrics.TypicalityScore
    options:
      heading_level: 3

::: torchregress.metrics.entropy_score
    options:
      heading_level: 3

::: torchregress.metrics.kernel_density_score
    options:
      heading_level: 3

::: torchregress.metrics.mahalanobis_distance
    options:
      heading_level: 3

::: torchregress.metrics.typicality_score
    options:
      heading_level: 3

::: torchregress.metrics.ood_metrics_report
    options:
      heading_level: 3

## Ordinal regression metrics for ordered class targets

<small>`torchregress.metrics.ordinal`</small>

::: torchregress.metrics.ordinal_accuracy
    options:
      heading_level: 3

::: torchregress.metrics.mean_absolute_class_error
    options:
      heading_level: 3

::: torchregress.metrics.quadratic_weighted_kappa
    options:
      heading_level: 3

## Point prediction metrics for regression evaluation

<small>`torchregress.metrics.point`</small>

::: torchregress.metrics.HuberMetric
    options:
      heading_level: 3

::: torchregress.metrics.MedianAbsoluteError
    options:
      heading_level: 3

::: torchregress.metrics.MedianAbsoluteDeviation
    options:
      heading_level: 3

::: torchregress.metrics.NormalizedMedianAbsoluteDeviation
    options:
      heading_level: 3

::: torchregress.metrics.NormalizedRMSE
    options:
      heading_level: 3

::: torchregress.metrics.OutlierFraction
    options:
      heading_level: 3

::: torchregress.metrics.TrimmedMeanSquaredError
    options:
      heading_level: 3

::: torchregress.metrics.attenuation_factor
    options:
      heading_level: 3

::: torchregress.metrics.mean_squared_error
    options:
      heading_level: 3

::: torchregress.metrics.mean_absolute_error
    options:
      heading_level: 3

::: torchregress.metrics.median_absolute_error
    options:
      heading_level: 3

::: torchregress.metrics.huber_loss
    options:
      heading_level: 3

::: torchregress.metrics.rmse
    options:
      heading_level: 3

::: torchregress.metrics.r2_score
    options:
      heading_level: 3

::: torchregress.metrics.trimmed_mean_squared_error
    options:
      heading_level: 3

::: torchregress.metrics.median_absolute_deviation
    options:
      heading_level: 3

::: torchregress.metrics.normalized_rmse
    options:
      heading_level: 3

::: torchregress.metrics.tail_mae
    options:
      heading_level: 3

::: torchregress.metrics.tail_rmse
    options:
      heading_level: 3

::: torchregress.metrics.regression_metrics_report
    options:
      heading_level: 3

## Metrics for uncertain/weak ground-truth workflows

<small>`torchregress.metrics.uncertain`</small>

::: torchregress.metrics.noisy_target_gaussian_nll
    options:
      heading_level: 3

::: torchregress.metrics.consistency_error
    options:
      heading_level: 3

::: torchregress.metrics.pseudo_label_acceptance_rate
    options:
      heading_level: 3

::: torchregress.metrics.uncertain_gt_metrics_report
    options:
      heading_level: 3
