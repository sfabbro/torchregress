---
icon: lucide/sigma
---

# Inference

Prediction-powered inference, orthogonal estimating equations, likelihood and Neyman sets.

```python
import torchregress.inference
```

<!-- generated below: scripts/gen_api_pages.py -->

## Orthogonal

<small>`torchregress.inference.orthogonal`</small>

::: torchregress.inference.OrthogonalEstimate
    options:
      heading_level: 3

::: torchregress.inference.median_heuristic_bandwidth
    options:
      heading_level: 3

::: torchregress.inference.naive_linear_estimate
    options:
      heading_level: 3

::: torchregress.inference.orthogonal_partially_linear
    options:
      heading_level: 3

::: torchregress.inference.random_fourier_features
    options:
      heading_level: 3

## Prediction-powered inference utilities

<small>`torchregress.inference.ppi`</small>

::: torchregress.inference.PPIConfig
    options:
      heading_level: 3

::: torchregress.inference.ppi_calibrated_mean_ci
    options:
      heading_level: 3

::: torchregress.inference.ppi_mean_ci
    options:
      heading_level: 3

::: torchregress.inference.ppi_pp_mean_ci
    options:
      heading_level: 3

::: torchregress.inference.ppi_quantile_ci
    options:
      heading_level: 3

::: torchregress.inference.ppi_ols_ci
    options:
      heading_level: 3

::: torchregress.inference.ppi_diagnostics
    options:
      heading_level: 3

## Ppi ee

<small>`torchregress.inference.ppi_ee`</small>

::: torchregress.inference.EstimatingEquationPPI
    options:
      heading_level: 3

::: torchregress.inference.PPIEstimate
    options:
      heading_level: 3

::: torchregress.inference.PPIRegion
    options:
      heading_level: 3

::: torchregress.inference.block_folds
    options:
      heading_level: 3

::: torchregress.inference.cross_fit_predict
    options:
      heading_level: 3

## Ppi distribution

<small>`torchregress.inference.ppi_distribution`</small>

::: torchregress.inference.DistributionEstimate
    options:
      heading_level: 3

::: torchregress.inference.DistributionPPI
    options:
      heading_level: 3

::: torchregress.inference.cross_fit_density_ratio
    options:
      heading_level: 3

::: torchregress.inference.grid_expectation
    options:
      heading_level: 3

## Posterior reweighting from estimated likelihood ratios

<small>`torchregress.inference.ratio`</small>

::: torchregress.inference.posterior_log_weights
    options:
      heading_level: 3

::: torchregress.inference.effective_sample_size
    options:
      heading_level: 3

::: torchregress.inference.grid_log_posterior
    options:
      heading_level: 3

::: torchregress.inference.maximum_likelihood_estimate
    options:
      heading_level: 3

## Marginal ratio

<small>`torchregress.inference.marginal_ratio`</small>

::: torchregress.inference.MarginalRatioEstimator
    options:
      heading_level: 3

::: torchregress.inference.RatioPosterior
    options:
      heading_level: 3

## Wifi

<small>`torchregress.inference.wifi`</small>

::: torchregress.inference.MixtureFractionEstimate
    options:
      heading_level: 3

::: torchregress.inference.WifiRatioEnsemble
    options:
      heading_level: 3

## Likelihood

<small>`torchregress.inference.likelihood`</small>

::: torchregress.inference.ProfileInterval
    options:
      heading_level: 3

::: torchregress.inference.ScoreMaximum
    options:
      heading_level: 3

::: torchregress.inference.flow_score
    options:
      heading_level: 3

::: torchregress.inference.likelihood_ratio_statistic
    options:
      heading_level: 3

::: torchregress.inference.maximize_score
    options:
      heading_level: 3

::: torchregress.inference.profile_interval
    options:
      heading_level: 3

::: torchregress.inference.ratio_classifier_score
    options:
      heading_level: 3

::: torchregress.inference.wilks_threshold
    options:
      heading_level: 3

## Neyman

<small>`torchregress.inference.neyman`</small>

::: torchregress.inference.BinnedCoverage
    options:
      heading_level: 3

::: torchregress.inference.CriticalValueRegressor
    options:
      heading_level: 3

::: torchregress.inference.NeymanConfidenceSet
    options:
      heading_level: 3

::: torchregress.inference.SmoothCoverage
    options:
      heading_level: 3

::: torchregress.inference.binned_conditional_coverage
    options:
      heading_level: 3

::: torchregress.inference.smooth_conditional_coverage
    options:
      heading_level: 3

## Waldo

<small>`torchregress.inference.waldo`</small>

::: torchregress.inference.WaldoConformal
    options:
      heading_level: 3

::: torchregress.inference.WaldoCriticalValueRegressor
    options:
      heading_level: 3

::: torchregress.inference.WaldoDensityConformal
    options:
      heading_level: 3

::: torchregress.inference.WaldoPosteriorCalibrator
    options:
      heading_level: 3

::: torchregress.inference.waldo_statistic
    options:
      heading_level: 3
