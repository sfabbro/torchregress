---
icon: lucide/arrow-right-left
---

# Coming from MAPIE

MAPIE wraps a scikit-learn estimator; torchregress conformal predictors work
on predictions, so the model can be a network, a gradient-boosted tree or
anything else. Side-by-side code is in the [Cookbook](../cookbook.md#intervals-with-guaranteed-coverage).

## What is different

| | MAPIE 1.x | torchregress |
|:--|:--|:--|
| Input to calibration | the estimator and `X_cal, y_cal` | predictions on the calibration rows and `y_cal` |
| Level | `confidence_level=0.9` | `alpha=0.1` (miscoverage) |
| Calibrate | `conformalize(X_cal, y_cal)` | `calibrate(pred_cal, y_cal)` |
| Predict | `predict_interval(X)` returns `(y_pred, intervals[n, 2, k])` | `predict_interval(pred)` returns `(lower, upper)`, each shaped like the target |
| Several levels at once | `confidence_level=[0.8, 0.9]` | one predictor per level |
| Groups | not in the split API | `groups=` on `calibrate` and `predict_interval` (Mondrian) |
| Covariate shift | not in the split API | `weights=` on `calibrate`, `test_weights=` on `predict_interval` |
| Several targets | one model per target | [`MultiTargetConformal`][torchregress.conformal.MultiTargetConformal], joint regions in [`torchregress.joint`](../guide/joint-regression.md) |
| Data types | NumPy, float64 | torch tensors, any float dtype |

The threshold is the same finite-sample quantile in both
([C1](../math/conformal.md#eq-conformal-quantile)), so on the same scores the
intervals agree; the [parity benchmark](../benchmarks/parity.md) checks this.

## Name map

| MAPIE | torchregress |
|:--|:--|
| `SplitConformalRegressor` | [`SplitConformal`][torchregress.conformal.SplitConformal] |
| `SplitConformalRegressor(conformity_score="residual_normalized")` | `SplitConformal(normalize_fn=...)` |
| `ConformalizedQuantileRegressor` | [`CQR`][torchregress.conformal.CQR] |
| `CrossConformalRegressor(method="plus")` | [`CVPlus`][torchregress.conformal.CVPlus] |
| `JackknifeAfterBootstrapRegressor` | [`EnsembleBatchCP`][torchregress.conformal.EnsembleBatchCP] |
| `mapie.metrics.regression.regression_coverage_score` | [`prediction_interval_coverage_probability`][torchregress.metrics.prediction_interval_coverage_probability] |
| `regression_mean_width_score` | [`MeanPredictionIntervalWidth`][torchregress.metrics.MeanPredictionIntervalWidth] |

## What MAPIE has no equivalent for

Density-based and distributional conformal
([`DensityConformal`][torchregress.conformal.DensityConformal],
[`DistributionalConformal`][torchregress.conformal.DistributionalConformal]),
local and Mondrian conformal, conformal training
([`ConformalLoss`][torchregress.losses.ConformalLoss]), drift-budgeted
thresholds and joint regions over several targets.
