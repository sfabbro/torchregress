---
icon: lucide/arrow-right-left
---

# Coming from torchmetrics

torchregress metrics follow torchmetrics: prediction first, truth second, and
the class-based metrics are `torchmetrics.Metric` subclasses with
`update`, `compute` and `reset`, so they work in Lightning and in distributed
runs. What torchregress adds are the probabilistic scores.

## What is different

| | torchmetrics | torchregress |
|:--|:--|:--|
| Argument order | `(preds, target)` | `(y_pred, y_true)`, the same |
| Functional form | `torchmetrics.functional.mean_squared_error` | `torchregress.metrics.mean_squared_error` |
| Module form | `MeanSquaredError()` | classes such as [`IntervalScore`][torchregress.metrics.IntervalScore], [`EnergyScore`][torchregress.metrics.EnergyScore] |
| What a prediction is | a point, or ensemble draws for CRPS | a point, distribution parameters, quantiles, intervals or draws, depending on the score |
| Interval metrics | none | coverage, width, interval score, Winkler |
| Calibration | none for regression | PIT, calibration error, reliability diagrams |

## Name map

| torchmetrics | torchregress |
|:--|:--|
| `MeanSquaredError(squared=False)` | [`rmse`][torchregress.metrics.rmse] |
| `MeanAbsoluteError` | [`mean_absolute_error`][torchregress.metrics.mean_absolute_error] |
| `R2Score` | [`r2_score`][torchregress.metrics.r2_score] (wraps it) |
| `NormalizedRootMeanSquaredError` | [`NormalizedRMSE`][torchregress.metrics.NormalizedRMSE] |
| `ContinuousRankedProbabilityScore` (ensemble draws) | [`crps_from_samples`][torchregress.metrics.crps_from_samples]; closed form for a Gaussian with [`crps_gaussian`][torchregress.metrics.crps_gaussian] |
| `TweedieDevianceScore` | [`TweedieLoss`][torchregress.losses.TweedieLoss] as a loss |

## Only in torchregress

Energy and variogram scores for several targets, the Dawid-Sebastiani score,
interval score and coverage, PIT and calibration error, out-of-distribution
scores, ensemble decompositions, and metrics for censored and ordinal targets.
All are listed in the [Metrics API](../api/metrics.md); the definitions are in
[Scoring rules](../math/scores.md).
