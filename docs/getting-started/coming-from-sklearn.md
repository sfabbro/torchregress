---
icon: lucide/arrow-right-left
---

# Coming from scikit-learn

What changes besides the calls. Side-by-side code for each task is in the
[Cookbook](../cookbook.md).

## What is different

| | scikit-learn | torchregress |
|:--|:--|:--|
| Metric argument order | `metric(y_true, y_pred)` | `metric(y_pred, y_true)`, like torch losses and torchmetrics |
| Data | NumPy arrays | torch tensors; NumPy arrays are accepted by metrics and the sklearn-style wrappers |
| Target shape | `(n,)` | `(n,)` or `(n, d)`; heads usually return `(n, 1)` for one target |
| A model | an estimator with `fit` / `predict` | an `nn.Module` you train in your own loop; [`ConformalRegressor`][torchregress.estimators.ConformalRegressor] wraps any fitted model for arrays in, intervals out |
| A loss | fixed by the estimator (`loss="quantile"`) | any `nn.Module` from `torchregress.losses`, called in your training loop |
| Several quantiles | one model per level | one head, `MultiQuantileLoss([0.05, 0.5, 0.95])` |
| Sample weights | `sample_weight=` | `weights=` on losses; `sample_weight=` on point metrics for now |
| Missing targets | drop the rows | `mask=` on every loss: masked entries contribute zero |
| Return values | floats | tensors (0-dim after a mean); `float(...)` gives the number |

!!! warning "Argument order is the trap"
    `r2_score(y_true, y_pred)` and `r2_score(y_pred, y_true)` give different
    numbers, and neither raises. When porting, swap the arguments of every
    metric call.

## Name map

| scikit-learn | torchregress |
|:--|:--|
| `mean_squared_error(y, p)` | [`mean_squared_error(p, y)`][torchregress.metrics.mean_squared_error] |
| `root_mean_squared_error(y, p)` | [`rmse(p, y)`][torchregress.metrics.rmse] |
| `mean_absolute_error(y, p)` | [`mean_absolute_error(p, y)`][torchregress.metrics.mean_absolute_error] |
| `median_absolute_error(y, p)` | [`median_absolute_error(p, y)`][torchregress.metrics.median_absolute_error] |
| `r2_score(y, p)` | [`r2_score(p, y)`][torchregress.metrics.r2_score] |
| `mean_pinball_loss(y, q, alpha=a)` | [`QuantileLoss(quantile=a)(q, y)`][torchregress.losses.QuantileLoss] |
| `HuberRegressor` | a network trained with [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] |
| `GradientBoostingRegressor(loss="quantile")` | a network trained with [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss] |
| `TransformedTargetRegressor` | [`TransformedTargetLoss`][torchregress.losses.TransformedTargetLoss] |
| `IsotonicRegression` for recalibration | [`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator] |
| `MLPRegressor` | an `nn.Sequential` MLP and a short training loop, as in the [Cookbook](../cookbook.md#fit-a-point-model) |

## What scikit-learn has no equivalent for

Predictive distributions (Gaussian, Student-t, mixtures, flows) with proper
scores; conformal intervals ([Coming from MAPIE](coming-from-mapie.md));
censored, ordinal and count likelihoods; ensembles with an
aleatoric/epistemic split; joint distributions over several targets.
