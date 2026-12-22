# Metrics

Every metric is a function that takes the prediction first and the target second, and returns a
tensor.

```python
import torch
from torch.distributions import Normal

from torchregress.metrics import coverage, crps, report, rmse

torch.manual_seed(0)
x = torch.randn(1000)
y = x + torch.randn(1000)
pred = Normal(x, 1.2)  # a predictive distribution, a little too wide

print(rmse(pred.mean, y), crps(pred, y), coverage(pred, y, alpha=0.1))
print(report(pred, y))  # every score that applies, as floats
```

| Prediction | Pass | Metrics |
|:--|:--|:--|
| Point | a tensor | [`mse`][torchregress.metrics.mse], [`rmse`][torchregress.metrics.rmse], [`mae`][torchregress.metrics.mae], [`r2`][torchregress.metrics.r2], [`bias`][torchregress.metrics.bias], [`nmad`][torchregress.metrics.nmad], [`outlier_fraction`][torchregress.metrics.outlier_fraction] ([more](point.md)) |
| Interval | `(lower, upper)` or a distribution | [`coverage`][torchregress.metrics.coverage], [`interval_width`][torchregress.metrics.interval_width], [`interval_score`][torchregress.metrics.interval_score] ([more](interval.md)) |
| Distribution | a `torch.distributions.Distribution` | [`nll`][torchregress.metrics.nll], [`crps`][torchregress.metrics.crps], [`pinball`][torchregress.metrics.pinball]; several targets: [`energy_score`][torchregress.metrics.energy_score], [`variogram_score`][torchregress.metrics.variogram_score] ([more](distribution.md)) |
| Is it calibrated? | a distribution | [`pit`][torchregress.metrics.pit], [`calibration_error`][torchregress.metrics.calibration_error], [`hpd_coverage`][torchregress.metrics.hpd_coverage], [`tarp_level`][torchregress.metrics.tarp_level], [`sbc_ranks`][torchregress.metrics.sbc_ranks] ([more](calibration.md)) |
| Is the uncertainty useful? | members, or a score per row | [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition], [`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve], [`mahalanobis_distance`][torchregress.metrics.mahalanobis_distance] ([more](uncertainty.md)) |
| Frozen features | a feature matrix | [`representation_geometry_report`][torchregress.metrics.representation_geometry_report] ([more](representation.md)) |

Draws, quantiles and binned densities are distributions too: wrap them in
[`Empirical`][torchregress.distributions.Empirical],
[`QuantileDistribution`][torchregress.distributions.QuantileDistribution] or
[`Histogram`][torchregress.distributions.Histogram].

## Conventions

- `mask` (`True` = scored) and `weights` work as in the losses. With scores $s_i$, the mean is
  $\sum_i w_i m_i s_i / \sum_i w_i m_i$. Both align on the leading axes, so `[N]` weights apply to
  `[N, D]` targets.
- `reduction="none"` gives one score per row; `"sum"` and `"mean"` reduce them.
- `alpha` is the miscoverage rate: `alpha=0.1` is a 90% interval.
- Shapes `[N]` and `[N, 1]` match. Nothing else broadcasts, so a `[N, 1]` prediction is never
  scored against every one of `N` targets.
- A score is exact when the distribution allows it. Otherwise it needs `n_samples=` draws, and says
  so instead of sampling silently.

To average a metric over batches, feed the per-row scores to a running mean, such as
`torchmetrics.MeanMetric`: see [coming from torchmetrics](../getting-started/coming-from-torchmetrics.md).

## Which score to report

A score $S(F, y)$ is *proper* when the true distribution $G$ has the best expected score,
$\mathbb E_{Y \sim G}\,S(G, Y) \le \mathbb E_{Y \sim G}\,S(F, Y)$ for every forecast $F$, and
*strictly proper* when nothing else reaches it (Gneiting & Raftery 2007). Compare models with a
proper score: NLL or CRPS for distributions, the interval score for intervals, squared error for
means. Use the others to say *why* one is better.

- One target: CRPS, in the units of the target and robust to a few bad rows, or NLL, which punishes
  confident mistakes hard. Add [`calibration_error`][torchregress.metrics.calibration_error] and the
  coverage of an interval.
- Several targets: the energy score with the variogram score, which sees wrong correlations better.
- Coverage means little without width: an infinite interval covers everything.
- Point scores say nothing about the uncertainty.

## Error bars

Rows that share a sky patch, a field or a subject are not independent, and resampling single rows
then understates the error. [`block_bootstrap_ci`][torchregress.metrics.block_bootstrap_ci] draws the
$B$ block labels with replacement, keeps every row of each drawn block, and reports the percentile
interval $[Q_{\alpha/2}(T^*), Q_{1-\alpha/2}(T^*)]$ and the standard error of any statistic $T$. The
default is a 68% interval. Return a difference to compare two models on the same draws.

```python
from torchregress.metrics import block_bootstrap_ci

fields = torch.arange(1000) // 25  # 40 fields of 25 objects
a = crps(pred, y, reduction="none")
b = crps(Normal(x, 1.0), y, reduction="none")
out = block_bootstrap_ci(lambda rows: (a - b)[rows].mean(), fields, n_boot=500, seed=0)
print(out["value"], out["lower"], out["upper"])  # the second model is better
```

For independent rows, pass one block per row. The interval covers the choice of test rows, not
retraining, and it needs tens of blocks.

## References

| # | Reference |
|:-:|:----------|
| 1 | Gneiting, T. & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). *JASA* 102, 359–378. |
| 2 | Davison, A. C. & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press (cluster resampling, §3.8). |
| 3 | Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17, 1217–1241. |
