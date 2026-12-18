# WALDO: Wald Confidence Regions

> ← [Calibration](../methods/calibration.md) | [Conformal Prediction](../losses/conformal.md) →

WALDO (Masserano et al., AISTATS 2023) constructs confidence regions for a
parameter from a conditional mean and covariance estimator.  It replaces the
classical Wald statistic's MLE and variance with predictive moments:

$$
\tau(y_0 \mid x)
=(\hat\mu(x)-y_0)^T\hat\Sigma(x)^{-1}(\hat\mu(x)-y_0).
$$

The confidence set for the observed $x$ is the Neyman inversion

$$
\mathcal R(x)=\{y_0:\tau(y_0\mid x)\le C(y_0)\},
$$

where $C(y_0)$ is a critical value estimated by quantile regression in the
original WALDO simulator setting.  A constant $C$ is the split-conformal
special case.

## `WaldoConformal`

Fit on held-out rows, then call it on new predictions: the output is the input
distribution carrying its WALDO regions, for `contains` and `interval`.

```python
from torch.distributions import Normal
from torchregress.distributions import contains, interval
from torchregress.inference import WaldoConformal

cp = WaldoConformal(alpha=0.1).fit(Normal(mean_cal, std_cal), y_cal)
calibrated = cp(Normal(mean_test, std_test))
lower, upper = interval(calibrated)
inside = contains(calibrated, y_test)
```

- **Moments**: those of the prediction. A `Normal` (one target), an
  `Independent` (diagonal) or a `MultivariateNormal` (full covariance) give
  their own; `Empirical` draws `[S, n, d]` with `event_dims=1` give their sample
  mean and covariance; a distribution without them (a normalizing flow, a
  mixture over several targets) gives the moments of `n_samples` of its draws
  (default 256). `covariance_type="diagonal"` keeps the variance of each target
  alone.
- **Critical values**: without a model, $C$ is the split-conformal threshold of
  the calibration scores, and each region is an ellipsoid (for Gaussian
  predictions, the region of `MultivariateScoreConformal` with the Mahalanobis
  score). `critical_value_regressor` fits $C(y)$ on the calibration targets and
  scores (below); `critical_value_fn` takes an externally fitted $C$ as it is.
- **Intervals**: with a constant $C$, `interval` is the exact bounding box of
  the ellipsoid, $\hat\mu_j \pm \sqrt{C\,\hat\Sigma_{jj}}$. With $C(y)$ and a
  scalar target, it is the smallest interval that holds the region, found on a
  grid of `grid_size` points (default 500) and refined by bisection. With $C(y)$
  and vector targets it raises: the class does not manufacture per-axis
  intervals that would promise joint coverage they do not have.
- **Regions on a grid**: `contains` takes candidates with leading axes, so
  `contains(calibrated, grid[:, None, :].expand(-1, n, -1))` is `[G, n]`, one
  answer per candidate and row.

Draws stand for the posterior-estimator mode of WALDO: the conditional mean and
covariance come from predictive samples (a flow, an ensemble).

```python
from torchregress.distributions import Empirical

cp = WaldoConformal(alpha=0.1).fit(Empirical(draws_cal, event_dims=1), y_cal)  # [S, n, d]
inside = contains(cp(Empirical(draws_test, event_dims=1)), y_test)
cp = WaldoConformal(alpha=0.1, n_samples=256).fit(flow(ctx_cal), y_cal)  # draws itself
```

The moments of given draws are computed in row chunks, so no second temporary
as large as the draws is created. A distribution that WALDO draws from is
sampled for all rows at once (`n_samples` draws of each). If those draws do not
fit in memory, compute the moments over parts of the rows yourself and pass
`MultivariateNormal(mean, cov)`: only the moments of every row are needed.

It is a **calibration** layer: a bad posterior can still produce a valid but
wide region; validate empirical coverage by parameter region.

!!! warning "Regression adaptation, not the full SBI pipeline"
    The original WALDO uses simulator draws at each parameter and estimates
    conditional critical values with quantile regression.  This implementation
    uses observed calibration targets and a binned critical-value approximation
    unless you supply another regressor or `critical_value_fn`; the finite-sample
    guarantee of the constant-threshold version is split-conformal, while a
    target-dependent one depends on the quality of the critical-value regression.

## Critical-value regression without a simulator

The original WALDO critical-value function is fitted by quantile regression on
simulator draws.  When only observed calibration data are available,
`WaldoCriticalValueRegressor` fits a local quantile curve instead:

1. reduce the calibration features (usually the candidate target) to a scalar
   key;
2. split the key into quantile bins;
3. estimate the $(1-\alpha)$ quantile of the Wald statistic in each bin;
4. interpolate between bin centers, falling back to the global split-conformal
   quantile for sparse bins.

```python
from torchregress.inference import WaldoConformal, WaldoCriticalValueRegressor

reg = WaldoCriticalValueRegressor(alpha=0.1, n_bins=8, min_samples_per_bin=10)
cp = WaldoConformal(alpha=0.1, critical_value_regressor=reg).fit(pred_cal, y_cal)
inside = contains(cp(pred_test), y_test)
```

The regressor and `WaldoConformal` must share one `alpha`. A bin with too few
rows for `alpha` has an infinite critical value, with a warning: the region
holds every target there.

This is a **simulator-free local approximation**.  It can tighten regions where
the Wald statistic is heteroscedastic, but it does not recover WALDO's original
simulator-based conditional guarantee; validate coverage by target region.

For multi-parameter targets, learn $C(y)$ on the full target vector with the
LF2I quantile regressor instead (a single-level
`torchregress.inference.CriticalValueRegressor` has the same `fit` /
`predict_critical` interface), and check conditional coverage with its
diagnostics; see [Neyman Confidence Sets](neyman.md):

```python
from torchregress.inference import CriticalValueRegressor
from torchregress.inference import WaldoConformal

cp = WaldoConformal(alpha=0.1, critical_value_regressor=CriticalValueRegressor(0.1))
cp.fit(pred_cal, y_cal)
```

## References

| # | Reference |
|:-:|:----------|
| 1 | L. Masserano et al. ["Simulator-Based Inference with Waldo."](https://arxiv.org/abs/2205.15680) AISTATS 2023. |
| 2 | V. Vovk et al. *Algorithmic Learning in a Random World.* Springer 2005 (split conformal). |
