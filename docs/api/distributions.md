---
icon: lucide/chart-area
---

# Distributions

Predictive distributions that losses and metrics accept (draws, quantiles, histograms, flexible-shape families), operators that compose them, their prediction intervals, and tables that store them.

```python
import torch
from torch.distributions import Normal
from torchregress.distributions import censor, convolve, from_table, interval, to_table, tree_map
from torchregress.metrics import nll

pred = Normal(torch.zeros(4), torch.ones(4))            # what a model returns
limit = torch.tensor([-1.0, -float("inf"), 0.5, -float("inf")])
y = torch.tensor([-1.0, 0.3, 0.5, -0.2])                # rows 0 and 2: upper limits
noisy = convolve(pred, Normal(0.0, 0.5))                # known label noise
loss = nll(censor(noisy, low=limit), y)                 # Tobit with deconvolution

lo, hi = interval(noisy, alpha=0.1)                     # 90% prediction interval
first_two = tree_map(lambda t: t[:2], pred)             # any distribution is a pytree
columns, meta = to_table(pred, "quantiles", levels=[0.16, 0.5, 0.84])
back = from_table(columns, meta)                        # a QuantileDistribution
```

The math is in [Special targets](../math/special.md) (censoring, truncation,
convolution) and [Scoring rules](../math/scores.md#eq-crps-censored).

<!-- generated below: scripts/gen_api_pages.py -->

## Families

<small>`torchregress.distributions.families`</small>

::: torchregress.distributions.GEV
    options:
      heading_level: 3

::: torchregress.distributions.AsymmetricLaplace
    options:
      heading_level: 3

::: torchregress.distributions.JohnsonSU
    options:
      heading_level: 3

::: torchregress.distributions.SinhArcsinh
    options:
      heading_level: 3

::: torchregress.distributions.SkewNormal
    options:
      heading_level: 3

::: torchregress.distributions.SkewT
    options:
      heading_level: 3

::: torchregress.distributions.ZeroInflatedPoisson
    options:
      heading_level: 3

## Empirical

<small>`torchregress.distributions.empirical`</small>

::: torchregress.distributions.Empirical
    options:
      heading_level: 3

::: torchregress.distributions.Histogram
    options:
      heading_level: 3

::: torchregress.distributions.QuantileDistribution
    options:
      heading_level: 3

## Batched mixtures of multivariate Student-t distributions

<small>`torchregress.distributions.student_t_mixture`</small>

::: torchregress.distributions.StudentTMixture
    options:
      heading_level: 3

## Operators: mixture, convolve, censor, truncate, marginal

<small>`torchregress.distributions.operators`</small>

::: torchregress.distributions.censor
    options:
      heading_level: 3

::: torchregress.distributions.convolve
    options:
      heading_level: 3

::: torchregress.distributions.marginal
    options:
      heading_level: 3

::: torchregress.distributions.mixture
    options:
      heading_level: 3

::: torchregress.distributions.truncate
    options:
      heading_level: 3

## Prediction intervals

<small>`torchregress.distributions.intervals`</small>

::: torchregress.distributions.contains
    options:
      heading_level: 3

::: torchregress.distributions.interval
    options:
      heading_level: 3

## Distributions as pytrees

<small>`torchregress.distributions.pytree`</small>

::: torchregress.distributions.tree_map
    options:
      heading_level: 3

## Distributions as tables

<small>`torchregress.distributions.table`</small>

::: torchregress.distributions.from_table
    options:
      heading_level: 3

::: torchregress.distributions.to_table
    options:
      heading_level: 3

## Closed-form CRPS per distribution type

<small>`torchregress.distributions.crps`</small>

::: torchregress.distributions.crps_closed_form
    options:
      heading_level: 3

::: torchregress.distributions.crps_from_draws
    options:
      heading_level: 3

::: torchregress.distributions.register_crps
    options:
      heading_level: 3
