---
icon: lucide/chart-area
---

# Distributions

Predictive distributions that losses and metrics accept: draws, quantiles, histograms and flexible-shape families.

```python
import torchregress.distributions
```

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
