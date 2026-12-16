---
icon: lucide/shapes
---

# Losses: special targets

Censored, ordinal and count targets.

```python
import torchregress.losses
```

<!-- generated below: scripts/gen_api_pages.py -->

## Censored and interval-censored regression losses

<small>`torchregress.losses.censored`</small>

::: torchregress.losses.AFTLoss
    options:
      heading_level: 3

::: torchregress.losses.CensoredGaussianNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.CensoredQuantileLoss
    options:
      heading_level: 3

## Ordinal regression losses for ordered discrete targets

<small>`torchregress.losses.ordinal`</small>

::: torchregress.losses.CumulativeLinkLoss
    options:
      heading_level: 3

::: torchregress.losses.OrdinalCrossEntropyLoss
    options:
      heading_level: 3

## Poisson regression loss functions

<small>`torchregress.losses.poisson`</small>

::: torchregress.losses.NegativeBinomialNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.PoissonDevianceLoss
    options:
      heading_level: 3

::: torchregress.losses.PoissonLikelihoodRatioLoss
    options:
      heading_level: 3

::: torchregress.losses.ZeroInflatedPoissonNLLLoss
    options:
      heading_level: 3

## Tweedie distribution loss functions for regression

<small>`torchregress.losses.tweedie`</small>

::: torchregress.losses.CompoundPoissonLoss
    options:
      heading_level: 3

::: torchregress.losses.GammaLoss
    options:
      heading_level: 3

::: torchregress.losses.InverseGaussianLoss
    options:
      heading_level: 3

::: torchregress.losses.TweedieLoss
    options:
      heading_level: 3

::: torchregress.losses.tweedie_loss
    options:
      heading_level: 3

## Poisson-Gaussian losses

<small>`torchregress.losses.poisson_gaussian`</small>

::: torchregress.losses.EnhancedPoissonGaussianContaminationMixtureLoss
    options:
      heading_level: 3

::: torchregress.losses.PoissonGaussianLikelihoodRatioLoss
    options:
      heading_level: 3

::: torchregress.losses.PoissonGaussianLoss
    options:
      heading_level: 3

::: torchregress.losses.PoissonGaussianContaminationMixtureLoss
    options:
      heading_level: 3
