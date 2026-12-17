---
icon: lucide/wrench
---

# Utilities

Target transforms, bases, augmentation and propensity weights.

```python
import torchregress.utils
```

## Setup checks

Two helpers that live in submodules rather than the package namespace.

::: torchregress.health.check_health
    options:
      heading_level: 3

::: torchregress.utils.tensor_ops.float_dtype
    options:
      heading_level: 3

<!-- generated below: scripts/gen_api_pages.py -->

## Bases

<small>`torchregress.utils.bases`</small>

::: torchregress.utils.CDFBasis
    options:
      heading_level: 3

::: torchregress.utils.HistogramBasis
    options:
      heading_level: 3

::: torchregress.utils.LinearSplineBasis
    options:
      heading_level: 3

## Bspline

<small>`torchregress.utils.bspline`</small>

::: torchregress.utils.BSplineDensityBasis
    options:
      heading_level: 3

## Data augmentation utilities

<small>`torchregress.utils.augment`</small>

::: torchregress.utils.Augmentation
    options:
      heading_level: 3

::: torchregress.utils.Adversarial
    options:
      heading_level: 3

::: torchregress.utils.EnsemblePerturbationAugmenter
    options:
      heading_level: 3

## Utilities for ordinal / ordered-target regression

<small>`torchregress.utils.ordinal`</small>

::: torchregress.utils.cumulative_probs_to_pmf
    options:
      heading_level: 3

::: torchregress.utils.cumulative_logits_to_pmf
    options:
      heading_level: 3

::: torchregress.utils.ordinal_predict
    options:
      heading_level: 3

::: torchregress.utils.CORALHead
    options:
      heading_level: 3

## Propensity

<small>`torchregress.utils.propensity`</small>

::: torchregress.utils.ipw_weights
    options:
      heading_level: 3

## PyTorch compatibility utilities

<small>`torchregress.utils.pytorch_compat`</small>

::: torchregress.utils.set_all_seeds
    options:
      heading_level: 3

## Utilities for semi-supervised regression workflows

<small>`torchregress.utils.semisupervised`</small>

::: torchregress.utils.generate_pseudo_labels
    options:
      heading_level: 3

::: torchregress.utils.update_ema_teacher_
    options:
      heading_level: 3

## Target-space transforms for regression workflows

<small>`torchregress.utils.transform`</small>

::: torchregress.utils.TargetTransform
    options:
      heading_level: 3

::: torchregress.utils.IdentityTransform
    options:
      heading_level: 3

::: torchregress.utils.LogTransform
    options:
      heading_level: 3

::: torchregress.utils.BoxCoxTransform
    options:
      heading_level: 3

::: torchregress.utils.SqrtTransform
    options:
      heading_level: 3

::: torchregress.utils.YeoJohnsonTransform
    options:
      heading_level: 3

::: torchregress.utils.make_target_transform
    options:
      heading_level: 3
