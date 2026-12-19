---
icon: lucide/layers
---

# Ensembles and Bayesian

Deep ensembles, MC dropout, SWAG, Laplace, BNN, combiners and stacking weights.

```python
import torchregress.ensemble
```

<!-- generated below: scripts/gen_api_pages.py -->

## Base classes for ensemble models

<small>`torchregress.ensemble.base`</small>

::: torchregress.ensemble.BaseEnsembleModel
    options:
      heading_level: 3

::: torchregress.ensemble.EnsembleFitConfig
    options:
      heading_level: 3

## Custom neural network layers for ensemble models

<small>`torchregress.ensemble.layers`</small>

::: torchregress.ensemble.BatchEnsembleLinear
    options:
      heading_level: 3

## Ensemble model implementations

<small>`torchregress.ensemble.models`</small>

::: torchregress.ensemble.HeteroscedasticEnsembleModel
    options:
      heading_level: 3

::: torchregress.ensemble.BatchEnsembleMLPBackbone
    options:
      heading_level: 3

::: torchregress.ensemble.BinnedPDFEnsembleModel
    options:
      heading_level: 3

::: torchregress.ensemble.CumulativeLinkEnsembleModel
    options:
      heading_level: 3

::: torchregress.ensemble.MDNEnsembleModel
    options:
      heading_level: 3

::: torchregress.ensemble.RandomPartitionEnsembleModel
    options:
      heading_level: 3

::: torchregress.ensemble.HeteroscedasticBatchEnsembleModel
    options:
      heading_level: 3

## Packed

<small>`torchregress.ensemble.packed`</small>

::: torchregress.ensemble.BatchEnsembleRegressor
    options:
      heading_level: 3

::: torchregress.ensemble.BatchEnsembleOutput
    options:
      heading_level: 3

## Combiners

<small>`torchregress.ensemble.combiners`</small>

::: torchregress.ensemble.SoftmaxModelCombiner
    options:
      heading_level: 3

::: torchregress.ensemble.StackingEnsemble
    options:
      heading_level: 3

## Density

<small>`torchregress.ensemble.density`</small>

::: torchregress.ensemble.DensityEnsemble
    options:
      heading_level: 3

## Stacking weights of a linear pool

<small>`torchregress.ensemble.stacking`</small>

::: torchregress.ensemble.stacking_weights
    options:
      heading_level: 3

## Swag

<small>`torchregress.ensemble.swag`</small>

::: torchregress.ensemble.SWAG
    options:
      heading_level: 3

::: torchregress.ensemble.MultiSWAG
    options:
      heading_level: 3

## Laplace

<small>`torchregress.ensemble.laplace`</small>

::: torchregress.ensemble.FullNetworkLaplace
    options:
      heading_level: 3

## Snapshot

<small>`torchregress.ensemble.snapshot`</small>

::: torchregress.ensemble.SnapshotEnsemble
    options:
      heading_level: 3

## Gaussian head outputs

<small>`torchregress.utils.gaussian_output`</small>

::: torchregress.ensemble.parse_heteroscedastic_output
    options:
      heading_level: 3

## MC-Dropout for uncertainty estimation in neural networks

<small>`torchregress.ensemble.mc_dropout`</small>

::: torchregress.ensemble.MCDropoutWrapper
    options:
      heading_level: 3

::: torchregress.ensemble.enable_dropout
    options:
      heading_level: 3

## Bayesian Neural Networks for uncertainty estimation

<small>`torchregress.ensemble.bnn`</small>

::: torchregress.ensemble.VariationalLinear
    options:
      heading_level: 3

::: torchregress.ensemble.BayesianNeuralNetwork
    options:
      heading_level: 3

::: torchregress.ensemble.HeteroscedasticBNN
    options:
      heading_level: 3
