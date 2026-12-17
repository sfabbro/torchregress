---
icon: lucide/cog
---

# Algorithms

IRLS, measurement-error correction, Bayesian heads and robust optimisation.

```python
import torchregress.algorithms
```

<!-- generated below: scripts/gen_api_pages.py -->

## Improved Variational Online Newton (IVON) optimizer

<small>`torchregress.algorithms.ivon`</small>

::: torchregress.algorithms.IVON
    options:
      heading_level: 3

## Solver-agnostic iteratively reweighted fitting

<small>`torchregress.algorithms.irls_fit`</small>

::: torchregress.algorithms.iteratively_reweighted_fit
    options:
      heading_level: 3

::: torchregress.algorithms.robust_weights
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSProblem
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSCallbacks
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSFitConfig
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSContinuationStage
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSIteration
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSFitResult
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSBreakdownError
    options:
      heading_level: 3

## Iteratively Reweighted Least Squares (IRLS) implementation

<small>`torchregress.algorithms.irls`</small>

::: torchregress.algorithms.reweight_fixed_predictions
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSConfig
    options:
      heading_level: 3

## Batched IRLS for many independent small regression problems

<small>`torchregress.algorithms.irls_batched`</small>

::: torchregress.algorithms.batched_iteratively_reweighted_fit
    options:
      heading_level: 3

::: torchregress.algorithms.BatchedIRLSProblem
    options:
      heading_level: 3

::: torchregress.algorithms.BatchedIRLSStep
    options:
      heading_level: 3

::: torchregress.algorithms.BatchedIRLSFitConfig
    options:
      heading_level: 3

::: torchregress.algorithms.BatchedIRLSFitResult
    options:
      heading_level: 3

::: torchregress.algorithms.IRLSRowStatus
    options:
      heading_level: 3

## Normal equations

<small>`torchregress.algorithms.normal_equations`</small>

::: torchregress.algorithms.solve_normal_equations
    options:
      heading_level: 3

::: torchregress.algorithms.NormalEquationsSolution
    options:
      heading_level: 3

## Regression Calibration implementation

<small>`torchregress.algorithms.rc`</small>

::: torchregress.algorithms.RegressionCalibration
    options:
      heading_level: 3

## Simulation Extrapolation (SIMEX) implementation

<small>`torchregress.algorithms.simex`</small>

::: torchregress.algorithms.SIMEX
    options:
      heading_level: 3

## Latent-input neural regression for errors-in-variables

<small>`torchregress.algorithms.latentnn`</small>

::: torchregress.algorithms.LatentNN
    options:
      heading_level: 3

## Error aware

<small>`torchregress.algorithms.error_aware`</small>

::: torchregress.algorithms.ErrorAwareFeatureEncoder
    options:
      heading_level: 3

::: torchregress.algorithms.NoiseAwareRegressor
    options:
      heading_level: 3

## Covariance pseudo-labels

<small>`torchregress.algorithms.covariance_pseudo_labels`</small>

::: torchregress.algorithms.NeighborhoodCovarianceConfig
    options:
      heading_level: 3

::: torchregress.algorithms.NeighborhoodCovariancePseudoLabeler
    options:
      heading_level: 3

## Tictac

<small>`torchregress.algorithms.tictac`</small>

::: torchregress.algorithms.TaylorInducedCovarianceHead
    options:
      heading_level: 3

## Bayesian heteroscedastic last layer

<small>`torchregress.algorithms.heteroscedastic_laplace`</small>

::: torchregress.algorithms.NaturalHeteroscedasticHead
    options:
      heading_level: 3

::: torchregress.algorithms.NaturalReparamHead
    options:
      heading_level: 3

::: torchregress.algorithms.HeteroscedasticLaplaceRegressor
    options:
      heading_level: 3

## Adaptive-prior variational inference

<small>`torchregress.algorithms.adaptive_prior_vi`</small>

::: torchregress.algorithms.AdaptivePriorGuide
    options:
      heading_level: 3

::: torchregress.algorithms.VIDSRegressor
    options:
      heading_level: 3

::: torchregress.algorithms.sample_synthetic_environments
    options:
      heading_level: 3

## MSE warm-up for FunctionalEIV_MC

<small>`torchregress.algorithms.warmup_mc`</small>

::: torchregress.algorithms.WarmupMCTrainer
    options:
      heading_level: 3

## Forward inversion

<small>`torchregress.algorithms.forward_inversion`</small>

::: torchregress.algorithms.ForwardInversionRegressor
    options:
      heading_level: 3

::: torchregress.algorithms.build_decoder_mlp
    options:
      heading_level: 3

## Group dro

<small>`torchregress.algorithms.group_dro`</small>

::: torchregress.algorithms.ContinuousGroupDRO
    options:
      heading_level: 3

::: torchregress.algorithms.GroupDROTrainer
    options:
      heading_level: 3

## Vir

<small>`torchregress.algorithms.vir`</small>

::: torchregress.algorithms.VIRLoss
    options:
      heading_level: 3

::: torchregress.algorithms.VIRRegressor
    options:
      heading_level: 3
