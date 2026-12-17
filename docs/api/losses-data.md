---
icon: lucide/triangle-alert
---

# Losses: data problems

Imbalanced targets, noisy or uncertain labels, input measurement error.

```python
import torchregress.losses
```

<!-- generated below: scripts/gen_api_pages.py -->

## Loss functions for imbalanced regression

<small>`torchregress.losses.imbalanced`</small>

::: torchregress.losses.DensityWeightedLoss
    options:
      heading_level: 3

::: torchregress.losses.FeatureDistributionSmoother
    options:
      heading_level: 3

::: torchregress.losses.FocalRLoss
    options:
      heading_level: 3

::: torchregress.losses.LDSLoss
    options:
      heading_level: 3

::: torchregress.losses.PropensityWeightedLoss
    options:
      heading_level: 3

## Balanced mse

<small>`torchregress.losses.balanced_mse`</small>

::: torchregress.losses.BalancedMSELoss
    options:
      heading_level: 3

::: torchregress.losses.BinReweightedMSELoss
    options:
      heading_level: 3

## Balanced mse bmc

<small>`torchregress.losses.balanced_mse_bmc`</small>

::: torchregress.losses.BalancedMSEBMC
    options:
      heading_level: 3

::: torchregress.losses.balanced_mse_bmc_loss
    options:
      heading_level: 3

## Rank sim

<small>`torchregress.losses.rank_sim`</small>

::: torchregress.losses.RankSimLoss
    options:
      heading_level: 3

::: torchregress.losses.rank_sim_regularizer
    options:
      heading_level: 3

## Representation-level losses for deep imbalanced regression

<small>`torchregress.losses.prime`</small>

::: torchregress.losses.ConR
    options:
      heading_level: 3

::: torchregress.losses.PrimeLoss
    options:
      heading_level: 3

::: torchregress.losses.UncertaintyAwareConR
    options:
      heading_level: 3

::: torchregress.losses.conr_loss
    options:
      heading_level: 3

::: torchregress.losses.uniform_proxy_targets
    options:
      heading_level: 3

## Noise-aware densities and binned CDF

<small>`torchregress.losses.noise_aware_density`</small>

::: torchregress.losses.BinnedDensityLoss
    options:
      heading_level: 3

::: torchregress.losses.JointBinnedDensityLoss
    options:
      heading_level: 3

::: torchregress.losses.NoiseAwareDensityLoss
    options:
      heading_level: 3

## Losses for uncertain or weak ground-truth supervision

<small>`torchregress.losses.uncertain_gt`</small>

::: torchregress.losses.ConsistencyRegLoss
    options:
      heading_level: 3

::: torchregress.losses.NoisyTargetGaussianNLL
    options:
      heading_level: 3

::: torchregress.losses.PseudoLabelConsistencyLoss
    options:
      heading_level: 3

::: torchregress.losses.PseudoLabelNLL
    options:
      heading_level: 3

## Error-in-Variables (EIV) regression losses

<small>`torchregress.losses.eiv`</small>

::: torchregress.losses.BaseEIVLoss
    options:
      heading_level: 3

::: torchregress.losses.EnsembleEIVLoss
    options:
      heading_level: 3

::: torchregress.losses.FunctionalEIVLoss
    options:
      heading_level: 3

::: torchregress.losses.InputNoiseAugmentationLoss
    options:
      heading_level: 3

::: torchregress.losses.InputNoiseBinnedPDFLoss
    options:
      heading_level: 3

::: torchregress.losses.InputNoiseMDNLoss
    options:
      heading_level: 3

::: torchregress.losses.LatentMarginalizationLoss
    options:
      heading_level: 3

::: torchregress.losses.NoisyInputPredictor
    options:
      heading_level: 3

::: torchregress.losses.OrthogonalDistanceRegressionLoss
    options:
      heading_level: 3

::: torchregress.losses.StructuralEIVLoss
    options:
      heading_level: 3

## Split eiv

<small>`torchregress.losses.split_eiv`</small>

::: torchregress.losses.CorrectedScoreEIVLoss
    options:
      heading_level: 3

::: torchregress.losses.SplitMeasurementLoss
    options:
      heading_level: 3

::: torchregress.losses.corrected_score_eiv_loss
    options:
      heading_level: 3

::: torchregress.losses.split_measurement_loss
    options:
      heading_level: 3
