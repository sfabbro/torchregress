---
icon: lucide/waves
---

# Losses: distributional

Negative log-likelihoods and proper scores for predictive distributions.

```python
import torchregress.losses
```

<!-- generated below: scripts/gen_api_pages.py -->

## Base

<small>`torchregress.losses.base`</small>

::: torchregress.losses.BaseLoss
    options:
      heading_level: 3

::: torchregress.losses.DistributionLoss
    options:
      heading_level: 3

::: torchregress.losses.RegressionLoss
    options:
      heading_level: 3

::: torchregress.losses.WeightedCrossEntropyLoss
    options:
      heading_level: 3

::: torchregress.losses.WeightedHuberLoss
    options:
      heading_level: 3

::: torchregress.losses.WeightedL1Loss
    options:
      heading_level: 3

::: torchregress.losses.WeightedLossWrapper
    options:
      heading_level: 3

::: torchregress.losses.WeightedMSELoss
    options:
      heading_level: 3

::: torchregress.losses.WeightedNLLLoss
    options:
      heading_level: 3

## Registry and helpers for regression loss classes

<small>`torchregress.losses.loss_registry`</small>

::: torchregress.losses.create_loss_from_config
    options:
      heading_level: 3

::: torchregress.losses.get_regression_loss
    options:
      heading_level: 3

::: torchregress.losses.list_regression_losses
    options:
      heading_level: 3

## Gaussian loss functions for regression tasks

<small>`torchregress.losses.gaussian`</small>

::: torchregress.losses.GaussianCRPSLoss
    options:
      heading_level: 3

::: torchregress.losses.GaussianNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.LowRankGaussianLoss
    options:
      heading_level: 3

::: torchregress.losses.MultivariateGaussianLoss
    options:
      heading_level: 3

::: torchregress.losses.create_gaussian_nll
    options:
      heading_level: 3

## Gaussian head outputs

<small>`torchregress.utils.gaussian_output`</small>

::: torchregress.losses.low_rank_output_dim
    options:
      heading_level: 3

::: torchregress.losses.split_low_rank_gaussian_output
    options:
      heading_level: 3

## Beta-NLL loss for heteroscedastic Gaussian regression

<small>`torchregress.losses.beta_nll`</small>

::: torchregress.losses.BetaNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.beta_nll_loss
    options:
      heading_level: 3

## Faithful gaussian

<small>`torchregress.losses.faithful_gaussian`</small>

::: torchregress.losses.FaithfulGaussianLoss
    options:
      heading_level: 3

## Student t

<small>`torchregress.losses.student_t`</small>

::: torchregress.losses.StudentTLoss
    options:
      heading_level: 3

::: torchregress.losses.student_t_nll
    options:
      heading_level: 3

::: torchregress.losses.student_t_efficiency
    options:
      heading_level: 3

::: torchregress.losses.effective_precision
    options:
      heading_level: 3

## Flexible-shape families

<small>`torchregress.losses.families`</small>

::: torchregress.losses.AsymmetricLaplaceNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.BetaRegressionNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.GEVNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.JohnsonSUNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.SQRLoss
    options:
      heading_level: 3

::: torchregress.losses.SinhArcsinhNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.SkewNormalNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.SkewTLoss
    options:
      heading_level: 3

::: torchregress.losses.asymmetric_laplace_nll
    options:
      heading_level: 3

::: torchregress.losses.beta_regression_nll
    options:
      heading_level: 3

::: torchregress.losses.gev_nll
    options:
      heading_level: 3

::: torchregress.losses.johnson_su_nll
    options:
      heading_level: 3

::: torchregress.losses.sinh_arcsinh_nll
    options:
      heading_level: 3

::: torchregress.losses.skew_normal_nll
    options:
      heading_level: 3

::: torchregress.losses.skew_t_nll
    options:
      heading_level: 3

::: torchregress.losses.sqr_loss
    options:
      heading_level: 3

## Mixture Density Network (MDN) loss functions

<small>`torchregress.losses.mdn`</small>

::: torchregress.losses.MixtureDensityLoss
    options:
      heading_level: 3

## Batched mixtures of multivariate Student-t distributions

<small>`torchregress.losses.student_t_mixture`</small>

::: torchregress.losses.StudentTMixture
    options:
      heading_level: 3

## Normalizing Flow loss functions for regression tasks

<small>`torchregress.losses.nflows`</small>

::: torchregress.losses.ContrastiveFlowLoss
    options:
      heading_level: 3

::: torchregress.losses.NormalizingFlowLoss
    options:
      heading_level: 3

::: torchregress.losses.create_contrastive_flow_loss
    options:
      heading_level: 3

::: torchregress.losses.create_flow_loss
    options:
      heading_level: 3

::: torchregress.losses.create_flow_model
    options:
      heading_level: 3

::: torchregress.losses.recommended_tail_bound
    options:
      heading_level: 3

## Binned cumulative-distribution losses

<small>`torchregress.losses.cdf`</small>

::: torchregress.losses.CumulativeCDFLoss
    options:
      heading_level: 3

::: torchregress.losses.cumulative_cdf_loss
    options:
      heading_level: 3

## Wasserstein1d

<small>`torchregress.losses.wasserstein1d`</small>

::: torchregress.losses.DiscreteWasserstein1Loss
    options:
      heading_level: 3

::: torchregress.losses.discrete_wasserstein1
    options:
      heading_level: 3

## Evidential Regression for uncertainty quantification

<small>`torchregress.losses.evidential`</small>

::: torchregress.losses.EvidentialRegressionLoss
    options:
      heading_level: 3

## Super-Level-Set (SLS) Regression loss functions and models

<small>`torchregress.losses.sls`</small>

::: torchregress.losses.MahalanobisFrontier
    options:
      heading_level: 3

::: torchregress.losses.SLSLoss
    options:
      heading_level: 3

::: torchregress.losses.UnionFrontier
    options:
      heading_level: 3

::: torchregress.losses.VolumePreservingFlow
    options:
      heading_level: 3

## Nre

<small>`torchregress.losses.nre`</small>

::: torchregress.losses.NeuralRatioLoss
    options:
      heading_level: 3

::: torchregress.losses.build_ratio_classifier
    options:
      heading_level: 3

::: torchregress.losses.in_batch_negative_index
    options:
      heading_level: 3

::: torchregress.losses.neural_ratio_logits
    options:
      heading_level: 3

::: torchregress.losses.neural_ratio_loss
    options:
      heading_level: 3

## Contrastive representation losses for regression targets

<small>`torchregress.losses.contrastive`</small>

::: torchregress.losses.RankNContrastLoss
    options:
      heading_level: 3

::: torchregress.losses.rank_n_contrast_loss
    options:
      heading_level: 3

## Gaussian 2-Wasserstein bound

<small>`torchregress.losses.gaussian_wasserstein`</small>

::: torchregress.losses.GaussianWassersteinBoundLoss
    options:
      heading_level: 3

::: torchregress.losses.gaussian_wasserstein_bound_loss
    options:
      heading_level: 3

::: torchregress.losses.symmetric_spd_matrix_sqrt
    options:
      heading_level: 3

## Known plus model covariance

<small>`torchregress.losses.known_covariance`</small>

::: torchregress.losses.KnownCovarianceGaussianNLL
    options:
      heading_level: 3

::: torchregress.losses.KnownCovarianceGaussianResult
    options:
      heading_level: 3

::: torchregress.losses.known_covariance_gaussian_nll
    options:
      heading_level: 3

## Linear nuisance marginalised

<small>`torchregress.losses.linear_nuisance`</small>

::: torchregress.losses.LinearNuisanceMarginal
    options:
      heading_level: 3

::: torchregress.losses.MarginalizedNuisanceGaussianNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.marginalize_linear_nuisance
    options:
      heading_level: 3

## Multi-source Gaussian

<small>`torchregress.losses.multisource`</small>

::: torchregress.losses.MarginalizedMultiSourceGaussianNLLLoss
    options:
      heading_level: 3

::: torchregress.losses.PackedObservations
    options:
      heading_level: 3

## Multi-source outlier mixtures

<small>`torchregress.losses.multisource_robust`</small>

::: torchregress.losses.RobustMultiSourceGaussianNLLLoss
    options:
      heading_level: 3

## Gaussian-latent forward likelihoods

<small>`torchregress.losses.forward_quadrature`</small>

::: torchregress.losses.GaussianLatentForwardObservationNLLLoss
    options:
      heading_level: 3
