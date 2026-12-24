---
icon: lucide/waves
---

# Losses {#torchregress.losses}

::: torchregress.losses
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`AdaptiveQuantileLoss`][torchregress.losses.AdaptiveQuantileLoss] | Adaptive quantile regression (AdaQR): pinball loss with learned target smoothing. |
| [`BalancedMSELoss`][torchregress.losses.BalancedMSELoss] | Balanced MSE: regression trained as if every target value were equally common. |
| [`BaseLoss`][torchregress.losses.BaseLoss] | Base class of every loss: shapes, masks, weights and reduction. |
| [`BetaNLLLoss`][torchregress.losses.BetaNLLLoss] | Gaussian likelihood with the pull of each point on the mean evened out. |
| [`BinnedDensityLoss`][torchregress.losses.BinnedDensityLoss] | Cross-entropy over target bins: a histogram as predictive density. |
| [`CVaRLoss`][torchregress.losses.CVaRLoss] | Conditional value at risk: the mean loss of the worst fraction of the rows. |
| [`CumulativeLinkLoss`][torchregress.losses.CumulativeLinkLoss] | Ordinal regression through the exceedance probabilities \(P(y > k)\). |
| [`DensityWeights`][torchregress.losses.DensityWeights] | Sample weights that rise where the training targets are rare. |
| [`DiscreteWasserstein1Loss`][torchregress.losses.DiscreteWasserstein1Loss] | Earth mover's distance between two distributions over the same bins. |
| [`DistributionLoss`][torchregress.losses.DistributionLoss] | Base class of the losses that score a predictive distribution. |
| [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss] | Negative log likelihood \(\ell = -\log p(y)\) of any distribution. |
| [`EvidentialRegressionLoss`][torchregress.losses.EvidentialRegressionLoss] | Student-t likelihood of a normal-inverse-gamma head, plus a penalty on evidence. |
| [`FaithfulGaussianLoss`][torchregress.losses.FaithfulGaussianLoss] | Squared error for the mean, likelihood for the variance, with no gradient between them. |
| [`FlowMatchingLoss`][torchregress.losses.FlowMatchingLoss] | Conditional flow-matching loss: a density over the targets, trained by least squares. |
| [`GaussianCRPSLoss`][torchregress.losses.GaussianCRPSLoss] | Continuous ranked probability score of a Gaussian prediction. |
| [`GaussianCopulaSplineLoss`][torchregress.losses.GaussianCopulaSplineLoss] | Negative log likelihood of a correlated Gaussian after one monotone spline per target. |
| [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss] | Negative log likelihood of a Gaussian with predicted mean and spread. |
| [`GaussianWassersteinBoundLoss`][torchregress.losses.GaussianWassersteinBoundLoss] | Distance between a predicted and a given Gaussian, for targets that are distributions. |
| [`GroupDROLoss`][torchregress.losses.GroupDROLoss] | Group distributionally robust loss: train for the worst group instead of the average row. |
| [`JointBinnedDensityLoss`][torchregress.losses.JointBinnedDensityLoss] | Cross-entropy over the cells of a joint histogram of a few targets. |
| [`LinearNuisanceMarginal`][torchregress.losses.LinearNuisanceMarginal] | Result of [`marginalize_linear_nuisance`][torchregress.losses.marginalize_linear_nuisance] (leading shape ``[...]``). |
| [`LowRankGaussianLoss`][torchregress.losses.LowRankGaussianLoss] | Negative log likelihood of a Gaussian with a low-rank plus diagonal covariance. |
| [`MarginalizedNuisanceGaussianNLLLoss`][torchregress.losses.MarginalizedNuisanceGaussianNLLLoss] | Gaussian likelihood of ``[..., N]`` rows with a linear nuisance marginalised out. |
| [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss] | Negative log likelihood of a mixture density network. |
| [`MultiExpectileLoss`][torchregress.losses.MultiExpectileLoss] | Asymmetric squared error of one or several expectiles. |
| [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss] | Pinball loss of one or several quantiles. |
| [`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss] | Negative log likelihood of a Gaussian with full covariance over ``D`` targets. |
| [`NeuralRatioLoss`][torchregress.losses.NeuralRatioLoss] | Classification loss that trains a score \(s(\theta, x)\) as a log likelihood ratio. |
| [`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss] | Negative log likelihood of targets under a flow conditioned on the network output. |
| [`OrthogonalDistanceRegressionLoss`][torchregress.losses.OrthogonalDistanceRegressionLoss] | Distance from each observation to the closest point of the curve \(y = f(x)\). |
| [`PoissonGaussianLoss`][torchregress.losses.PoissonGaussianLoss] | Negative log likelihood of a Poisson count read out with Gaussian noise. |
| [`RankNContrastLoss`][torchregress.losses.RankNContrastLoss] | Rank-N-Contrast: features of rows with close targets should be similar. |
| [`RankSimLoss`][torchregress.losses.RankSimLoss] | RankSim: neighbours in the target should be neighbours, in the same order, in the features. |
| [`RobustLoss`][torchregress.losses.RobustLoss] | One robust loss from squared error to Cauchy and beyond (Barron 2019). |
| [`SLSLoss`][torchregress.losses.SLSLoss] | Super-level-set regression: the smallest region that holds the target with ``1 - alpha``. |
| [`StructuralSimilarity1dLoss`][torchregress.losses.StructuralSimilarity1dLoss] | ``1 - SSIM`` of 1-D sequences, one value per row of ``[..., N]`` inputs. |
| [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss] | Tukey's biweight: residuals beyond \(c\) stop pulling altogether. |
| [`TweedieLoss`][torchregress.losses.TweedieLoss] | Unit deviance of the Tweedie family, whose variance grows as \(\mu^p\). |
| [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] | Huber loss: quadratic for small residuals \(r = \hat y - y\), linear beyond. |
| [`WeightedL1Loss`][torchregress.losses.WeightedL1Loss] | Absolute error \(\ell = \vert \hat y - y\vert \), minimised by the median. |
| [`WeightedMSELoss`][torchregress.losses.WeightedMSELoss] | Squared error \(\ell = (\hat y - y)^2\), with masks and sample weights. |
| [`effective_precision`][torchregress.losses.effective_precision] | Precision of the variance model ``1/λ + η² m²``. |
| [`in_batch_negative_index`][torchregress.losses.in_batch_negative_index] | Indices ``[n, n_negatives]`` of other rows of a batch, never the row itself. |
| [`marginalize_linear_nuisance`][torchregress.losses.marginalize_linear_nuisance] | Exact Gaussian NLL with linear nuisance parameters integrated out. |
| [`structural_similarity_1d`][torchregress.losses.structural_similarity_1d] | Structural similarity of 1-D sequences along the last dimension. |
| [`student_t_efficiency`][torchregress.losses.student_t_efficiency] | Efficiency of the location estimated with the Student-t likelihood. |
| [`student_t_nll`][torchregress.losses.student_t_nll] | Exact Student-t negative log-likelihood with per-element precision. |

::: torchregress.losses.AdaptiveQuantileLoss
    options:
      heading_level: 2

::: torchregress.losses.BalancedMSELoss
    options:
      heading_level: 2

::: torchregress.losses.BaseLoss
    options:
      heading_level: 2

::: torchregress.losses.BetaNLLLoss
    options:
      heading_level: 2

::: torchregress.losses.BinnedDensityLoss
    options:
      heading_level: 2

::: torchregress.losses.CVaRLoss
    options:
      heading_level: 2

::: torchregress.losses.CumulativeLinkLoss
    options:
      heading_level: 2

::: torchregress.losses.DensityWeights
    options:
      heading_level: 2

::: torchregress.losses.DiscreteWasserstein1Loss
    options:
      heading_level: 2

::: torchregress.losses.DistributionLoss
    options:
      heading_level: 2

::: torchregress.losses.DistributionNLLLoss
    options:
      heading_level: 2

::: torchregress.losses.EvidentialRegressionLoss
    options:
      heading_level: 2

::: torchregress.losses.FaithfulGaussianLoss
    options:
      heading_level: 2

::: torchregress.losses.FlowMatchingLoss
    options:
      heading_level: 2

::: torchregress.losses.GaussianCRPSLoss
    options:
      heading_level: 2

::: torchregress.losses.GaussianCopulaSplineLoss
    options:
      heading_level: 2

::: torchregress.losses.GaussianNLLLoss
    options:
      heading_level: 2

::: torchregress.losses.GaussianWassersteinBoundLoss
    options:
      heading_level: 2

::: torchregress.losses.GroupDROLoss
    options:
      heading_level: 2

::: torchregress.losses.JointBinnedDensityLoss
    options:
      heading_level: 2

::: torchregress.losses.LinearNuisanceMarginal
    options:
      heading_level: 2

::: torchregress.losses.LowRankGaussianLoss
    options:
      heading_level: 2
      show_bases: false

::: torchregress.losses.MarginalizedNuisanceGaussianNLLLoss
    options:
      heading_level: 2

::: torchregress.losses.MixtureDensityLoss
    options:
      heading_level: 2

::: torchregress.losses.MultiExpectileLoss
    options:
      heading_level: 2
      show_bases: false

::: torchregress.losses.MultiQuantileLoss
    options:
      heading_level: 2
      show_bases: false

::: torchregress.losses.MultivariateGaussianLoss
    options:
      heading_level: 2
      show_bases: false

::: torchregress.losses.NeuralRatioLoss
    options:
      heading_level: 2

::: torchregress.losses.NormalizingFlowLoss
    options:
      heading_level: 2

::: torchregress.losses.OrthogonalDistanceRegressionLoss
    options:
      heading_level: 2

::: torchregress.losses.PoissonGaussianLoss
    options:
      heading_level: 2

::: torchregress.losses.RankNContrastLoss
    options:
      heading_level: 2

::: torchregress.losses.RankSimLoss
    options:
      heading_level: 2

::: torchregress.losses.RobustLoss
    options:
      heading_level: 2

::: torchregress.losses.SLSLoss
    options:
      heading_level: 2

::: torchregress.losses.StructuralSimilarity1dLoss
    options:
      heading_level: 2

::: torchregress.losses.TukeyBiweightLoss
    options:
      heading_level: 2

::: torchregress.losses.TweedieLoss
    options:
      heading_level: 2

::: torchregress.losses.WeightedHuberLoss
    options:
      heading_level: 2

::: torchregress.losses.WeightedL1Loss
    options:
      heading_level: 2

::: torchregress.losses.WeightedMSELoss
    options:
      heading_level: 2

::: torchregress.losses.effective_precision
    options:
      heading_level: 2

::: torchregress.losses.in_batch_negative_index
    options:
      heading_level: 2

::: torchregress.losses.marginalize_linear_nuisance
    options:
      heading_level: 2

::: torchregress.losses.structural_similarity_1d
    options:
      heading_level: 2

::: torchregress.losses.student_t_efficiency
    options:
      heading_level: 2

::: torchregress.losses.student_t_nll
    options:
      heading_level: 2
