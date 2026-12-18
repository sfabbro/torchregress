---
icon: lucide/compass
---

# Choose a method

Start from the problem you have. Each row gives a first choice that is cheap
and hard to get wrong, then the next thing to try if it falls short.

## What do you need from the prediction?

| You need | Start with | Then try | Read |
|:--|:--|:--|:--|
| A good point prediction | [`WeightedMSELoss`][torchregress.losses.WeightedMSELoss] | [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] if there are outliers | [Robust losses](../losses/robust.md) |
| A spread that varies with \(x\) | [`GaussianCRPSLoss`][torchregress.losses.GaussianCRPSLoss] | [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`BetaNLLLoss`][torchregress.losses.BetaNLLLoss] | [Gaussian losses](../losses/gaussian.md) |
| Intervals with a coverage guarantee | [`SplitConformal`][torchregress.conformal.SplitConformal] around any model | [`CQR`][torchregress.conformal.CQR] on quantile heads, Mondrian groups | [Conformal](../methods/conformal/index.md) |
| Quantiles, no distribution assumed | [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss] | [`ExpectileLoss`][torchregress.losses.ExpectileLoss] | [Quantile and expectile](../losses/quantile_expectile.md) |
| Skewed or multimodal \(y \given x\) | [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss] | [`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss], flexible families | [Mixtures](../losses/mdn.md) |
| To know when the model is out of its depth | a deep ensemble, [`BaseEnsembleModel`][torchregress.ensemble.BaseEnsembleModel] | [`SWAG`][torchregress.ensemble.SWAG], [`FullNetworkLaplace`][torchregress.ensemble.FullNetworkLaplace], MC dropout | [Ensembles](../methods/ensemble/index.md) |
| Several correlated targets | [`LowRankGaussianLoss`][torchregress.losses.LowRankGaussianLoss] | [`JointRegressor`][torchregress.joint.JointRegressor] with joint conformal regions | [Several targets](../guide/multi-target-regression.md) |
| An estimate for the population, from few labels | [`ppi_mean_ci`][torchregress.inference.ppi_mean_ci] | [`EstimatingEquationPPI`][torchregress.inference.EstimatingEquationPPI] | [Inference](../methods/inference.md) |

## What is wrong with the data?

| The data has | Start with | Then try | Read |
|:--|:--|:--|:--|
| Outliers in \(y\) | [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] | [`CauchyLoss`][torchregress.losses.CauchyLoss], [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss], [`AdaptiveRobustLoss`][torchregress.losses.AdaptiveRobustLoss] | [Robust losses](../losses/robust.md) |
| Censored values (survival, detection limits) | [`censor`][torchregress.distributions.censor] the predictive | [`AFTLoss`][torchregress.losses.AFTLoss], [`CensoredQuantileLoss`][torchregress.losses.CensoredQuantileLoss] | [Censored](../losses/censored.md) |
| Ordered classes | [`CumulativeLinkLoss`][torchregress.losses.CumulativeLinkLoss] | [`OrdinalCrossEntropyLoss`][torchregress.losses.OrdinalCrossEntropyLoss] | [Ordinal](../losses/ordinal.md) |
| Counts or positive skewed values | [`TweedieLoss`][torchregress.losses.TweedieLoss] | [`NegativeBinomialNLLLoss`][torchregress.losses.NegativeBinomialNLLLoss], [`GammaLoss`][torchregress.losses.GammaLoss] | [Counts](../losses/poisson_tweedie.md) |
| Rare target ranges | [`GaussianCRPSLoss`][torchregress.losses.GaussianCRPSLoss], evaluated per range | [`DensityConformal`][torchregress.conformal.DensityConformal], [`RankSimLoss`][torchregress.losses.RankSimLoss] | [Imbalanced](../losses/imbalanced.md) |
| Noisy or uncertain labels | [`convolve`][torchregress.distributions.convolve] the predictive with the label noise | robust losses, ensembles | [Noisy labels](../losses/noisy_labels.md) |
| Errors in the inputs | [`InputNoiseAugmentationLoss`][torchregress.losses.InputNoiseAugmentationLoss] | [`StructuralEIVLoss`][torchregress.losses.StructuralEIVLoss], regression calibration, SIMEX | [Input errors](../losses/eiv.md) |
| A shift between training and test inputs | weighted conformal (`weights=` in `calibrate`) | [`BayesianLinearHead`][torchregress.test_time.BayesianLinearHead] on fixed features | [Test-time adaptation](../methods/test-time/bayesian-linear-regression.md) |
| Labels missing for some rows | [`PropensityWeightedLoss`][torchregress.losses.PropensityWeightedLoss] | semi-supervised losses | [Semi-supervised](../methods/semi_supervised.md) |

## Three rules that save time

1. **Always score the distribution, not only the mean.** Report the CRPS or
   the log score next to the RMSE ([Scoring rules](../math/scores.md)); a model
   with a better RMSE can have a worse predictive distribution.
2. **Check calibration on held-out rows.** Plot the PIT histogram and the
   coverage of your intervals. If they are off, recalibrate or wrap the model in
   conformal prediction before trusting the intervals.
3. **Escalate only on evidence.** Try the heavier method (flows, ensembles,
   EIV losses) when the simple one fails a check you can name, and keep the
   simple one as the baseline. The [Benchmarks](../benchmarks/index.md) show
   where the heavier methods pay off.
