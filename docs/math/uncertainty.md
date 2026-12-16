---
icon: lucide/layers
---

# Uncertainty

## Aleatoric and epistemic

The predictive distribution of a model trained on data \(\mathcal{D}\) mixes
two kinds of uncertainty
([Kendall and Gal 2017](https://arxiv.org/abs/1703.04977)):

- **aleatoric**: noise in \(y\) given \(x\), which more data does not remove;
  a heteroscedastic head models it as \(\sigma^2(x)\);
- **epistemic**: uncertainty about the parameters \(\theta\), which shrinks
  with more data and grows far from the training inputs.

With a posterior (or an ensemble) over \(\theta\), the law of total variance
splits the predictive variance:

<a id="eq-total-variance"></a>

$$
\Var(y \given x, \mathcal{D})
= \underbrace{\E_{\theta}\big[ \sigma^2_\theta(x) \big]}_{\text{aleatoric}}
+ \underbrace{\Var_{\theta}\big[ \mu_\theta(x) \big]}_{\text{epistemic}} .
\tag{U1}
$$

## Deep ensembles

\(M\) networks trained from different initialisations, each with a Gaussian
head, give the mixture
\(p(y \given x) = \tfrac1M \sum_m \N(y; \mu_m(x), \sigma^2_m(x))\)
([`BaseEnsembleModel`][torchregress.ensemble.BaseEnsembleModel];
[Lakshminarayanan et al. 2017](https://arxiv.org/abs/1612.01474)). (U1)
becomes

<a id="eq-ensemble-decomposition"></a>

$$
\sigma^2_{\text{total}}(x) = \frac1M \sum_{m=1}^M \sigma^2_m(x) + \frac1M \sum_{m=1}^M \big( \mu_m(x) - \bar\mu(x) \big)^2,
\qquad \bar\mu = \frac1M \sum_m \mu_m .
\tag{U2}
$$

Score the mixture itself (log score or CRPS), not a Gaussian with variance
\(\sigma^2_{\text{total}}\): the mixture can be skewed or multimodal.

## Approximate posteriors

| Method | Posterior over \(\theta\) | Cost |
|:--|:--|:--|
| [MC dropout][torchregress.ensemble.MCDropoutWrapper] ([Gal and Ghahramani 2016](https://arxiv.org/abs/1506.02142)) | dropout masks kept on at test time | one network, \(S\) forward passes |
| [SWAG][torchregress.ensemble.SWAG] ([Maddox et al. 2019](https://arxiv.org/abs/1902.02476)) | Gaussian fitted to the SGD iterates: diagonal plus low rank | one training run |
| [Laplace][torchregress.ensemble.FullNetworkLaplace] ([Daxberger et al. 2021](https://arxiv.org/abs/2106.14806)) | \(\N(\hat\theta, (H + \lambda I)^{-1})\), \(H\) a curvature (Fisher) estimate at the trained weights | post hoc, one pass over the data |
| [BNN][torchregress.ensemble.BayesianNeuralNetwork] | factorised Gaussian, variational | training cost about 2x |

All of them give draws \(\theta_s\), and (U1) is estimated by replacing the
expectations with averages over the draws.

## Evidential regression

[`EvidentialRegressionLoss`][torchregress.losses.EvidentialRegressionLoss]
([Amini et al. 2020](https://arxiv.org/abs/1910.02600)) predicts the four
parameters \((\gamma, \nu, \alpha, \beta)\) of a Normal-Inverse-Gamma prior on
\((\mu, \sigma^2)\) in one pass. The predictive is a Student-t with
\(2\alpha\) degrees of freedom, and

<a id="eq-evidential"></a>

$$
\E[\mu] = \gamma, \qquad
\underbrace{\E[\sigma^2] = \frac{\beta}{\alpha - 1}}_{\text{aleatoric}}, \qquad
\underbrace{\Var[\mu] = \frac{\beta}{\nu(\alpha - 1)}}_{\text{epistemic}} .
\tag{U3}
$$

The epistemic part is not identified from a single training run without the
regulariser, and its scale depends on the regularisation weight; treat it as a
ranking of rows, not a calibrated variance.

## Calibration after the fact

None of the methods above guarantees calibrated intervals. Check the PIT and
coverage ([S13, S14](scores.md#eq-pit)), then either rescale the variance on
held-out rows (temperature scaling, \(\sigma \to t\sigma\) with \(t\) chosen to
minimise the held-out NLL) or wrap the model in
[conformal prediction](conformal.md).

## References

- Kendall, A. and Gal, Y. (2017). What uncertainties do we need in Bayesian
  deep learning for computer vision? *NeurIPS*.
  [arXiv:1703.04977](https://arxiv.org/abs/1703.04977)
- Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and
  scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*.
  [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
- Gal, Y. and Ghahramani, Z. (2016). Dropout as a Bayesian approximation.
  *ICML*. [arXiv:1506.02142](https://arxiv.org/abs/1506.02142)
- Maddox, W. et al. (2019). A simple baseline for Bayesian uncertainty in deep
  learning. *NeurIPS*. [arXiv:1902.02476](https://arxiv.org/abs/1902.02476)
- Daxberger, E. et al. (2021). Laplace redux: effortless Bayesian deep
  learning. *NeurIPS*. [arXiv:2106.14806](https://arxiv.org/abs/2106.14806)
- Amini, A. et al. (2020). Deep evidential regression. *NeurIPS*.
  [arXiv:1910.02600](https://arxiv.org/abs/1910.02600)
