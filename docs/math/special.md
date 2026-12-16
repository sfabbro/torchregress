---
icon: lucide/shapes
---

# Special targets

## Censored targets

A row is censored when only a bound on \(y\) is seen: right-censored
(\(y > c\), a survival time still running), left-censored (\(y < c\), below a
detection limit) or interval-censored (\(c_l < y < c_u\)). The likelihood uses
the probability of what was seen
([`CensoredGaussianNLLLoss`][torchregress.losses.CensoredGaussianNLLLoss]):

<a id="eq-censored"></a>

$$
\ell = \begin{cases}
-\log f(y \given x) & \text{observed} \\
-\log\big(1 - F(c \given x)\big) & \text{right-censored at } c \\
-\log F(c \given x) & \text{left-censored at } c \\
-\log\big(F(c_u \given x) - F(c_l \given x)\big) & \text{interval-censored.}
\end{cases}
\tag{T1}
$$

Dropping censored rows, or treating \(c\) as the value, biases the fit towards
short survival times or high detection limits. The accelerated failure time
model ([`AFTLoss`][torchregress.losses.AFTLoss]) applies (T1) to \(\log y\).

## Ordinal targets

For \(K\) ordered classes the head predicts \(K - 1\) cumulative logits
\(\eta_k(x)\), one per threshold
([`CumulativeLinkLoss`][torchregress.losses.CumulativeLinkLoss]):

<a id="eq-cumulative-link"></a>

$$
\Prob(y > k \given x) = \sigma\big( \eta_k(x) \big), \quad k = 0, \dots, K - 2,
\qquad
\Prob(y = k \given x) = \Prob(y > k - 1 \given x) - \Prob(y > k \given x),
\tag{T2}
$$

with \(\sigma\) the logistic function, \(\Prob(y > -1) = 1\) and
\(\Prob(y > K - 1) = 0\). The loss is \(-\log \Prob(y = y_i \given x_i)\), or a
cross-entropy against soft class probabilities. The proportional-odds model of
[McCullagh (1980)](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x) ties the
logits as \(\eta_k(x) = \eta(x) - \theta_k\) with increasing cut points
\(\theta_k\), which keeps the class probabilities non-negative and consistent
with the order.

## Imbalanced targets

When some ranges of \(y\) are rare, the fit is pulled towards the common ones.
Label distribution smoothing ([`LDSLoss`][torchregress.losses.LDSLoss];
[Yang et al. 2021](https://arxiv.org/abs/2102.09554)) estimates the effective
label density by smoothing the empirical histogram with a kernel \(k\),

<a id="eq-lds"></a>

$$
\tilde p(y) = \int k(y, y')\, p(y')\, dy',
\qquad
w_i \propto \tilde p(y_i)^{-1},
\tag{T3}
$$

and reweights each row by \(w_i\) (normalised to mean 1). Reweighting changes
what the loss estimates: a reweighted NLL no longer targets
\(p(y \given x)\), so predictive distributions trained this way need
recalibration. Evaluate on the rare ranges separately.

## Errors in the inputs

If the model sees \(x = x^\ast + u\) instead of the true input \(x^\ast\),
regressing on \(x\) attenuates the slope (regression dilution)
([Carroll et al. 2006](https://doi.org/10.1201/9781420010138)). The structural
approach integrates over the unknown true input
([`LatentMarginalizationLoss`][torchregress.losses.LatentMarginalizationLoss]):

<a id="eq-eiv-marginal"></a>

$$
\ell = -\log \int p_\theta(y \given x^\ast)\, p(x^\ast \given x)\, dx^\ast
\approx -\log \frac1S \sum_{s=1}^S p_\theta(y \given x^\ast_s),
\qquad x^\ast_s \sim p(x^\ast \given x),
\tag{T4}
$$

which needs a model of the measurement error to sample \(p(x^\ast \given x)\).
Regression calibration (replace \(x\) by \(\E[x^\ast \given x]\)) and SIMEX
(add more noise, extrapolate back to none) are the classical alternatives
([Algorithms](../api/algorithms.md)).

## References

- McCullagh, P. (1980). Regression models for ordinal data. *JRSS B* 42,
  109-142. [doi:10.1111/j.2517-6161.1980.tb01109.x](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x)
- Yang, Y. et al. (2021). Delving into deep imbalanced regression. *ICML*.
  [arXiv:2102.09554](https://arxiv.org/abs/2102.09554)
- Carroll, R. J. et al. (2006). *Measurement Error in Nonlinear Models*, 2nd ed.
  Chapman and Hall. [doi:10.1201/9781420010138](https://doi.org/10.1201/9781420010138)
