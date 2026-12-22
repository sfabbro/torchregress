---
icon: lucide/move-3d
---

# Joint prediction

A prediction \(p(y \given x)\) of all \(d\) targets together. Scores for it:
[energy](scores.md#eq-energy), [variogram](scores.md#eq-variogram) and
[log score](scores.md#eq-log-score).

## Gaussians: marginals and conditionals

Split the targets into \(A\) and \(B\). For \(y \sim \N(\mu, \Sigma)\)
([`marginal`][torchregress.distributions.marginal],
[`JointPredictive.condition`][torchregress.joint.JointPredictive]):

<a id="eq-joint-conditional"></a>

$$
y_A \sim \N(\mu_A, \Sigma_{AA}),
\qquad
y_A \given y_B \sim \N\big( \mu_A + \Sigma_{AB} \Sigma_{BB}^{-1} (y_B - \mu_B),\;
\Sigma_{AA} - \Sigma_{AB} \Sigma_{BB}^{-1} \Sigma_{BA} \big) .
\tag{J1}
$$

**Missing targets.** A row where only the targets \(O\) were observed is scored by the
marginal \(-\log p(y_O \given x)\), which is exact for Gaussians and their mixtures. It is
the right likelihood when the values are missing at random.

## Marginals and dependence

Any joint density splits into the marginals \(f_j\), with CDFs \(F_j\), and the density
\(q\) of the normal scores
([`SklarJoint`][torchregress.joint.SklarJoint]; Sklar 1959):

<a id="eq-sklar"></a>

$$
\log p(y \given x) = \sum_{j=1}^d \log f_j(y_j \given x) + \log q(z \given x) - \sum_{j=1}^d \log \varphi(z_j),
\qquad z_j = \Phi^{-1}\big( F_j(y_j \given x) \big) .
\tag{J2}
$$

A draw is \(y_j = F_j^{-1}(\Phi(z_j))\) with \(z \sim q\). The dependence models are choices
of \(q\):

| Model | \(q(z \given x)\) |
|:--|:--|
| [`IndependenceDependence`][torchregress.joint.IndependenceDependence] | \(\N(0, I)\) |
| [`GaussianCopula`][torchregress.joint.GaussianCopula] | \(\N(0, R)\), \(R = (1 - \lambda) S + \lambda I\) with \(S\) the correlation of the scores and \(\lambda\) its Ledoit-Wolf shrinkage |
| [`ConditionalGaussianCopula`][torchregress.joint.ConditionalGaussianCopula] | \(\N(0, \Sigma(x))\) from a network |
| [`MixtureDependence`][torchregress.joint.MixtureDependence] | a Gaussian mixture from a network |
| [`FlowDependence`][torchregress.joint.FlowDependence] | a conditional spline flow |
| [`SchaakeShuffle`][torchregress.joint.SchaakeShuffle] | the ranks of the training scores; draws only |

## Regions

\(d\) intervals with coverage \(1 - \alpha\) each hold all targets together with probability
at least \(1 - d\alpha\) only. A region comes from one score of the whole vector
([`JointConformal`][torchregress.joint.JointConformal]):

<a id="eq-joint-region"></a>

$$
R(x) = \{ y : s(x, y) \le \hat q \},
\qquad \hat q \text{ the conformal quantile (C1) of } s(x_i, y_i),
\qquad \Prob\big( y \in R(x) \big) \ge 1 - \alpha .
\tag{J3}
$$

| Score | \(s(x, y)\) | Region |
|:--|:--|:--|
| [`MahalanobisScore`][torchregress.joint.MahalanobisScore] | \(\sqrt{(y - \mu)^\top \Sigma^{-1} (y - \mu)}\) | ellipsoid |
| [`HPDScore`][torchregress.joint.HPDScore] | \(\Prob_{y' \sim p(\cdot \given x)}\big( p(y' \given x) > p(y \given x) \big)\) | highest density, the same mass for every row |
| [`DensityScore`][torchregress.joint.DensityScore] | \(-\log p(y \given x)\) | highest density, the same level for every row |
| [`LatentScore`][torchregress.joint.LatentScore] | \(\lVert T(y; x) \rVert\), with \(T\) the map to a standard normal | image of a ball |
| [`MaxResidualScore`][torchregress.joint.MaxResidualScore] | \(\max_j \lvert y_j - \mu_j \rvert / \sigma_j\) | box |
| [`SampleBallScore`][torchregress.joint.SampleBallScore] | \(\min_k \lVert y - y^{(k)} \rVert\), \(y^{(k)} \sim p(\cdot \given x)\) | union of balls |

With missing targets, the Mahalanobis score of the observed ones is put on one scale by
their number, \(-\log\big(1 - F_{\chi^2_{\lvert O \rvert}}(s^2)\big)\).

**Super-level sets.** [`SLSLoss`][torchregress.losses.SLSLoss] learns the region of smallest
volume directly, without a density, and
[`SLSConformal`][torchregress.joint.SLSConformal] scales it to its coverage.

## Calibration of the whole vector

For a prediction with a map \(T\) to a standard normal, the norm
\(L = \lVert T(y; x) \rVert\) follows a \(\chi_d\) distribution if the prediction is right
([`latent_calibration_error`][torchregress.joint.latent_calibration_error];
[Dheur and Ben Taieb 2025](https://arxiv.org/abs/2505.16636)):

<a id="eq-latent-calibration"></a>

$$
u = F_{\chi_d}(L) \sim \operatorname{Uniform}(0, 1),
\qquad
\operatorname{LCE} = \int_0^1 \big| \hat F_u(a) - a \big|\, da .
\tag{J4}
$$

[`LatentRecalibrator`][torchregress.joint.LatentRecalibrator] moves each latent point
radially, \(l \mapsto \hat F_L^{-1}(F_{\chi_d}(l))\), so that (J4) vanishes on the
calibration rows. Levels for predictions without such a map are in
[Calibration and coverage](checks.md#several-targets).

## References

- Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
  *Publications de l'Institut de Statistique de l'Université de Paris* 8, 229-231.
- Clark, M. et al. (2004). The Schaake shuffle: a method for reconstructing space-time
  variability in forecasted precipitation and temperature fields. *Journal of
  Hydrometeorology* 5, 243-262.
  [doi:10.1175/1525-7541(2004)005<0243:TSSAMF>2.0.CO;2](https://doi.org/10.1175/1525-7541(2004)005%3C0243:TSSAMF%3E2.0.CO;2)
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional
  covariance matrices. *Journal of Multivariate Analysis* 88, 365-411.
  [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
- Izbicki, R., Shimizu, G. and Stern, R. B. (2022). CD-split and HPD-split: efficient
  conformal regions in high dimensions. *JMLR* 23(87), 1-32.
  [arXiv:2007.12778](https://arxiv.org/abs/2007.12778)
- Wang, Z. et al. (2023). Probabilistic conformal prediction using conditional random
  samples. *AISTATS*. [arXiv:2206.06584](https://arxiv.org/abs/2206.06584)
- Dheur, V. et al. (2025). A unified comparative study with generalized conformity scores
  for multi-output conformal regression. *ICML*.
  [arXiv:2501.10533](https://arxiv.org/abs/2501.10533)
- Dheur, V. and Ben Taieb, S. (2025). Multivariate latent recalibration for conditional
  normalizing flows. *NeurIPS*. [arXiv:2505.16636](https://arxiv.org/abs/2505.16636)
- Braun, S. et al. (2025). Multivariate standardized residuals for conformal prediction.
  [arXiv:2507.20941](https://arxiv.org/abs/2507.20941)
