---
icon: lucide/waves
---

# Likelihood losses

A network that outputs the parameters of a distribution \(F_\theta(\cdot \given x)\)
is trained by minimising the average negative log-likelihood (NLL), the log
score of [Scoring rules](scores.md#eq-log-score):

<a id="eq-nll"></a>

$$
\mathcal{L}(\theta) = -\frac{1}{n} \sum_{i=1}^n \log f_\theta(y_i \given x_i).
\tag{L1}
$$

The log score is strictly proper, so in the large-sample limit the minimiser is
the true conditional distribution when the family contains it. Choosing a
family is choosing a noise model: a fixed-variance Gaussian gives the mean
squared error, a fixed-scale Laplace the mean absolute error.

## Gaussian

<a id="gaussian-nll"></a>

### Diagonal (heteroscedastic)

The head predicts \(\mu(x)\) and \(\log \sigma^2(x)\) for each target
([`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss];
[Nix and Weigend 1994](https://doi.org/10.1109/icnn.1994.374138)):

<a id="eq-gaussian-nll"></a>

$$
\ell(y; \mu, \sigma^2) = \tfrac{1}{2} \log(2\pi\sigma^2) + \frac{(y - \mu)^2}{2\sigma^2}.
\tag{L2}
$$

The constant \(\tfrac12\log 2\pi\) is kept, so values compare across losses
and with `torch.distributions.Normal.log_prob`. With a fixed variance
(`fixed_variance=s2`), (L2) is the squared error up to a constant and a factor.

Minimising (L2) jointly in \(\mu\) and \(\sigma^2\) can stall the mean on hard
rows, because the gradient in \(\mu\) is scaled by \(1/\sigma^2\). Two fixes:

<a id="eq-beta-nll"></a>

$$
\ell_\beta = \operatorname{sg}\!\left[\sigma^{2\beta}\right] \ell(y; \mu, \sigma^2),
\qquad \beta \in [0, 1],
\tag{L3}
$$

the \(\beta\)-NLL of [Seitzer et al. 2022](https://arxiv.org/abs/2203.09168)
([`BetaNLLLoss`][torchregress.losses.BetaNLLLoss]), where
\(\operatorname{sg}\) stops the gradient; \(\beta = 0\) is (L2) and \(\beta = 1\)
gives the mean the gradient of the squared error. And the faithful objective
of [Stirn et al. 2022](https://arxiv.org/abs/2212.09184)
([`FaithfulGaussianLoss`][torchregress.losses.FaithfulGaussianLoss]):

<a id="eq-faithful"></a>

$$
\ell_{\text{faithful}} = \lambda_\mu (y - \mu)^2
+ \lambda_v \left[ \tfrac12 \log(2\pi\sigma^2) + \frac{(y - \operatorname{sg}[\mu])^2}{2\sigma^2} \right],
\tag{L4}
$$

in which the mean learns only from the squared error and the variance only
from the likelihood.

### Full and low-rank covariance

For \(d\) correlated targets with covariance \(\Sigma(x)\)
([`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss]):

<a id="eq-mvn-nll"></a>

$$
\ell(y; \mu, \Sigma) = \tfrac12 \left[ d \log 2\pi + \log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu) \right].
\tag{L5}
$$

A head usually predicts a Cholesky factor \(L\) with positive diagonal and
passes \(\Sigma = L L^\top\); the loss then needs
\(\log\det\Sigma = 2\sum_j \log L_{jj}\) and one triangular solve for the
quadratic form. With many targets, a low-rank plus
diagonal covariance \(\Sigma = W W^\top + D\), \(W \in \R^{d \times k}\)
([`LowRankGaussianLoss`][torchregress.losses.LowRankGaussianLoss]), costs
\(O(d k^2)\) through the Woodbury identity and the matrix determinant lemma:

<a id="eq-lowrank"></a>

$$
\Sigma^{-1} = D^{-1} - D^{-1} W (I_k + W^\top D^{-1} W)^{-1} W^\top D^{-1},
\qquad
\det\Sigma = \det(I_k + W^\top D^{-1} W)\,\det D .
\tag{L6}
$$

## Student-t

Heavy-tailed noise around the predicted location \(\mu\), with scale \(s\)
and \(\nu\) degrees of freedom
([`StudentTLoss`][torchregress.losses.StudentTLoss]; \(s\) and \(\nu\) are
set at construction, \(\nu = 1\) is the Cauchy and \(\nu \to \infty\) the
Gaussian):

<a id="eq-student-t"></a>

$$
\ell = -\log\Gamma\!\left(\tfrac{\nu+1}{2}\right) + \log\Gamma\!\left(\tfrac{\nu}{2}\right)
+ \tfrac12 \log(\nu\pi s^2) + \tfrac{\nu+1}{2} \log\!\left(1 + \frac{(y-\mu)^2}{\nu s^2}\right).
\tag{L7}
$$

The influence of a large residual decays like \(1/r\), so a Student-t fit is
also a robust fit ([Robust estimation](robust.md)).

## Mixtures

A mixture density network (Bishop 1994)
predicts \(K\) weights \(\pi_k\) (a softmax), means and scales
([`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss]):

<a id="eq-mdn"></a>

$$
\ell = -\log \sum_{k=1}^K \pi_k\, \N(y; \mu_k, \Sigma_k),
\tag{L8}
$$

computed with a log-sum-exp for stability. Mixtures fit multimodal targets
that no single Gaussian can.

## Normalizing flows

A flow maps \(y\) to a base variable \(u = g_\theta(y; x)\) with a simple
density \(p_U\) through an invertible map
([`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss];
[Papamakarios et al. 2021](https://arxiv.org/abs/1912.02762)):

<a id="eq-flow"></a>

$$
\ell = -\log p_U\big(g_\theta(y; x)\big) - \log \left| \det \frac{\partial g_\theta(y; x)}{\partial y} \right| .
\tag{L9}
$$

## Counts and positive targets

For counts with rate \(\lambda(x) > 0\)
([`PoissonDevianceLoss`][torchregress.losses.PoissonDevianceLoss];
[McCullagh and Nelder 1989](https://doi.org/10.1007/978-1-4899-3242-6)):

<a id="eq-poisson"></a>

$$
\ell_{\text{Poisson}} = \lambda - y \log\lambda + \log y!,
\qquad
D(y, \lambda) = 2\left[ y \log\frac{y}{\lambda} - (y - \lambda) \right].
\tag{L10}
$$

The deviance \(D\) is twice the NLL minus its value at \(\lambda = y\); both
have the same minimiser. The negative binomial adds a dispersion parameter for
counts whose variance exceeds their mean; the Tweedie family
([Jørgensen 1987](https://doi.org/10.1111/j.2517-6161.1987.tb01685.x)), with
variance \(\phi\mu^p\), covers Poisson (\(p = 1\)), compound Poisson-gamma
(\(1 < p < 2\), zeros plus positive values) and gamma (\(p = 2\)).

## References

- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
  prediction, and estimation. *JASA* 102, 359-378.
  [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
- Nix, D. A. and Weigend, A. S. (1994). Estimating the mean and variance of the
  target probability distribution. *ICNN*.
  [doi:10.1109/icnn.1994.374138](https://doi.org/10.1109/icnn.1994.374138)
- Seitzer, M. et al. (2022). On the pitfalls of heteroscedastic uncertainty
  estimation with probabilistic neural networks. *ICLR*.
  [arXiv:2203.09168](https://arxiv.org/abs/2203.09168)
- Stirn, A. et al. (2023). Faithful heteroscedastic regression with neural
  networks. *AISTATS*. [arXiv:2212.09184](https://arxiv.org/abs/2212.09184)
- Papamakarios, G. et al. (2021). Normalizing flows for probabilistic modeling
  and inference. *JMLR* 22. [arXiv:1912.02762](https://arxiv.org/abs/1912.02762)
