---
icon: lucide/target
---

# Scoring rules

A scoring rule \(S(F, y)\) assigns a penalty to the forecast \(F\) when \(y\)
happens. It is **proper** if, when \(y \sim G\),

<a id="eq-proper"></a>

$$
\E_{y \sim G}\, S(G, y) \le \E_{y \sim G}\, S(F, y) \quad \text{for every } F,
\tag{S1}
$$

and **strictly proper** if equality holds only for \(F = G\). A proper score
cannot be improved by forecasting something other than what you believe, so it
rewards calibration and sharpness together
([Gneiting and Raftery 2007](https://doi.org/10.1198/016214506000001437)).
Every score below is negatively oriented and averaged over rows.

## Log score

<a id="eq-log-score"></a>

$$
S_{\log}(F, y) = -\log f(y).
\tag{S2}
$$

Strictly proper, local (it looks only at the density at \(y\)) and the basis
of maximum likelihood ([Likelihood losses](likelihood.md)). It is infinite when
\(f(y) = 0\), so it punishes overconfident tails hard.

## CRPS

The continuous ranked probability score compares the predictive CDF with the
step function at the outcome:

<a id="eq-crps"></a>

$$
\CRPS(F, y) = \int_{-\infty}^{\infty} \big( F(z) - \1\{y \le z\} \big)^2 \, dz
= \E_F |X - y| - \tfrac12 \E_F |X - X'|,
\tag{S3}
$$

with \(X, X'\) independent draws from \(F\). It is strictly proper for
distributions with a finite mean, has the units of \(y\), and reduces to the
absolute error when \(F\) is a point mass. Integrating the pinball loss
(Q1) over all levels gives the same number:

<a id="eq-crps-quantile"></a>

$$
\CRPS(F, y) = 2 \int_0^1 \rho_\tau\big(y - F^{-1}(\tau)\big)\, d\tau .
\tag{S4}
$$

### Closed forms

With \(z = (y - \mu)/\sigma\):

<a id="eq-crps-gaussian"></a>

$$
\CRPS\big(\N(\mu, \sigma^2), y\big) = \sigma \left[ z\big(2\Phi(z) - 1\big) + 2\varphi(z) - \frac{1}{\sqrt{\pi}} \right].
\tag{S5}
$$

<a id="eq-crps-laplace"></a>

$$
\CRPS\big(\operatorname{Laplace}(\mu, b), y\big) = b \left[ |z| + e^{-|z|} - \tfrac34 \right],
\qquad z = (y - \mu)/b .
\tag{S6}
$$

For a Student-t with \(\nu > 1\) degrees of freedom, location \(\mu\) and scale
\(\sigma\), with \(F_\nu, f_\nu\) its standard CDF and density and \(B\) the
beta function:

<a id="eq-crps-t"></a>

$$
\CRPS = \sigma \left[ z\big(2F_\nu(z) - 1\big) + 2 f_\nu(z) \frac{\nu + z^2}{\nu - 1}
- \frac{2\sqrt{\nu}\, B\!\left(\tfrac12, \nu - \tfrac12\right)}{(\nu - 1)\, B\!\left(\tfrac12, \tfrac{\nu}{2}\right)^2} \right].
\tag{S7}
$$

Censored and truncated Gaussians have closed forms too: (S15) and (S16) below.
[`crps`][torchregress.metrics.crps] uses these forms where it can, the exact sum for draws,
quantiles and histograms, and 256 draws otherwise.

### From samples

From \(S\) draws \(x_1, \dots, x_S\) of \(F\), the fair (unbiased) estimator
([Ferro 2014](https://doi.org/10.1002/qj.2270)) is

<a id="eq-crps-fair"></a>

$$
\widehat{\CRPS} = \frac{1}{S} \sum_{s=1}^S |x_s - y| - \frac{1}{2 S (S - 1)} \sum_{s \ne t} |x_s - x_t| ,
\tag{S8}
$$

computed in \(O(S \log S)\) after sorting.

## Energy score

The multivariate generalisation of (S3) for \(y \in \R^d\), with
\(\beta \in (0, 2)\):

<a id="eq-energy"></a>

$$
\operatorname{ES}_\beta(F, y) = \E_F \lVert X - y \rVert^\beta - \tfrac12 \E_F \lVert X - X' \rVert^\beta .
\tag{S9}
$$

Strictly proper for \(\beta \in (0, 2)\); \(\beta = 1\) and \(d = 1\) give the
CRPS. It is weak at detecting errors in the dependence between targets.

## Variogram score

Compares pairwise differences of the targets, which makes it sensitive to the
dependence structure ([Scheuerer and Hamill 2015](https://doi.org/10.1175/mwr-d-14-00269.1)):

<a id="eq-variogram"></a>

$$
\operatorname{VS}_p(F, y) = \sum_{j, k = 1}^d w_{jk} \Big( |y_j - y_k|^p - \E_F |X_j - X_k|^p \Big)^2 .
\tag{S10}
$$

Proper, not strictly proper (it cannot see a shift of all targets by the same
amount). \(p = 0.5\) is the common choice.

## Dawid-Sebastiani score

Uses only the predictive mean and covariance
([Dawid and Sebastiani 1999](https://doi.org/10.1214/aos/1018031101)):

<a id="eq-dss"></a>

$$
\operatorname{DS}(F, y) = \log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu) .
\tag{S11}
$$

Proper for any \(F\) with finite second moments; for a Gaussian it equals
twice the log score minus \(d \log 2\pi\).

## Interval score

For a central \((1 - \alpha)\) interval \([l, u]\)
([Gneiting and Raftery 2007](https://doi.org/10.1198/016214506000001437), section 6.2):

<a id="interval-score"></a>
<a id="eq-interval-score"></a>

$$
\operatorname{IS}_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)\,\1\{y < l\} + \frac{2}{\alpha}(y - u)\,\1\{y > u\} .
\tag{S12}
$$

The width term rewards sharp intervals, the other two penalise misses in
proportion to their distance. It is proper for the pair of quantiles
\((q_{\alpha/2}, q_{1 - \alpha/2})\) and equals \(2/\alpha\) times the sum of the
two pinball losses (Q1) at those levels.

## Calibration: PIT and coverage

The probability integral transform of an outcome is

<a id="eq-pit"></a>

$$
u = F(y \given x) .
\tag{S13}
$$

If the forecasts are calibrated, \(u\) is uniform on \([0, 1]\): a PIT
histogram that is U-shaped means too narrow, hump-shaped means too wide,
sloped means biased. Empirical coverage of intervals,

<a id="eq-coverage"></a>

$$
\widehat{c} = \frac{1}{n} \sum_{i=1}^n \1\{ l_i \le y_i \le u_i \},
\tag{S14}
$$

should be close to \(1 - \alpha\); with \(n\) test rows its standard error is
about \(\sqrt{\alpha(1-\alpha)/n}\). Calibration is necessary, not sufficient:
the climatological forecast is calibrated and useless. A proper score checks
both.

## Calibration of a vector

For several targets, a level in \([0, 1]\) replaces the PIT. Both levels are uniform for a
calibrated prediction; (S17) piles up near 1 for an over-confident one, (S18) near 0 and 1.

**Highest density** ([`hpd_level`][torchregress.metrics.hpd_level]): the mass of the smallest
region that contains \(y\),

<a id="eq-hpd-level"></a>

$$
h = \Prob_{y' \sim F}\big( f(y') > f(y) \big) .
\tag{S17}
$$

**Distance to a reference** ([`tarp_level`][torchregress.metrics.tarp_level];
[Lemos et al. 2023](https://arxiv.org/abs/2302.03026)): from draws alone, with a point \(r\)
that does not depend on \(y\),

<a id="eq-tarp"></a>

$$
t = \Prob_{y' \sim F}\big( \lVert y' - r \rVert < \lVert y - r \rVert \big) .
\tag{S18}
$$

**Ranks** ([`sbc_ranks`][torchregress.metrics.sbc_ranks];
[Talts et al. 2018](https://arxiv.org/abs/1804.06788)): the rank of each target among \(S\)
draws is uniform on \(\{0, \dots, S\}\). So is the rank of any summary of the whole vector
([`multivariate_ranks`][torchregress.metrics.multivariate_ranks]).

Such checks are averages over rows. To see where the coverage fails, use
[`conditional_coverage`][torchregress.metrics.conditional_coverage].

## Censored and truncated Gaussians

For \(F = \N(\mu, \sigma^2)\) restricted to \([l, u]\), write
\(a = (l - \mu)/\sigma\), \(b = (u - \mu)/\sigma\), \(z = (y - \mu)/\sigma\) and
\(z_c = \min(\max(z, a), b)\). With

$$
K(t) = t\,\Phi(t)^2 + 2\Phi(t)\varphi(t) - \frac{\Phi(\sqrt2\, t)}{\sqrt\pi}
= \int_{-\infty}^{t} \Phi(s)^2\, ds ,
$$

the CRPS of the censored Gaussian ([`censor`][torchregress.distributions.censor],
masses \(\Phi(a)\) at \(l\) and \(1 - \Phi(b)\) at \(u\)) is

<a id="eq-crps-censored"></a>

$$
\CRPS = \sigma \big[ K(z_c) - K(a) + K(-z_c) - K(-b) + |z - z_c| \big],
\tag{S15}
$$

and that of the truncated Gaussian
([`truncate`][torchregress.distributions.truncate]), with
\(Z = \Phi(b) - \Phi(a)\) and \(J(l', u', c) = \int_{l'}^{u'} (\Phi(s) - c)^2\, ds\)
(closed form through \(K\) and \(\int \Phi = t\Phi(t) + \varphi(t)\)), is

<a id="eq-crps-truncated"></a>

$$
\CRPS = \sigma \left[ \frac{J\big(a, z_c, \Phi(a)\big) + J\big(-b, -z_c, \Phi(-b)\big)}{Z^2} + |z - z_c| \right].
\tag{S16}
$$

Both match the censored and truncated normal scores of
[Jordan, Krüger and Lerch (2019)](https://doi.org/10.18637/jss.v090.i12).

## References

- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
  prediction, and estimation. *JASA* 102, 359-378.
  [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
- Hersbach, H. (2000). Decomposition of the continuous ranked probability score
  for ensemble prediction systems. *Weather and Forecasting* 15, 559-570.
  [doi:10.1175/1520-0434(2000)015<0559:DOTCRP>2.0.CO;2](https://doi.org/10.1175/1520-0434(2000)015%3C0559:DOTCRP%3E2.0.CO;2)
- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *QJRMS* 140,
  1917-1923. [doi:10.1002/qj.2270](https://doi.org/10.1002/qj.2270)
- Scheuerer, M. and Hamill, T. M. (2015). Variogram-based proper scoring rules
  for probabilistic forecasts of multivariate quantities. *Monthly Weather
  Review* 143, 1321-1334.
  [doi:10.1175/mwr-d-14-00269.1](https://doi.org/10.1175/mwr-d-14-00269.1)
- Dawid, A. P. and Sebastiani, P. (1999). Coherent dispersion criteria for
  optimal experimental design. *Annals of Statistics* 27, 65-81.
  [doi:10.1214/aos/1018031101](https://doi.org/10.1214/aos/1018031101)
- Gneiting, T. and Katzfuss, M. (2014). Probabilistic forecasting. *Annual
  Review of Statistics and Its Application* 1, 125-151.
  [doi:10.1146/annurev-statistics-062713-085831](https://doi.org/10.1146/annurev-statistics-062713-085831)
- Jordan, A., Krüger, F. and Lerch, S. (2019). Evaluating probabilistic
  forecasts with scoringRules. *Journal of Statistical Software* 90(12), 1-37.
  [doi:10.18637/jss.v090.i12](https://doi.org/10.18637/jss.v090.i12)
- Talts, S. et al. (2018). Validating Bayesian inference algorithms with simulation-based
  calibration. [arXiv:1804.06788](https://arxiv.org/abs/1804.06788)
- Lemos, P. et al. (2023). Sampling-based accuracy testing of posterior estimators for general
  inference. *ICML*. [arXiv:2302.03026](https://arxiv.org/abs/2302.03026)
