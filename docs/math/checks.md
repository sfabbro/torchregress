---
icon: lucide/list-checks
---

# Calibration and coverage

A proper score ranks predictions. The quantities on this page say what is wrong with one: its
levels, its coverage, its correlations or its ranking of the rows.

## Probability integral transform

The level of an outcome under its prediction ([`pit`][torchregress.metrics.pit]) is

<a id="eq-pit"></a>

$$
u = F(y \given x) .
\tag{V1}
$$

If the predictions are right, \(u\) is uniform on \([0, 1]\). A U-shaped histogram means too
narrow, a hump too wide, a slope biased.

**Jumps.** Where \(F\) jumps at \(y\), \(u\) is drawn uniformly over the jump, which keeps it exactly
uniform ([Czado, Gneiting and Held 2009](https://doi.org/10.1111/j.1541-0420.2009.01191.x)):

| Prediction | \(u\) is drawn between |
|:--|:--|
| counts, a limit, a value with a probability of its own | \(F(y^-)\) and \(F(y)\) |
| quantiles at levels \(\tau_1 < \dots < \tau_Q\), of which \(\tau_i\) to \(\tau_j\) have the value \(y\) | \(\tau_i\) and \(\tau_j\) |
| the same, with \(y\) beyond the outer quantiles | \(0\) and \(\tau_1\), or \(\tau_Q\) and \(1\) |
| \(S\) draws, \(b\) of them below \(y\) and \(e\) equal to it | \(\frac{b}{S+1}\) and \(\frac{b+e+1}{S+1}\) |

The last line holds since a target from the predicted distribution is one more of its draws
([Hamill 2001](https://doi.org/10.1175/1520-0493%282001%29129%3C0550:IORHFV%3E2.0.CO;2)).

**Distance from uniform.** With \(\hat F_u\) the empirical CDF of \(n\) levels
([`pit_ks`][torchregress.metrics.pit_ks], [`pit_cvm`][torchregress.metrics.pit_cvm]):

<a id="eq-ks"></a>

$$
\mathrm{KS} = \max_{u} \big| \hat F_u(u) - u \big|, \qquad
\mathrm{CvM} = \int_0^1 \big( \hat F_u(u) - u \big)^2 du .
\tag{V2}
$$

**Calibration error.** The mean gap at \(K\) levels \(\tau_k\)
([`calibration_error`][torchregress.metrics.calibration_error];
[Kuleshov, Fenner and Ermon 2018](https://arxiv.org/abs/1807.00263)), by default 0.05, 0.1, ..., 0.95:

<a id="eq-calibration-error"></a>

$$
\mathrm{CE} = \frac1K \sum_{k=1}^K \Big| \frac1n \sum_{i=1}^n \1\{F(y_i \given x_i) \le \tau_k\} - \tau_k \Big| .
\tag{V3}
$$

**Marginal calibration.** Do the predictions, averaged over the rows, reproduce the distribution
of the targets? With \(\hat G\) the empirical CDF of the targets and \(q_k\) its quantiles
([`marginal_calibration_error`][torchregress.metrics.marginal_calibration_error];
[Gneiting, Balabdaoui and Raftery 2007](https://doi.org/10.1111/j.1467-9868.2007.00587.x)):

<a id="eq-marginal-calibration"></a>

$$
\mathrm{MCE} = \frac1K \sum_{k=1}^K \Big| \frac1n \sum_{i=1}^n F(q_k \given x_i) - \hat G(q_k) \Big| .
\tag{V4}
$$

Calibration is necessary, not sufficient: predicting the distribution of all the targets for every
row passes each of these checks and is useless. A [proper score](scores.md) sees the difference.

## Coverage

The share of the targets inside their intervals or sets \(C(x_i)\)
([`coverage`][torchregress.metrics.coverage]),

<a id="eq-coverage"></a>

$$
\widehat{c} = \frac{1}{n} \sum_{i=1}^n \1\{ y_i \in C(x_i) \},
\tag{V5}
$$

should be close to \(1 - \alpha\); its standard error is about \(\sqrt{\alpha(1-\alpha)/n}\).
Intervals that cover 99% of the easy rows and 60% of the hard ones can still average to 90%, so
write \(Z_i = \1\{y_i \in C(x_i)\}\) and ask where the misses are.

**By group** ([`coverage_by_group`][torchregress.metrics.coverage_by_group]). The Wilson interval
of each of \(G\) groups, with \(n\) rows and coverage \(\hat p\) in the group and
\(z = \Phi^{-1}\big(1 - \tfrac{1 - \gamma}{2G}\big)\), so that all of them hold together with
probability \(\gamma\):

<a id="eq-wilson"></a>

$$
\frac{1}{1 + z^2/n} \left[ \hat p + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat p (1 - \hat p)}{n} + \frac{z^2}{4n^2}} \right] .
\tag{V6}
$$

**As a function of \(x\)** ([`conditional_coverage`][torchregress.metrics.conditional_coverage];
[Dalmasso et al. 2024](https://arxiv.org/abs/2107.03920)). Logistic regression of \(Z\) on a
polynomial basis \(\phi(x)\) with \(K\) terms and coefficient covariance \(V\); the band holds at
all \(x\) together (Scheffé):

<a id="eq-coverage-curve"></a>

$$
\operatorname{logit} \widehat{\Prob}(Z = 1 \given x) = \hat\beta^\top \phi(x)
\pm \sqrt{\chi^2_{K,\gamma}\; \phi(x)^\top V\, \phi(x)} .
\tag{V7}
$$

**As one number** ([`conditional_coverage_gap`][torchregress.metrics.conditional_coverage_gap];
[Braun et al. 2026](https://arxiv.org/abs/2512.11779)). If the coverage is \(1 - \alpha\) at every
\(x\), no classifier \(h\), fitted out of fold, predicts \(Z\) better than that constant:

<a id="eq-coverage-gap"></a>

$$
\mathrm{ERT} = \frac1n \sum_{i=1}^n \Big[ \big(1 - \alpha - Z_i\big)^2 - \big(h(x_i) - Z_i\big)^2 \Big] .
\tag{V8}
$$

A gap above its standard error shows that the coverage depends on \(x\), or is off on average. A
gap near zero proves nothing: \(h\) may be too weak.

**In the worst slab** ([`worst_slab_coverage`][torchregress.metrics.worst_slab_coverage];
[Cauchois, Gupta and Duchi 2021](https://arxiv.org/abs/2004.10181)). Over random directions \(v\),
the slab with a share of at least \(\delta\) of the rows and the lowest coverage, found on one half
of the rows and measured on the other:

<a id="eq-worst-slab"></a>

$$
\min_{v,\, a < b} \; \Prob\big( Z = 1 \given a \le v^\top x \le b \big)
\quad \text{with} \quad \Prob( a \le v^\top x \le b ) \ge \delta .
\tag{V9}
$$

## Several targets

For a vector, a level in \([0, 1]\) replaces the PIT. Both levels below are uniform for a
calibrated prediction; (V10) piles up near 1 for an over-confident one, (V11) near 0 and 1.

**Highest density** ([`hpd_level`][torchregress.metrics.hpd_level],
[`hpd_coverage`][torchregress.metrics.hpd_coverage]): the mass of the smallest region that
contains \(y\),

<a id="eq-hpd-level"></a>

$$
h = \Prob_{y' \sim F}\big( f(y') > f(y) \big) .
\tag{V10}
$$

**Distance to a reference** ([`tarp_level`][torchregress.metrics.tarp_level];
[Lemos et al. 2023](https://arxiv.org/abs/2302.03026)): from draws alone, with a point \(r\)
that does not depend on \(y\),

<a id="eq-tarp"></a>

$$
t = \Prob_{y' \sim F}\big( \lVert y' - r \rVert < \lVert y - r \rVert \big) .
\tag{V11}
$$

**Ranks** ([`sbc_ranks`][torchregress.metrics.sbc_ranks];
[Talts et al. 2018](https://arxiv.org/abs/1804.06788)): among \(S\) draws \(y^{(s)}\) of a
right prediction, the rank of each target

<a id="eq-sbc-rank"></a>

$$
r_j = \#\{ s : y^{(s)}_j < y_j \} \sim \operatorname{Uniform}\{0, \dots, S\},
\tag{V12}
$$

with ties in random order. So is the rank of any summary of the whole vector
([`multivariate_ranks`][torchregress.metrics.multivariate_ranks];
[Allen, Ziegel and Ginsbourger 2024](https://arxiv.org/abs/2307.05846)).
[`rank_pvalues`][torchregress.metrics.rank_pvalues] tests uniformity with a chi-square test over
bins of ranks.

**Covariance.** With residuals \(r_i = y_i - \mu_i\) and predicted covariance \(\Sigma_i\)
([`reduced_chi2`][torchregress.metrics.reduced_chi2]), over the \(d_i\) observed targets of each
row:

<a id="eq-reduced-chi2"></a>

$$
\chi^2_{\mathrm{red}} = \frac{\sum_i r_i^\top \Sigma_i^{-1} r_i}{\sum_i d_i},
\tag{V13}
$$

1 on average when the covariance is right, above 1 when it is too small. Correlations have their own
check, the predicted ones against those of the standardised residuals
([`dependence_error`][torchregress.metrics.dependence_error]):

<a id="eq-dependence-error"></a>

$$
\Big\lVert \tfrac1n \textstyle\sum_i \rho(x_i) - \widehat{\operatorname{corr}}(r / \sigma) \Big\rVert_{\mathrm F} ,
\tag{V14}
$$

and so does their use: the error of each target predicted from the others by the conditional
Gaussian mean ([`task_agnostic_correlations`][torchregress.metrics.task_agnostic_correlations];
[Shukla, Salzmann and Alahi 2024](https://arxiv.org/abs/2310.18953)), with the precision
\(P_i = \Sigma_i^{-1}\):

<a id="eq-tac"></a>

$$
\mathrm{TAC} = \frac{1}{nd} \sum_{i=1}^n \sum_{j=1}^d \left| \frac{(P_i r_i)_j}{(P_i)_{jj}} \right| .
\tag{V15}
$$

## Which rows to trust

Sort the rows by their uncertainty. The risk at coverage \(c\) is the mean loss \(\ell_i\) of the
\(cn\) most certain rows, and its area sums up the ranking
([`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve];
[Geifman and El-Yaniv 2017](https://arxiv.org/abs/1705.08500)). Rows with the same uncertainty
count with their mean loss:

<a id="eq-risk-coverage"></a>

$$
R(c) = \frac{1}{cn} \sum_{i \,\in\, \text{lowest } cn} \ell_i, \qquad
\mathrm{AURC} = \int_0^1 R(c)\, dc .
\tag{V16}
$$

An uninformative uncertainty gives the mean loss at every \(c\); sorting by the loss itself gives
the best possible curve. Calibration and ranking are different: an uncertainty can have one without
the other.

Rows unlike the training data are far from its features in the metric of their covariance
([`mahalanobis_distance`][torchregress.metrics.mahalanobis_distance];
[Lee et al. 2018](https://arxiv.org/abs/1807.03888)):

<a id="eq-mahalanobis"></a>

$$
m(h) = \sqrt{ (h - \bar h)^\top \hat\Sigma_h^{-1} (h - \bar h) } .
\tag{V17}
$$

## Point scores

With \(e_i = \yhat_i - y_i\), and \(\langle \cdot \rangle\) the weighted mean ([N1](index.md#eq-reduction)):

| Function | Definition | |
|:--|:--|:--|
| [`mse`][torchregress.metrics.mse], [`rmse`][torchregress.metrics.rmse] | \(\langle e^2 \rangle\), \(\sqrt{\langle e^2 \rangle}\) | least for the mean |
| [`mae`][torchregress.metrics.mae] | \(\langle \lvert e \rvert \rangle\) | least for the median |
| [`r2`][torchregress.metrics.r2] | \(1 - \langle e^2 \rangle / \langle (y - \bar y)^2 \rangle\) | averaged over the targets |
| [`bias`][torchregress.metrics.bias] | \(\langle e \rangle\) | |
| [`nmad`][torchregress.metrics.nmad] | \(1.4826 \operatorname{med} \lvert e - \operatorname{med}(e) \rvert\) | \(\sigma\) for Gaussian errors; outliers do not move it |
| [`outlier_fraction`][torchregress.metrics.outlier_fraction] | \(\langle \1\{\lvert e \rvert > t\} \rangle\) | |
| [`attenuation_factor`][torchregress.metrics.attenuation_factor] | slope of \(\yhat\) on \(y\) by least squares | below 1: a compressed range |

`relative=True` divides \(e_i\) by \(1 + y_i\), the convention for photometric redshifts.

**Order.** The share of comparable pairs that the prediction orders correctly, ties counting half
([`concordance_index`][torchregress.metrics.concordance_index];
[Harrell et al. 1982](https://doi.org/10.1001/jama.1982.03320430047030)):

<a id="eq-concordance"></a>

$$
C = \frac{1}{|\mathcal P|} \sum_{(i, j) \in \mathcal P}
\Big[ \1\{\yhat_i < \yhat_j\} + \tfrac12 \1\{\yhat_i = \yhat_j\} \Big] ,
\tag{V18}
$$

where \((i, j) \in \mathcal P\) if row \(i\) is observed and either \(j\) is observed with
\(y_i < y_j\) or \(j\) is known only to be at least \(y_j \ge y_i\).

**Ordered classes.** Agreement beyond chance between predicted and true classes, with the
confusion matrix \(O\) and the one \(E\) expected from the class counts alone
([`quadratic_weighted_kappa`][torchregress.metrics.quadratic_weighted_kappa];
[Cohen 1968](https://doi.org/10.1037/h0026256)):

<a id="eq-kappa"></a>

$$
\kappa = 1 - \frac{\sum_{jk} (j - k)^2\, O_{jk}}{\sum_{jk} (j - k)^2\, E_{jk}} .
\tag{V19}
$$

## Frozen features

Two numbers say whether features \(h_i\), standardised, are arranged by the target, before any
readout is trained ([`representation_geometry_report`][torchregress.metrics.representation_geometry_report]).
The gap between neighbours, over the \(k\) nearest rows \(\mathcal N_k(i)\), and the order of the
distances:

<a id="eq-neighbour-gap"></a>

$$
\frac{1}{\operatorname{sd}(y)} \operatorname*{med}_i \; \frac1k \sum_{j \in \mathcal N_k(i)} |y_i - y_j|,
\qquad
\operatorname{Spearman}\big( \lVert h_i - h_j \rVert,\; |y_i - y_j| \big)_{i < j} .
\tag{V20}
$$

## Error bars

Rows of one field, patient or day are not independent, and resampling single rows understates the
error. The block bootstrap ([`block_bootstrap_ci`][torchregress.metrics.block_bootstrap_ci]) draws
the \(B\) blocks with replacement, keeps every row of each, recomputes any statistic \(T\), and
reports the quantiles of the replicates \(T^*\):

<a id="eq-block-bootstrap"></a>

$$
\big[\, Q_{\alpha/2}(T^*),\; Q_{1 - \alpha/2}(T^*) \,\big] .
\tag{V21}
$$

It needs tens of blocks, and covers the choice of the test rows, not a new training run. To compare
two models, let \(T\) be the difference of their scores.

## References

- Allen, S., Ziegel, J. and Ginsbourger, D. (2024). Assessing the calibration of multivariate
  probabilistic forecasts. *QJRMS* 150, 1315-1335. [arXiv:2307.05846](https://arxiv.org/abs/2307.05846)
- Braun, S., Holzmüller, D., Jordan, M. I. and Bach, F. (2026). Conditional coverage diagnostics
  for conformal prediction. *ICML*. [arXiv:2512.11779](https://arxiv.org/abs/2512.11779)
- Cauchois, M., Gupta, S. and Duchi, J. (2021). Knowing what you know: valid and validated
  confidence sets in multiclass and multilabel prediction. *JMLR* 22(81), 1-42.
  [arXiv:2004.10181](https://arxiv.org/abs/2004.10181)
- Cohen, J. (1968). Weighted kappa: nominal scale agreement provision for scaled disagreement or
  partial credit. *Psychological Bulletin* 70, 213-220.
  [doi:10.1037/h0026256](https://doi.org/10.1037/h0026256)
- Czado, C., Gneiting, T. and Held, L. (2009). Predictive model assessment for count data.
  *Biometrics* 65, 1254-1261.
  [doi:10.1111/j.1541-0420.2009.01191.x](https://doi.org/10.1111/j.1541-0420.2009.01191.x)
- Dalmasso, N., Masserano, L., Zhao, D., Izbicki, R. and Lee, A. B. (2024). Likelihood-free
  frequentist inference: bridging classical statistics and machine learning for reliable
  simulator-based inference. *Electronic Journal of Statistics* 18, 5045-5090.
  [arXiv:2107.03920](https://arxiv.org/abs/2107.03920)
- Geifman, Y. and El-Yaniv, R. (2017). Selective classification for deep neural networks.
  *NeurIPS*. [arXiv:1705.08500](https://arxiv.org/abs/1705.08500)
- Gneiting, T., Balabdaoui, F. and Raftery, A. E. (2007). Probabilistic forecasts, calibration and
  sharpness. *JRSS B* 69, 243-268.
  [doi:10.1111/j.1467-9868.2007.00587.x](https://doi.org/10.1111/j.1467-9868.2007.00587.x)
- Hamill, T. M. (2001). Interpretation of rank histograms for verifying ensemble forecasts.
  *Monthly Weather Review* 129, 550-560.
  [doi:10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2](https://doi.org/10.1175/1520-0493%282001%29129%3C0550:IORHFV%3E2.0.CO;2)
- Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L. and Rosati, R. A. (1982). Evaluating the
  yield of medical tests. *JAMA* 247, 2543-2546.
  [doi:10.1001/jama.1982.03320430047030](https://doi.org/10.1001/jama.1982.03320430047030)
- Kuleshov, V., Fenner, N. and Ermon, S. (2018). Accurate uncertainties for deep learning using
  calibrated regression. *ICML*. [arXiv:1807.00263](https://arxiv.org/abs/1807.00263)
- Lee, K., Lee, K., Lee, H. and Shin, J. (2018). A simple unified framework for detecting
  out-of-distribution samples and adversarial attacks. *NeurIPS*.
  [arXiv:1807.03888](https://arxiv.org/abs/1807.03888)
- Lemos, P., Coogan, A., Hezaveh, Y. and Perreault-Levasseur, L. (2023). Sampling-based accuracy
  testing of posterior estimators for general inference. *ICML*.
  [arXiv:2302.03026](https://arxiv.org/abs/2302.03026)
- Shukla, M., Salzmann, M. and Alahi, A. (2024). TIC-TAC: a framework for improved covariance
  estimation in deep heteroscedastic regression. *ICML*.
  [arXiv:2310.18953](https://arxiv.org/abs/2310.18953)
- Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). Validating Bayesian
  inference algorithms with simulation-based calibration.
  [arXiv:1804.06788](https://arxiv.org/abs/1804.06788)
