---
icon: lucide/gauge
---

# Recalibration and shift

Repairs of a finished prediction \(F(\cdot \given x)\) from held-out rows. Each keeps the model
and returns a new distribution. None gives calibration at every single \(x\).

## Variance scaling

A prediction with mean \(\mu_i\) and variance \(v_i\) gets the variance \(T v_i\)
([`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler]):

<a id="eq-temperature"></a>

$$
T = \frac1n \sum_{i=1}^n \frac{(y_i - \mu_i)^2}{v_i},
\qquad \text{which maximises} \quad \sum_i \log \N(y_i;\, \mu_i,\, T v_i) .
\tag{K1}
$$

With `power` and `floor` the variance becomes \(T v_0 (v / v_0)^{1 + c} + f\), with \(v_0\) the
median variance, fitted by maximum likelihood.

## PIT recalibration

If the [PIT](checks.md#eq-pit) \(u = F(y \given x)\) has the CDF \(G\) instead of a uniform one,
\(G \circ F\) is calibrated ([`PITCalibrator`][torchregress.calibration.PITCalibrator];
[Kuleshov, Fenner and Ermon 2018](https://arxiv.org/abs/1807.00263)):

<a id="eq-pit-map"></a>

$$
F'(y \given x) = G\big( F(y \given x) \big),
\qquad
G\big( u_{(k)} \big) = \frac{k}{n + 1},
\qquad
f'(y \given x) = G'\big( F(y \given x) \big)\, f(y \given x),
\tag{K2}
$$

with \(u_{(1)} < \dots < u_{(n)}\) the sorted PIT values of the held-out rows and a smooth
increasing curve between them. If those rows and the test row are exchangeable, the new PIT
is below \(k / (n + 1)\) with probability exactly \(k / (n + 1)\) at each knot \(k\), on average
over \(x\).
[`BinnedPITCalibrator`][torchregress.calibration.BinnedPITCalibrator] fits one \(G\) per cell of
the covariates.

## Isotonic regression

Predictions in the right order but biased ([`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator]):

<a id="eq-isotonic"></a>

$$
\hat g = \argmin_{g \text{ non-decreasing}} \sum_i \big( y_i - g(\mu_i) \big)^2 .
\tag{K3}
$$

## Confused bins

A histogram with the masses \(p_1, \dots, p_K\) that takes targets of one bin for targets of another
([`DirichletCalibrator`][torchregress.calibration.DirichletCalibrator];
[Kull et al. 2019](https://arxiv.org/abs/1910.12656)):

<a id="eq-dirichlet"></a>

$$
p'_k = \frac{p_k \exp\big( b_k + \sum_j W_{kj} \log p_j \big)}{\sum_l p_l \exp\big( b_l + \sum_j W_{lj} \log p_j \big)},
\qquad
(b, W) = \argmax \; \sum_i \log p'_{k(y_i)}(x_i) - \lambda \big( \lVert b \rVert^2 + \lVert W \rVert^2 \big) .
\tag{K4}
$$

If the masses predicted for the targets of bin \(k\) follow a Dirichlet law with the parameters
\(\alpha_k\), this is Bayes' rule, with \(W_{kj} = \alpha_{kj} - \delta_{kj}\) up to a term that is the
same for all \(k\).

## Covariate shift

The inputs move, \(p_t(x) \ne p_s(x)\), and \(p(y \given x)\) does not. A logistic regression
between the two samples, with the same total weight for both, gives the density ratio
([`DensityRatio`][torchregress.test_time.DensityRatio];
[Bickel, Brückner and Scheffer 2009](https://jmlr.org/papers/v10/bickel09a.html)):

<a id="eq-density-ratio"></a>

$$
w(x) = \frac{p_t(x)}{p_s(x)} = \frac{\Prob(\text{target} \given x)}{\Prob(\text{source} \given x)} = \exp(a + b^\top x),
\qquad
\E_t[h(x, y)] = \E_s[w(x)\, h(x, y)] .
\tag{K5}
$$

Weighted [conformal prediction](conformal.md#eq-weighted-conformal) and weighted losses use it.

## Label shift

The frequencies of the labels move, \(p_t(y) \ne p_s(y)\), and \(p(x \given y)\) does not
([`LabelShift`][torchregress.test_time.LabelShift];
[Saerens, Latinne and Decaestecker 2002](https://doi.org/10.1162/089976602753284446)):

<a id="eq-label-shift"></a>

$$
p_t(y \given x) \propto r(y)\, p_s(y \given x),
\qquad
r = \frac{p_t(y)}{p_s(y)} = \argmax_r \sum_{i \in \text{target}} \log \int r(y)\, p_s(y \given x_i)\, dy
\quad \text{with} \int r(y)\, p_s(y)\, dy = 1 .
\tag{K6}
$$

It needs calibrated predictions and no target labels. For a continuous \(y\), \(\log r\) is
kept smooth by a penalty.

## References

- Guo, C. et al. (2017). On calibration of modern neural networks. *ICML*.
  [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- Kuleshov, V., Fenner, N. and Ermon, S. (2018). Accurate uncertainties for deep learning
  using calibrated regression. *ICML*. [arXiv:1807.00263](https://arxiv.org/abs/1807.00263)
- Kull, M. et al. (2019). Beyond temperature scaling: obtaining well-calibrated multiclass
  probabilities with Dirichlet calibration. *NeurIPS*.
  [arXiv:1910.12656](https://arxiv.org/abs/1910.12656)
- Bickel, S., Brückner, M. and Scheffer, T. (2009). Discriminative learning under covariate
  shift. *JMLR* 10, 2137-2155. [jmlr.org](https://jmlr.org/papers/v10/bickel09a.html)
- Saerens, M., Latinne, P. and Decaestecker, C. (2002). Adjusting the outputs of a classifier
  to new a priori probabilities: a simple procedure. *Neural Computation* 14, 21-41.
  [doi:10.1162/089976602753284446](https://doi.org/10.1162/089976602753284446)
