# Distributional Metrics

> ← [Interval Metrics](interval.md) | [Calibration Metrics](calibration.md) →

Distributional metrics evaluate **probabilistic forecasts** — how well does the predicted probability distribution $F$ match the true (but unknown) data-generating process $G$? Unlike point metrics, these assess both **calibration** (reliability) and **sharpness** (precision).

---

## Proper Scoring Rules

A scoring rule $S(F, y)$ is **proper** if its expected value is minimised when the predicted distribution $F$ is equal to the true distribution $G$ (Ref. 1).

$$\mathbb{E}_{y \sim G} [S(G, y)] \leq \mathbb{E}_{y \sim G} [S(F, y)]$$

In **torchregress**, we prioritise proper scoring rules for evaluating all probabilistic models.

---

## Continuous Ranked Probability Score (CRPS)

The CRPS is the most widely used proper scoring rule for univariate regression. It can be viewed as the integral of the pinball loss over all possible quantiles $\tau \in [0, 1]$.

$$\text{CRPS}(F, y) = \int_{-\infty}^{\infty} [F(z) - \mathbf{1}_{z \geq y}]^2 dz$$

### Properties

- **Units**: Same as the target variable $y$.
- **Point Mass**: Reduces to Mean Absolute Error (MAE) if $F$ is a point mass.
- **Duality**: Simultaneously rewards **calibration** (is the truth within the predicted range?) and **sharpness** (is the predicted range narrow?).

### Implementation

```python
from torch.distributions import Normal
from torchregress.distributions import Empirical
from torchregress.metrics import crps

# Gaussian prediction: closed form
score = crps(Normal(mu, sigma), y_true)

# Draws from an ensemble or a BNN, shape [S, N]: fair ensemble estimator
score = crps(Empirical(y_samples), y_true)
```

→ See [Mathematical Foundations](../math/index.md) for the Gaussian closed-form derivation. API Reference: [crps][torchregress.metrics.crps].

### Estimators and conventions

| Forecast type | Function | Estimator | Reference implementation |
|:--|:--|:--|:--|
| Gaussian $\mathcal N(\mu, \sigma^2)$ | `crps(Normal(mu, sigma), y)` | closed form | `scoringrules.crps_normal`, `properscoring.crps_gaussian` |
| $M$ samples $x_1, \dots, x_M$ | `crps(Empirical(samples), y)` | fair: $\frac1M\sum_i \lvert x_i - y\rvert - \frac{1}{2M(M-1)}\sum_{i \ne j}\lvert x_i - x_j\rvert$ | `scoringrules.crps_ensemble(estimator="fair")` |
| $K$ quantiles $q_{\tau_k}$ | `crps(QuantileDistribution(levels, values), y)` | $2\sum_k w_k\,\text{QS}_{\tau_k}$, trapezoid $w_k = (\tau_{k+1} - \tau_{k-1})/2$, $\tau_0 = 0$, $\tau_{K+1} = 1$ | `scoringrules.quantile_score` with these weights |

The fair estimator is unbiased for the CRPS of the distribution the members
are drawn from. The biased $1/M^2$ version (`properscoring.crps_ensemble`,
`scoringrules` `estimator="nrg"`) favours small ensembles. One sample is a
Dirac forecast, so the CRPS is the absolute error. The quantile form only
approximates the integral: it has no information beyond the outermost levels,
so use the sample or closed-form estimator when you have samples or a
distribution.

A distribution with a closed form registered in
`torchregress.distributions` (see `register_crps`) gets it; any other
distribution falls back to the fair estimator on `n_samples` draws.
`variogram_score` sums over pairs $i < j$, which is half of
`scoringrules.variogram_score`. All reference conventions are pinned in
`tests/metrics/test_reference_parity.py`.

---

## Multivariate: Energy Score

The **Energy Score (ES)** (Ref. 2) is the multivariate generalisation of CRPS to $\mathbb{R}^d$. It evaluates the joint distribution of multiple targets, capturing correlations that univariate CRPS misses.

$$\text{ES}(F, y) = \mathbb{E}_{Y \sim F} \|Y - y\|^\beta - \frac{1}{2} \mathbb{E}_{Y, Y' \sim F} \|Y - Y'\|^\beta$$

where $\beta \in (0, 2)$ (default is $\beta=1$).

### Implementation

```python
from torchregress.distributions import Empirical
from torchregress.metrics import energy_score

# y_samples: [S, N, D]; event_dims=1 scores each D-vector jointly
score = energy_score(Empirical(y_samples, event_dims=1), y_true)
```

!!! note "Where the draw axis is"
    `Empirical` expects the draws on axis 0 (`[S, N, D]`), as every torch
    distribution returns them from `sample((S,))`, a
    `torchregress.joint.JointPredictive` included; a joint predictive can also be
    passed to `energy_score` directly. Draws stored rows first, `[N, S, D]`, need
    `sample_dim=1`: with `S == N` a wrong layout is not caught by the shape checks.
    For joint calibration diagnostics beyond scores (pre-rank histograms, NEES,
    HPD calibration) see [Joint Multi-Target Regression](../guide/joint-regression.md).

API Reference: [energy_score][torchregress.metrics.energy_score].

---

## Calibration: Probability Integral Transform (PIT)

A model is **perfectly calibrated** if its predictive CDF $F(y \mid x)$, when evaluated at the true value $y$, is uniformly distributed on $[0, 1]$ (Ref. 3).

$$U = F(Y \mid X) \sim \text{Uniform}(0, 1)$$

### Diagnosing Miscalibration

- **U-Shaped**: The model is **overconfident** (true values fall in the tails too often).
- **Hump-Shaped**: The model is **underconfident** (true values fall in the center too often).
- **Skewed**: The model has a consistent bias (predicting too high or too low).

### Implementation

To visualise calibration, use the **PIT Histogram** diagnostic from the visualization module:

```python
from torchregress.viz import plot_pit_histogram

# Generate a PIT histogram to visualize calibration for Gaussian predictions
plot_pit_histogram(y_pred, y_pred_std, y_true, n_bins=20)
```

API Reference: [plot_pit_histogram][torchregress.viz.plot_pit_histogram].

---

## Highest Posterior Density (HPD) Coverage

For a 1D predictive density $p(y \mid x)$ on a grid, the HPD level of an observation $y$ is the mass of the smallest region that contains $y$ and consists of the highest-density points:

$$\ell(y) = \int_{\{y' \,:\, p(y') \ge p(y)\}} p(y')\, dy'$$

For a calibrated predictive density, $\ell(y)$ is uniform on $[0, 1]$. `hpd_level` returns $\ell$ for each target, and `hpd_coverage` returns the fraction of targets with $\ell(y) \le c$ for each nominal credibility $c$ (`0.9` is the 90% region). Both are exact for a `Histogram` and for Gaussians; other distributions use `n_samples` draws.

```python
import torch
from torchregress.distributions import Histogram
from torchregress.metrics import hpd_coverage

edges = torch.linspace(-6.0, 6.0, 1201)
centres = 0.5 * (edges[1:] + edges[:-1])
mu = torch.randn(2000)  # predicted means
probs = torch.exp(-0.5 * (centres[None, :] - mu[:, None]) ** 2)  # unit-variance Gaussians (unnormalised)
y_true = mu + torch.randn(2000)  # calibrated: targets drawn from the predictions

cov = hpd_coverage(Histogram(edges, probs), y_true, credibility=[0.1, 0.9])  # approx. [0.10, 0.90]
```

### Sample-based (multivariate) HPD coverage

A grid does not scale past one or two targets. For any model that can evaluate $\log p(y \mid x)$
and draw $y_s \sim p(\cdot \mid x)$ (conditional flows, `DensityEnsemble`), the HPD level is
estimated by ranking the observed density among the draws:

$$\hat\ell(y) = \frac{1}{S}\sum_{s=1}^{S}\Bigl(\mathbf{1}\bigl[\log p(y_s \mid x) > \log p(y \mid x)\bigr] + \tfrac12\,\mathbf{1}\bigl[\log p(y_s \mid x) = \log p(y \mid x)\bigr]\Bigr).$$

If $y$ is exchangeable with the draws, $\hat\ell$ is uniform on $[0, 1]$ up to $1/S$
discretisation, in any target dimension. This tests the **joint** region, so it detects wrong
inter-target correlations that per-dimension PIT misses. `hpd_coverage` uses this
estimator for any distribution with `log_prob` and `sample`, given `n_samples`.

```python
import torch
from torchregress.metrics import hpd_coverage

dist = torch.distributions.MultivariateNormal(torch.zeros(3), torch.eye(3))
y_true = dist.sample((2000,))
pred = dist.expand((2000,))
coverage = hpd_coverage(pred, y_true, n_samples=256)
# approx. tensor([0.50, 0.68, 0.90, 0.95])
```

| Metric | Dimension | Needs | Tests |
|:--|:--|:--|:--|
| `hpd_coverage(Histogram(...), y)` | 1-D | Density on a grid | Marginal HPD calibration (exact) |
| `hpd_coverage(dist, y, n_samples=S)` | any | `log_prob` + draws | Joint HPD calibration |
| `tarp_coverage` | any | Draws only | Joint calibration via random balls (no density needed) |
| `energy_score` | any | Draws only | Proper score (sharpness + calibration) |

---

## Unified Metrics Report

For comprehensive evaluation, use the `distribution_metrics_report` helper. It returns NLL, CRPS, PIT and HPD uniformity, coverage and interval width as one dictionary of floats.

```python
from torchregress.metrics import distribution_metrics_report

# dist: torch.distributions.Distribution
# y_true: Ground truth tensor
results = distribution_metrics_report(dist, y_true)

print(f"CRPS: {results['crps']:.4f}")
print(f"PIT KS: {results['pit_ks']:.4f}")
print(f"90% coverage: {results['coverage']:.2%}")  # alpha=0.1
```

This is the recommended way to evaluate complex probabilistic models, as it provides a multi-faceted view of model performance.

`results["crps"]` uses the best representation available. A Normal `dist`
gets the closed form. `samples` (or samples drawn from a non-Normal `dist`)
get the fair ensemble estimator. Only a `QuantileDistribution` uses the quantile
approximation. Before 0.3 the report always reduced samples to 7 quantiles,
which underestimated the CRPS by 3-4%.

!!! info "PIT from quantile forecasts"
    A quantile forecast says nothing about the CDF beyond its outermost levels
    $\tau_1$ and $\tau_K$. A target below $q_{\tau_1}$ therefore gets the
    randomised PIT $U\tau_1$, and a target above $q_{\tau_K}$ gets
    $\tau_K + U(1 - \tau_K)$, with $U \sim \text{Uniform}(0, 1)$. For a
    calibrated forecast this has exactly the distribution of the true PIT in
    each tail. Mapping such targets to exactly 0 or 1 (as before 0.3) put
    point masses at the ends and made `pit_ks` reject even
    perfect forecasts. The draw uses a fixed seed by default; pass
    `generator=torch.Generator().manual_seed(...)` to change it.

---

## Binned-CDF and PIT helpers

For probability masses on fixed bin edges, wrap them in a `Histogram`: the mass
of each bin is spread uniformly over it, and `crps` evaluates the exact
piecewise-linear CRPS:

$$
\mathrm{CRPS} = \int \bigl(F(z)-\mathbf{1}[z \ge y]\bigr)^2\,dz .
$$

`pit_cvm` is the Cramér–von Mises distance of PIT values from Uniform(0, 1),
and `paired_bootstrap_ci` returns a paired percentile interval for the mean
difference of two metric vectors.  These are generic calibration and diagnostic
helpers; binned mass is not a continuous density and its cross-entropy is not a
continuous NLL. CRPS includes the distance from a reference target outside the
finite support; PIT values and bin masses must be finite and valid. These
reporting helpers return CPU scalars/NumPy arrays, including for tensor inputs.

```python
import numpy as np
import torch
from torchregress.distributions import Histogram
from torchregress.metrics import crps, pit_cvm

probabilities = torch.tensor([[0.2, 0.5, 0.3]])
edges = torch.tensor([0.0, 1.0, 2.0, 3.0])
y = torch.tensor([1.2])
score = crps(Histogram(edges, probabilities), y)   # exact binned CRPS
pit_values = np.array([0.2, 0.5, 0.8])
cvm = pit_cvm(pit_values, normalized=True)
```

### Block bootstrap for dependent rows

Rows that share a sky patch, a field or a subject are not independent, and an
iid bootstrap then understates the error. `block_bootstrap_indices` draws the
$B$ block labels with replacement and keeps every row of each drawn block;
`block_bootstrap_ci` evaluates any statistic $T$ on each draw
$\mathcal{I}^{*}_r$ and reports the percentile interval

$$
\bigl[\,Q_{\alpha/2}\{T(\mathcal{I}^{*}_r)\}_{r=1}^{R},\;
Q_{1-\alpha/2}\{T(\mathcal{I}^{*}_r)\}_{r=1}^{R}\,\bigr]
$$

with the bootstrap standard error. The statistic may return a vector: pass
`[metric_a(i), metric_b(i), metric_b(i) - metric_a(i)]` to compare two models on
the same draws (a paired comparison).

!!! warning
    The interval covers test-sample variation with blocks as the sampling unit.
    It needs enough blocks (tens, not a handful) and says nothing about
    retraining variation.

```python
import numpy as np
from torchregress.metrics import block_bootstrap_ci

rng = np.random.default_rng(0)
blocks = np.repeat(np.arange(40), 25)            # 40 patches, 25 objects each
x = rng.normal(size=40)[blocks] + 0.1 * rng.normal(size=blocks.size)
out = block_bootstrap_ci(lambda i: x[i].mean(), blocks, n_boot=500, seed=0)
print(out["value"], out["lower"], out["upper"], out["se"])
```

| # | Reference |
|:-:|:----------|
| 1 | Davison, A. C. & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*, §2.4 and §3.8 (cluster resampling). Cambridge University Press. |
| 2 | Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17, 1217–1241. |
| 3 | Lahiri, S. N. (2003). *Resampling Methods for Dependent Data*. Springer. |

---

## Summary Matrix

| Metric | Best For | Proper? | API Reference |
|:-------|:---------|:-------:|:--------------|
| **NLL** | Parametric models | ✅ | [nll][torchregress.metrics.nll] |
| **CRPS** | Univariate uncertainty | ✅ | [crps][torchregress.metrics.crps] |
| **Energy Score** | Multivariate uncertainty | ✅ | [energy_score][torchregress.metrics.energy_score] |
| **PIT** | Calibration check | — | [plot_pit_histogram][torchregress.viz.plot_pit_histogram] |

---

## References

| # | Reference |
|:-:|:----------|
| 1 | Gneiting & Raftery. ["Strictly Proper Scoring Rules, Prediction, and Estimation."](https://www.tandfonline.com/doi/abs/10.1198/016214506000001437) *JASA*, 2007. |
| 2 | Gneiting & Katzfuss. ["Probabilistic Forecasting."](https://www.annualreviews.org/doi/abs/10.1146/annurev-statistics-062713-085831) *Annual Review of Statistics*, 2014. |
| 3 | Dawid, A. P. ["Statistical Theory: The Prequential Approach."](https://www.jstor.org/stable/2345714) *JRSS A*, 1984. |

---

## Limitations

1. **CRPS sample requirements**: `crps(Empirical(samples), y)` needs $S \ge 50$ draws per test point for reliable estimates. Fewer draws add Monte Carlo noise that can obscure model comparisons. For a Gaussian, pass the `Normal` itself: the closed form is exact and faster.
2. **Energy Score is $\mathcal{O}(S^2)$**: Computing the pairwise-expectation term requires evaluating $\|Y - Y'\|^\beta$ for all $S(S-1)/2$ sample pairs. For $S > 500$, this becomes a runtime bottleneck.
3. **PIT is necessary but not sufficient**: A uniform PIT histogram indicates marginal calibration but does not guarantee conditional calibration $F(y \mid X = x)$. A model can pass the PIT test while being poorly calibrated for specific subpopulations.
4. **NLL sensitivity**: NLL is dominated by low-probability events. A single point with $p(y \mid x) \approx 0$ produces an arbitrarily large NLL contribution. CRPS is more robust to these tail events.

## Recommendations

- **Default suite**: Report CRPS (interpretable, robust) + NLL (sensitive to tail calibration) + PIT (calibration diagnostic) for a complete picture.
- **For Gaussian models**: score the `Normal` (closed form) rather than draws from it.
- **For multivariate targets**: Use `energy_score` ($\beta=1$) as the multivariate CRPS analogue.
- **PIT bin count**: Use 20–50 bins for the PIT histogram. Too few bins hide miscalibration patterns; too many create noise.
- **[distribution_metrics_report][torchregress.metrics.distribution_metrics_report]** consolidates CRPS, NLL, PIT, and coverage into a single call.

## Next Steps
- Learn about [Calibration Metrics](calibration.md)
- View the [Distributional Conformal Tutorial](../methods/conformal/distributional.md)
- Explore [Normalizing Flow Examples](https://github.com/astroai/torchregress/blob/main/examples/normalizing_flows_multitarget.py)
