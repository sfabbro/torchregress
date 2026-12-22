# Calibration metrics

A prediction is calibrated when events predicted with probability $p$ happen a fraction $p$ of the
time. Three functions turn a prediction and its target into a *level* that is uniform on $[0, 1]$ when
that holds:

| Function | Level | Targets | Needs |
|:--|:--|:--|:--|
| [`pit`][torchregress.metrics.pit] | $F(y)$ | one | a CDF, draws or quantiles |
| [`hpd_level`][torchregress.metrics.hpd_level] | mass of the smallest highest-density region that holds $y$, $\int_{f(t) \ge f(y)} f(t)\,dt$ | any number | a density |
| [`tarp_level`][torchregress.metrics.tarp_level] | mass of the ball around a reference point $r$ that reaches $y$, $P(\lVert X - r \rVert \le \lVert y - r \rVert)$ | any number | draws |

[`pit_ks`][torchregress.metrics.pit_ks] and [`pit_cvm`][torchregress.metrics.pit_cvm] measure how far a set
of levels is from uniform, with the empirical CDF $\hat F$ of the levels:

$$
\mathrm{KS} = \max_u |\hat F(u) - u|, \qquad \mathrm{CvM} = \int_0^1 (\hat F(u) - u)^2\,du .
$$

```python
import torch
from torch.distributions import Normal

from torchregress.metrics import calibration_error, hpd_coverage, pit, pit_ks

torch.manual_seed(0)
y = torch.randn(2000)
for scale in (1.0, 0.5):  # calibrated, then too narrow
    pred = Normal(torch.zeros(2000), scale)
    print(pit_ks(pit(pred, y)), calibration_error(pred, y), hpd_coverage(pred, y))
```

[`plot_pit`](../methods/visualization.md) and `plot_calibration` draw the levels: a U-shaped histogram
means too narrow, a hump too wide, a slope biased.

## Nominal against observed

[`calibration_error`][torchregress.metrics.calibration_error] is the mean gap between $K$ nominal levels and
the share of targets below the predicted quantiles, by default at 0.05, 0.1, ..., 0.95:

$$
\frac1K \sum_{k=1}^K \Bigl| \tfrac1N \#\{i : F_i(y_i) \le \tau_k\} - \tau_k \Bigr| .
$$

[`hpd_coverage`][torchregress.metrics.hpd_coverage] is the share of targets inside the highest-density
regions of given masses (0.5, 0.68, 0.9 and 0.95 by default), for any number of targets.

[`marginal_calibration_error`][torchregress.metrics.marginal_calibration_error] asks another question: does
the average of the predicted distributions reproduce the distribution of the targets? With the empirical
CDF $\hat G$ of the targets and its quantiles $q_k$,

$$
\frac1K \sum_{k=1}^K \Bigl| \tfrac1N \sum_i F_i(q_k) - \hat G(q_k) \Bigr| .
$$

This is the test for a stacked redshift distribution.

!!! info "PIT of a set of quantiles"
    Quantiles say nothing beyond their outermost levels $\tau_1$ and $\tau_K$. A target below the lowest one
    gets the level $U \tau_1$ and one above the highest $\tau_K + U (1 - \tau_K)$, with $U$ uniform on
    $[0, 1]$ from a fixed seed (`generator=` changes it). This randomised PIT is exactly uniform for a
    calibrated prediction.

!!! warning "What calibration does not say"
    These are averages over rows. The training distribution of $y$, predicted for every row, is calibrated
    and useless, and a model can be too narrow in one region and too wide in another. Report a
    [proper score](distribution.md) as well, and check the levels within groups of rows.

## Simulated data with known parameters

Simulation-based inference, or any posterior sampler, can be checked on data simulated from parameters
$\theta^\star$ drawn from the prior: then $\theta^\star$ behaves like one more posterior draw.

[`sbc_ranks`][torchregress.metrics.sbc_ranks] gives, for each parameter, the rank of the truth among its
$S$ posterior draws (Talts et al. 2018; ties count half),

$$
r = \#\{s : \theta_s < \theta^\star\} + \tfrac12 \#\{s : \theta_s = \theta^\star\},
$$

uniform on $\{0, \dots, S\}$ when the posterior is right. [`sbc_pvalues`][torchregress.metrics.sbc_pvalues]
tests this with a chi-square test, one p-value per parameter: compare the smallest with $0.05 / D$ for $D$
parameters. [`tarp_level`][torchregress.metrics.tarp_level] checks all parameters jointly (Lemos et al. 2023),
so it also sees wrong correlations.

```python
from torchregress.distributions import Empirical
from torchregress.metrics import sbc_pvalues, sbc_ranks, tarp_level

# Prior N(0, 1), likelihood N(theta, 1): the exact posterior is N(data / 2, 1 / 2)
truth = torch.randn(2000, 2)
data = truth + torch.randn(2000, 2)
reference = torch.randn(2000, 2)  # drawn from the prior, independent of the truth
for scale in (0.5**0.5, 0.5 * 0.5**0.5):  # exact, then half the width
    posterior = Empirical(data / 2 + scale * torch.randn(100, 2000, 2), event_dims=1)
    ranks = sbc_ranks(posterior, truth)
    print(sbc_pvalues(ranks, n_samples=100), pit_ks(tarp_level(posterior, truth, reference)))
```

- The posterior draws must be independent: thin an MCMC chain first.
- The reference points of `tarp_level` must not depend on the truth. Distances are Euclidean, so
  standardise parameters with different units first.
- The simulations must go through every step that the real data do, including cuts and selection.
- A pass says that the posterior is right for the simulator, not that the simulator is right.

## References

| # | Reference |
|:-:|:----------|
| 1 | Gneiting, T., Balabdaoui, F. & Raftery, A. E. (2007). [Probabilistic forecasts, calibration and sharpness](https://doi.org/10.1111/j.1467-9868.2007.00587.x). *JRSS B* 69, 243–268. |
| 2 | Kuleshov, V., Fenner, N. & Ermon, S. (2018). [Accurate Uncertainties for Deep Learning Using Calibrated Regression](https://arxiv.org/abs/1807.00263). *ICML*. |
| 3 | Talts, S., Betancourt, M., Simpson, D., Vehtari, A. & Gelman, A. (2018). [Validating Bayesian Inference Algorithms with Simulation-Based Calibration](https://arxiv.org/abs/1804.06788). |
| 4 | Lemos, P., Coogan, A., Hezaveh, Y. & Perreault-Levasseur, L. (2023). [Sampling-Based Accuracy Testing of Posterior Estimators for General Inference](https://arxiv.org/abs/2302.03026). *ICML*. |
