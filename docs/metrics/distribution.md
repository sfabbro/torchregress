# Distribution metrics

Proper scores of a predictive distribution $F$ at the observed value $y$. Lower is better, and the
true distribution has the best expected score. Pass any `torch.distributions.Distribution`, with
`y_true` of shape `batch_shape + event_shape`.

| Function | Score | Exact for | Proper |
|:--|:--|:--|:--|
| [`nll`][torchregress.metrics.nll] | $-\log f(y)$ | every density | strictly |
| [`crps`][torchregress.metrics.crps] | $\int (F(t) - \mathbf 1\{y \le t\})^2\,dt$ | Normal, Laplace, Student-t, Normal mixtures, draws, quantiles, histograms | strictly |
| [`pinball`][torchregress.metrics.pinball] | mean over $\tau$ of $\max(\tau (y - q_\tau), (\tau - 1)(y - q_\tau))$ | quantiles, or any `icdf` with `levels=` | for the quantiles |
| [`dawid_sebastiani`][torchregress.metrics.dawid_sebastiani] | $\log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu)$ | every mean and (co)variance | for the first two moments |
| [`cde_loss`][torchregress.metrics.cde_loss] | $\int f(t)^2\,dt - 2 f(y)$ | histograms | strictly |
| [`energy_score`][torchregress.metrics.energy_score] | $\mathbb E\lVert X - y \rVert^\beta - \tfrac12 \mathbb E \lVert X - X' \rVert^\beta$ | draws | strictly |
| [`variogram_score`][torchregress.metrics.variogram_score] | $\sum_{i < j} \bigl(\lvert y_i - y_j \rvert^p - \mathbb E \lvert X_i - X_j \rvert^p\bigr)^2$ | draws; Gaussians with $p = 1, 2$ | not strictly |

Other distributions need `n_samples=` draws for the CRPS, the energy score and the variogram score.

```python
import torch
from torch.distributions import Normal

from torchregress.distributions import Empirical, QuantileDistribution
from torchregress.metrics import crps, nll, pinball

torch.manual_seed(0)
mean = torch.randn(1000)
y = mean + torch.randn(1000)

print(nll(Normal(mean, 1.0), y), crps(Normal(mean, 1.0), y))  # closed forms
print(crps(Empirical(mean + torch.randn(200, 1000)), y))  # 200 draws per row, draws first

levels = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95])
quantiles = mean[:, None] + Normal(0.0, 1.0).icdf(levels)
print(pinball(QuantileDistribution(levels, quantiles), y))
```

## CRPS

The CRPS is the integral of the pinball loss over all quantile levels, has the units of $y$, and
equals the absolute error for a point prediction. It is also
$\mathbb E|X - y| - \tfrac12 \mathbb E|X - X'|$, which gives the estimator used for $S$ draws,

$$
\frac1S \sum_s |x_s - y| - \frac{1}{2 S (S - 1)} \sum_{s \ne t} |x_s - x_t| .
$$

This *fair* estimator is unbiased for the CRPS of the distribution behind the draws. The version with
$1 / S^2$ favours small ensembles. In `scoringrules` the two are `estimator="fair"` and
`estimator="nrg"`.

Quantiles and histograms are scored as the piecewise-linear CDF that they describe. A set of
quantiles says nothing beyond its outermost levels: for the best CRPS pass the distribution itself, or
draws. [`register_crps`][torchregress.distributions.register_crps] adds a closed form for a new family.

## Several targets

`Empirical(draws, event_dims=1)` with draws `[S, N, D]` makes each row one vector. Draws stored rows
first, `[N, S, D]`, need `sample_dim=1`.

```python
from torch.distributions import MultivariateNormal

from torchregress.metrics import energy_score, task_agnostic_correlations, variogram_score

cov = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
right = MultivariateNormal(torch.zeros(500, 2), cov)
wrong = MultivariateNormal(torch.zeros(500, 2), torch.eye(2))  # right marginals, no correlation
y2 = right.sample()
for pred in (right, wrong):
    draws = Empirical(pred.sample((400,)), event_dims=1)
    print(nll(pred, y2), energy_score(draws, y2), variogram_score(draws, y2))
    print(task_agnostic_correlations(pred, y2))
```

The energy score is strictly proper but hardly reacts to a wrong correlation. The variogram score
(Scheuerer & Hamill 2015) reacts, but ignores a common shift of all targets. Report both, or the NLL
when there is a density. Averaging one-target scores over the targets never sees the correlation.

[`task_agnostic_correlations`][torchregress.metrics.task_agnostic_correlations] judges a predicted
covariance by use: each target is predicted from the others through the conditional Gaussian mean, and
the score is the mean absolute error (Shukla et al. 2024),

$$
\frac{1}{ND} \sum_{n, i} \Bigl| \mu_{n,i} + \Sigma_{i,-i} \Sigma_{-i,-i}^{-1} (y_{n,-i} - \mu_{n,-i}) - y_{n,i} \Bigr| .
$$

## Notes

- **NLL** is dominated by the rows with the least predicted probability. One confident mistake can
  decide a comparison. The CRPS grows only linearly.
- **Missing targets.** With a mask that covers part of a row, `nll` integrates the missing targets out
  where the family allows it (Gaussians, mixtures of Gaussians, independent targets).
- **Draws.** The noise of a CRPS from $S$ draws falls as $1/\sqrt{S}$. The energy score costs
  $O(S^2)$ per row.

## References

| # | Reference |
|:-:|:----------|
| 1 | Gneiting, T. & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). *JASA* 102, 359–378. |
| 2 | Scheuerer, M. & Hamill, T. M. (2015). [Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities](https://doi.org/10.1175/MWR-D-14-00269.1). *Monthly Weather Review* 143, 1321–1334. |
| 3 | Izbicki, R. & Lee, A. B. (2017). [Converting high-dimensional regression to high-dimensional conditional density estimation](https://arxiv.org/abs/1704.08095). *Electronic Journal of Statistics* 11, 2800–2831. |
| 4 | Shukla, M., Salzmann, M. & Alahi, A. (2024). [TIC-TAC: A Framework for Improved Covariance Estimation in Deep Heteroscedastic Regression](https://arxiv.org/abs/2310.18953). *ICML*. |
