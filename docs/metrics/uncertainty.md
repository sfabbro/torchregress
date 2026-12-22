# Uncertainty metrics

What the predicted uncertainty is made of, and whether it tells the good rows from the bad ones.

## Aleatoric and epistemic variance

[`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition] splits the variance of an
ensemble with members $\mathcal N(\mu_k, \sigma_k^2)$, or any others, and weights $w_k$ (law of total
variance):

$$
\operatorname{Var}(y) = \underbrace{\sum_k w_k \sigma_k^2}_{\text{aleatoric}}
+ \underbrace{\sum_k w_k (\mu_k - \bar\mu)^2}_{\text{epistemic}}, \qquad \bar\mu = \sum_k w_k \mu_k .
$$

The first part is the noise that the members agree on, the second their disagreement. It takes the
arguments of [`mixture`][torchregress.distributions.mixture], the distribution to score or to plot.

```python
import torch
from torch.distributions import Normal

from torchregress.distributions import mixture
from torchregress.metrics import crps, mse, risk_coverage_curve, uncertainty_decomposition

torch.manual_seed(0)
x = 4 * torch.rand(1000)
sd = 0.2 + 0.3 * x  # the noise grows with x, and so does the disagreement of 5 members
members = Normal(x + 0.1 * x * torch.randn(5, 1000), sd.expand(5, 1000))
y = x + sd * torch.randn(1000)

parts = uncertainty_decomposition(members, dim=0)
print(parts["aleatoric"].mean(), parts["epistemic"].mean())
print(crps(mixture(members, dim=0), y))
```

The epistemic part means what the members mean: five copies of one model give zero, and five members are a
noisy estimate. See [uncertainty decomposition](../guide/uncertainty-decomposition.md).

## Selective prediction

If a model may hand its hardest rows to a human, its uncertainty should pick them. Sort the rows by the
uncertainty $u_i$. The risk at coverage $c$ is the mean loss of the $cN$ most certain ones, and AURC is the
area under that curve (Geifman & El-Yaniv 2017):

$$
R(c) = \frac{1}{cN} \sum_{i \in \text{lowest } cN \text{ of } u} r_i, \qquad \mathrm{AURC} = \int_0^1 R(c)\,dc .
$$

[`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve] takes one loss and one uncertainty per row.

```python
risk = mse(parts["mean"], y, reduction="none")
curve = risk_coverage_curve(risk, parts["total"])
best = risk_coverage_curve(risk, risk)  # the oracle: reject the largest errors first
print(curve["aurc"], best["aurc"], risk.mean())  # an uninformative score gives the mean risk
```

A calibrated uncertainty can still be useless here, and a useful ranking can be badly calibrated. To act at
one operating point, choose the threshold on calibration rows: `keep = u <= u_cal.quantile(0.9)`, then
`mse(pred, y, mask=keep)`. The [example](../examples/selective-prediction.md) draws the curve.

## Rows unlike the training data

[`mahalanobis_distance`][torchregress.metrics.mahalanobis_distance] is the distance
$\sqrt{(x - \mu)^\top \Sigma^{-1} (x - \mu)}$ of a feature vector from the training rows, a simple and strong
baseline for out-of-distribution detection (Lee et al. 2018). The epistemic variance above and the density
of any fitted `torch.distributions` object are scores too.

```python
from torchregress.metrics import mahalanobis_distance

train = torch.randn(2000, 8)
mean, cov = train.mean(0), torch.cov(train.T)
inside, outside = torch.randn(500, 8), torch.randn(500, 8) + 1.0
near, far = (mahalanobis_distance(rows, mean, cov) for rows in (inside, outside))
auroc = (far[:, None] > near).float().mean()  # 0.5: no separation, 1: perfect
print(auroc)
```

## References

| # | Reference |
|:-:|:----------|
| 1 | Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474). *NeurIPS*. |
| 2 | Geifman, Y. & El-Yaniv, R. (2017). [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500). *NeurIPS*. |
| 3 | Lee, K., Lee, K., Lee, H. & Shin, J. (2018). [A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks](https://arxiv.org/abs/1807.03888). *NeurIPS*. |
