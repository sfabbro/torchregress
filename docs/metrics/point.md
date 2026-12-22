# Point metrics

Scores of one number per target, `metric(y_pred, y_true, mask=None, weights=None)`. With residuals
$e_i = \hat y_i - y_i$, weights $w_i$ and mask $m_i \in \{0, 1\}$, write
$\langle s \rangle = \sum_i w_i m_i s_i / \sum_i w_i m_i$.

| Function | Definition | Notes |
|:--|:--|:--|
| [`mse`][torchregress.metrics.mse] | $\langle e^2 \rangle$ | Best for the mean |
| [`rmse`][torchregress.metrics.rmse] | $\sqrt{\langle e^2 \rangle}$ | Pools several targets |
| [`mae`][torchregress.metrics.mae] | $\langle \lvert e \rvert \rangle$ | Best for the median |
| [`r2`][torchregress.metrics.r2] | $1 - \langle e^2 \rangle / \langle (y - \bar y)^2 \rangle$ | Mean over targets; the prediction comes first, unlike scikit-learn |
| [`bias`][torchregress.metrics.bias] | $\langle e \rangle$ | |
| [`nmad`][torchregress.metrics.nmad] | $1.4826 \operatorname{med} \lvert e - \operatorname{med}(e) \rvert$ | A standard deviation that outliers do not move |
| [`outlier_fraction`][torchregress.metrics.outlier_fraction] | $\langle \mathbf 1\{\lvert e \rvert > t\} \rangle$ | |
| [`attenuation_factor`][torchregress.metrics.attenuation_factor] | least-squares slope of $\hat y$ on $y$ | Below 1: the predictions compress the range, as input or label noise makes them do |

```python
import torch

from torchregress.metrics import bias, mae, nmad, outlier_fraction, r2, rmse, tail_mask

torch.manual_seed(0)
z = 2 * torch.rand(500)
z_pred = z + 0.03 * (1 + z) * torch.randn(500)
print(rmse(z_pred, z), mae(z_pred, z), r2(z_pred, z))

# Photometric redshifts: residuals divided by 1 + z
print(bias(z_pred, z, relative=True), nmad(z_pred, z, relative=True))
print(outlier_fraction(z_pred, z, threshold=0.15, relative=True))

# Any metric on the rarest targets only
print(rmse(z_pred, z, mask=tail_mask(z, quantile=0.9)))
```

[`tail_mask`][torchregress.metrics.tail_mask] marks the rows whose target lies in the `"upper"`,
`"lower"` or `"both"` tails. The metric then scores those rows only, which is how to evaluate a model
for [imbalanced targets](../losses/imbalanced.md).

## Censored targets

With a censoring code per row (`0` observed, `1` the truth is at least $y$, `-1` at most $y$), ordinary
errors make sense for the observed rows only, and the concordance index uses the order that the
others still fix.

$$
C = \frac{\sum_{(i, j) \in \mathcal P} \mathbf 1\{\hat y_i < \hat y_j\} + \tfrac12 \mathbf 1\{\hat y_i = \hat y_j\}}{|\mathcal P|},
$$

where a pair is in $\mathcal P$ when row $i$ is observed and either $j$ is observed with $y_i < y_j$ or
$j$ is right-censored with $y_i \le y_j$ (Harrell et al. 1982).

```python
from torchregress.metrics import concordance_index

time = torch.tensor([1.0, 2.0, 3.0, 4.0])
predicted = torch.tensor([1.2, 1.7, 2.0, 5.0])
code = torch.tensor([0, 0, 1, 0])
print(mae(predicted, time, mask=code == 0), concordance_index(predicted, time, censoring=code))
```

Score a whole distribution with the censored likelihood, `nll(censor(pred, low=..., high=...), y)`: see
[censored losses](../losses/censored.md).

## Ordered classes

For integer labels, accuracy is `(pred == y).float().mean()` and the mean distance in classes is
`mae(pred, y)`. The quadratic weighted kappa corrects for chance agreement (Cohen 1968):

$$
\kappa = 1 - \frac{\sum_{jk} (j - k)^2 O_{jk}}{\sum_{jk} (j - k)^2 E_{jk}},
$$

with the confusion matrix $O$ and the one $E$ expected from the label counts alone: 1 is perfect
agreement, 0 what chance gives.

```python
from torchregress.metrics import quadratic_weighted_kappa

labels = torch.tensor([0, 1, 2, 3, 3])
print(quadratic_weighted_kappa(torch.tensor([0, 1, 2, 3, 2]), labels, num_classes=5))
```

## Other scores

`torchmetrics.functional` has the percentage error, the squared log error, the explained variance and
many more. For spectra and light curves, [`structural_similarity_1d`](../losses/structural_similarity.md)
compares shapes in sliding windows.

## References

| # | Reference |
|:-:|:----------|
| 1 | Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L. & Rosati, R. A. (1982). [Evaluating the Yield of Medical Tests](https://doi.org/10.1001/jama.1982.03320430047030). *JAMA* 247, 2543–2546. |
| 2 | Cohen, J. (1968). [Weighted kappa: Nominal scale agreement provision for scaled disagreement or partial credit](https://doi.org/10.1037/h0026256). *Psychological Bulletin* 70, 213–220. |
