# Interval Metrics

> ← [Point Metrics](point.md) | [Distributional Metrics](distribution.md) →

Interval metrics evaluate the quality of prediction intervals, focusing on coverage and width properties.

An interval forecast is a pair $[L(x), U(x)]$ with nominal coverage $1-\alpha$: the promise is $P(Y \in [L(X), U(X)]) \ge 1-\alpha$ under exchangeability. Two failure modes are possible and they pull in opposite directions: an interval can be too **narrow** (coverage below nominal) or too **wide** (high coverage, no information). Coverage alone therefore cannot rank intervals — the trivially infinite interval covers everything. The Winkler/interval score is the standard resolution: it pays for width and charges a penalty $\propto 1/\alpha$ for each miss, so it is a proper scoring rule for the central interval. This page reports coverage, width, and the composite score together, and [conformal methods](../methods/conformal/index.md) provide the finite-sample guarantee that motivates the nominal level.

---

## Interval Score (Winkler Score)

The Winkler interval score evaluates prediction intervals by rewarding narrow bands and penalizing intervals when observations fall outside them:

$$
S_\alpha(L_i, U_i; y_i) = (U_i - L_i) + \frac{2}{\alpha} (L_i - y_i) \mathbb{I}(y_i < L_i) + \frac{2}{\alpha} (y_i - U_i) \mathbb{I}(y_i > U_i)
$$

where $[L_i, U_i]$ is the predicted $(1 - \alpha)$ interval (e.g., a $90\%$ interval corresponds to $\alpha = 0.1$) and $y_i$ is the target. A lower score indicates a higher quality interval.

```python
from torchregress.metrics import interval_score

# (lower, upper) is a 90% prediction interval
score = interval_score((lower, upper), y_true, alpha=0.1)

# or score the central 90% interval of a predictive distribution
score = interval_score(torch.distributions.Normal(mu, sigma), y_true, alpha=0.1)
```
See also: [interval_score][torchregress.metrics.interval_score].

---

## Coverage

Coverage (PICP) measures the proportion of observations that fall within the predicted intervals:

$$
\text{Cov}(L, U; y) = \frac{1}{\sum_{i=1}^N m_i} \sum_{i=1}^N m_i \mathbb{I}(L_i \le y_i \le U_i)
$$

where $m_i \in \{0, 1\}$ is an optional boolean mask when samples are pre-filtered. Ideally, $\text{Cov} \approx 1 - \alpha$. For a distribution, membership is [`contains`][torchregress.distributions.contains]: the central $1 - \alpha$ interval, or the calibrated set itself for the output of a level-set conformal predictor (a union of intervals, a set of bins, an ellipsoid). For any conformal output, `alpha` defaults to the calibrated level.

```python
from torchregress.metrics import coverage

cov = coverage((lower, upper), y_true)
cov_masked = coverage((lower, upper), y_true, mask=keep)   # only rows where keep is True
```
See also: [coverage][torchregress.metrics.coverage].

---

## Interval width

The mean interval width (MPIW) measures the average width of prediction intervals:

$$
\text{MPIW}(L, U) = \frac{1}{\sum_{i=1}^N m_i} \sum_{i=1}^N m_i (U_i - L_i)
$$

```python
from torchregress.metrics import IntervalWidth, interval_width

width = interval_width((lower, upper))

# accumulate across batches with the stateful metric
metric = IntervalWidth()
for lo, hi, yb in batches:
    metric.update((lo, hi), yb)      # y is ignored, so every metric updates the same way
width = metric.compute()
```

See also: [`IntervalWidth`][torchregress.metrics.IntervalWidth] and [`Coverage`][torchregress.metrics.Coverage].

---

## Comprehensive Reporting

### Interval Metrics Report

Compare interval quality across multiple models.

```python
from torchregress.metrics import interval_metrics_report

# Create a dictionary of model predictions
predictions = {
    "model1": (model1_lower, model1_upper),
    "model2": torch.distributions.Normal(mu2, sigma2),   # its central 90% interval
}

report = interval_metrics_report(predictions, y_true, alpha=0.1)
# {"model1": {"interval_score": ..., "coverage": ..., "interval_width": ...}, ...}
```
See also: [interval_metrics_report][torchregress.metrics.interval_metrics_report].

---

## Advanced Usage

### Asymmetric Interval Evaluation

Evaluate lower vs. upper miss rates to detect interval asymmetry:

$$
\text{MissRate}_{\text{low}} = \frac{\sum_i m_i \mathbb{I}(y_i < L_i)}{\sum_i m_i}
$$

$$
\text{MissRate}_{\text{high}} = \frac{\sum_i m_i \mathbb{I}(y_i > U_i)}{\sum_i m_i}
$$

```python
miss_low = (y_true < lower).float().mean()
miss_high = (y_true > upper).float().mean()
print(f"Lower miss rate: {miss_low:.3f}, upper miss rate: {miss_high:.3f}")
```

---

## Limitations

1. **Coverage-width tradeoff**: coverage and width must be evaluated together. A model can achieve perfect PICP by predicting infinitely wide intervals. A model with narrow intervals and low coverage is overconfident. Neither metric is sufficient alone.
2. **Winkler score sensitivity to $\alpha$**: The interval score penalises misses by a factor of $2/\alpha$. With $\alpha = 0.1$ (90% interval), each miss is penalised at $20\times$ the interval width — a single extreme miss can dominate the score.
3. **Symmetric interval assumption**: The Winkler score and coverage assume symmetric penalties for lower and upper misses. For asymmetric risks (e.g., under-predicting is costlier), compare the lower and upper miss rates above.
4. **Not a calibration metric**: coverage measures empirical coverage, not calibration. A model with correct average coverage may still be miscalibrated in specific regions. Pair with [Calibration metrics](calibration.md).

## Recommendations

- **Always report coverage and width together**: Coverage without width is meaningless, and width without coverage is misleading.
- **For conformal intervals**: Conformal prediction guarantees finite-sample coverage. Evaluate with the same interval metrics to confirm the guarantee holds empirically. See [Conformal prediction](../methods/conformal/index.md).
- **[interval_metrics_report][torchregress.metrics.interval_metrics_report]** returns interval score, coverage and width for several models in one call.

## Next steps

- [Point metrics](point.md) — baseline accuracy metrics to pair with interval quality evaluation
- [Calibration metrics](calibration.md) — ECE and marginal calibration to check if intervals are honest
- [Conformal prediction](../methods/conformal/index.md) — coverage-guaranteed intervals with finite-sample validity
- [Decision metrics](decision.md) — risk-coverage curves for selective prediction based on interval width

---

## References

| # | Reference |
|:-:|:----------|
| 1 | R.L. Winkler. ["A Decision-Theoretic Approach to Interval Estimation."](https://doi.org/10.1080/01621459.1972.10481224) *JASA*, 67(337):187–191, **1972**. |
| 2 | T. Gneiting, A.E. Raftery. ["Strictly Proper Scoring Rules, Prediction, and Estimation."](https://doi.org/10.1198/016214506000001437) *JASA*, 102(477):359–378, **2007**. |
