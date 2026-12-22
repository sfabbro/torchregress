# Interval metrics

An interval $[l(x), u(x)]$ at miscoverage $\alpha$ promises $P(l(X) \le Y \le u(X)) \ge 1 - \alpha$. Pass
the bounds as `(lower, upper)`, or a distribution: the metrics then use its central $1 - \alpha$
interval, or the calibrated set when it comes from a [conformal predictor](../methods/conformal/index.md).

| Function | Definition | Reads |
|:--|:--|:--|
| [`coverage`][torchregress.metrics.coverage] | $\langle \mathbf 1\{l \le y \le u\} \rangle$ | Should be $1 - \alpha$ |
| [`interval_width`][torchregress.metrics.interval_width] | $\langle u - l \rangle$ | Smaller is sharper, at equal coverage |
| [`interval_score`][torchregress.metrics.interval_score] | $\bigl\langle (u - l) + \tfrac{2}{\alpha} (l - y)_+ + \tfrac{2}{\alpha} (y - u)_+ \bigr\rangle$ | Proper: ranks intervals (Winkler 1972) |

```python
import torch
from torch.distributions import Normal

from torchregress.metrics import coverage, interval_score, interval_width

torch.manual_seed(0)
y = torch.randn(2000)
for scale in (0.5, 1.0, 2.0):
    pred = Normal(torch.zeros(2000), scale)
    scores = [f(pred, y, alpha=0.1).item() for f in (coverage, interval_score)]
    print(scale, *scores, interval_width(pred, alpha=0.1).item())

lower, upper = y - 1.0, y + 1.0  # bounds from any model
print(coverage((lower, upper), y), interval_width((lower, upper)))
```

- `alpha` defaults to the calibrated level of a conformal output and to `0.1` otherwise.
- For a level-set conformal output, a union of intervals or a set of bins, `coverage` counts
  membership in the set itself ([`contains`][torchregress.distributions.contains]), and
  `interval_width` measures the smallest interval that holds it.
- `reduction="none"` gives the misses row by row: average them over groups to look for regions where the
  coverage is off.

!!! warning "Average coverage hides failures"
    A model can cover 90% overall by covering 99% of the easy rows and 60% of the hard ones. Check
    the coverage in bins of $x$ or of the predicted width.

## References

| # | Reference |
|:-:|:----------|
| 1 | Winkler, R. L. (1972). [A Decision-Theoretic Approach to Interval Estimation](https://doi.org/10.1080/01621459.1972.10481224). *JASA* 67, 187–191. |
| 2 | Gneiting, T. & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). *JASA* 102, 359–378. |
