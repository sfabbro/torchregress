---
icon: lucide/brackets
---

# Intervals with guaranteed coverage

Model-based intervals cover what they claim only if the model is right; split conformal fixes the coverage with 100 held-out rows.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.conformal import SplitConformal
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)

torch.manual_seed(0)
fit = fit_tabular(
    TabularMLP(10, 2), GaussianNLLLoss(), X[:250], y[:250], epochs=200
)
out = fit.predict(X[250:])  # the 192 rows the model never saw
mean, std, y_new = out[:, 0], out[:, 1].exp().sqrt(), y[250:]

levels = torch.linspace(0.5, 0.95, 10)
gauss, conf = torch.zeros(10), torch.zeros(10)
for rep in range(50):  # 50 random calibration / test splits
    perm = torch.randperm(
        len(y_new), generator=torch.Generator().manual_seed(rep)
    )
    cal, test = perm[:100], perm[100:]
    for i, level in enumerate(levels):
        z = torch.distributions.Normal(0, 1).icdf((1 + level) / 2)
        gauss[i] += (
            coverage(
                (mean[test] - z * std[test], mean[test] + z * std[test]),
                y_new[test],
            )
            / 50
        )
        cp = SplitConformal(
            alpha=float(1 - level), normalize_fn=lambda pred, s: s
        )
        cp.calibrate(
            mean[cal], y_new[cal], x=std[cal]
        )  # residuals divided by std
        conf[i] += (
            coverage(cp.predict_interval(mean[test], x=std[test]), y_new[test])
            / 50
        )

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0.5, 0.95], [0.5, 0.95], "k:", lw=1, label="nominal")
ax.plot(levels, gauss, "o-", label="Gaussian head")
ax.plot(levels, conf, "s-", label="split conformal")
ax.set(xlabel="nominal coverage", ylabel="test coverage (mean of 50 splits)")
ax.legend()
```

![Intervals with guaranteed coverage](../assets/gallery/split-conformal.png)

## What to look at

- The Gaussian head's intervals cover more than they promise here (they are too wide); conformal intervals sit on the diagonal at every level.
- Dividing the residuals by the predicted spread keeps the conformal intervals narrow where the model is sure and wide where it is not.

**Used here:** [`SplitConformal`][torchregress.conformal.SplitConformal], [`coverage`][torchregress.metrics.coverage], [coverage guarantee](../math/conformal.md#eq-conformal-coverage).
