---
icon: lucide/chart-column
---

# Read a PIT histogram

The probability integral transform of a calibrated forecast is uniform; its histogram shows at a glance whether the spread is too small or too large.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import Normal

from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import crps, pit
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)

torch.manual_seed(0)
fit = fit_tabular(
    TabularMLP(10, 2), GaussianNLLLoss(), X[:340], y[:340], epochs=200
)
out = fit.predict(X[340:])
mean, std, y_test = out[:, 0], out[:, 1].exp().sqrt(), y[340:]

cases = {"spread x 0.5": 0.5, "as learned": 1.0, "spread x 2": 2.0}
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), sharey=True)
for ax, (name, k) in zip(axes, cases.items()):
    pred = Normal(mean, k * std)
    ax.hist(pit(pred, y_test), bins=10, range=(0, 1), density=True)
    ax.axhline(1, c="k", ls=":", lw=1)
    ax.set(title=f"{name}\nCRPS {float(crps(pred, y_test)):.1f}", xlabel="PIT")
axes[0].set_ylabel("density")
```

![Read a PIT histogram](../assets/gallery/pit-diagnostics.png)

## What to look at

- Too small a spread puts targets in the tails: a U shape. Too large a spread piles them in the middle: a hump.
- The CRPS, a proper score, is lowest for the spread as learned.

**Used here:** [`pit`][torchregress.metrics.pit], [`crps`][torchregress.metrics.crps], [proper scores](../math/scores.md).
