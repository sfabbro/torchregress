---
icon: lucide/trophy
---

# Compare models with proper scores

Point, Gaussian, quantile and ensemble models all become torch distributions, so the same proper scores rank them.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import Normal

from torchregress.distributions import Empirical, QuantileDistribution
from torchregress.losses import (
    GaussianNLLLoss,
    MultiQuantileLoss,
    WeightedMSELoss,
)
from torchregress.metrics import (
    coverage,
    crps,
    ensemble_mixture,
    interval_score,
)
from torchregress.models import TabularMLP, fit_tabular, fit_tabular_ensemble

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)
train, cal, test = slice(0, 250), slice(250, 340), slice(340, None)
levels = torch.linspace(0.05, 0.95, 19)

torch.manual_seed(0)
point = fit_tabular(
    TabularMLP(10, 1), WeightedMSELoss(), X[train], y[train], epochs=200
).predict(X)[:, 0]
resid_std = (point[cal] - y[cal]).pow(2).mean().sqrt()
gauss = fit_tabular(
    TabularMLP(10, 2), GaussianNLLLoss(), X[train], y[train], epochs=200
).predict(X[test])
quant = fit_tabular(
    TabularMLP(10, 19),
    MultiQuantileLoss(levels.tolist()),
    X[train],
    y[train],
    epochs=200,
)
members = fit_tabular_ensemble(
    lambda s: TabularMLP(10, 2),
    GaussianNLLLoss(),
    X[train],
    y[train],
    n_members=5,
    epochs=200,
).predict_members(X[test])

# every model becomes a torch distribution, so one set of metrics scores them all
preds = {
    "MSE + constant spread": Normal(point[test], resid_std),
    "Gaussian head": Normal(gauss[:, 0], gauss[:, 1].exp().sqrt()),
    "19 quantiles": QuantileDistribution(levels, quant.predict(X[test])),
    "deep ensemble (5)": Empirical(
        ensemble_mixture(members[..., 0], members[..., 1].exp()).sample((4000,))
    ),
}
scores = {
    name: (
        float(crps(p, y[test], n_samples=2000)),
        float(interval_score(p, y[test], alpha=0.1)),
        float(coverage(p, y[test], alpha=0.1)),
    )
    for name, p in preds.items()
}

fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
names = list(scores)
for k, (ax, title) in enumerate(
    zip(axes, ["CRPS (lower is better)", "90% interval score", "90% coverage"])
):
    ax.barh(
        names, [scores[n][k] for n in names], color=[f"C{i}" for i in range(4)]
    )
    ax.set_title(title, fontsize=10)
    if k:
        ax.set_yticks([])
axes[2].axvline(0.9, c="k", ls=":", lw=1)
axes[2].set_xlim(0.5, 1.0)
```

![Compare models with proper scores](../assets/gallery/compare-models.png)

## What to look at

- The CRPS and the interval score reward calibration and sharpness together, so a model cannot win by being wide.
- Coverage alone does not rank: the ensemble over-covers yet scores best, because its intervals are not much wider.

**Used here:** [`crps`][torchregress.metrics.crps], [`interval_score`][torchregress.metrics.interval_score], [`QuantileDistribution`][torchregress.distributions.QuantileDistribution], [`ensemble_mixture`][torchregress.metrics.ensemble_mixture], [proper scores](../math/scores.md).
