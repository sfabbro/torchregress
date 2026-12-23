---
icon: lucide/trophy
---

# Compare models with proper scores

Points with a constant spread, a Gaussian head, quantiles and an ensemble all predict distributions, so the same scores rank them.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. Each model is trained twice: for 100 steps, and for 300, which is too long for 250 patients.

```python
from functools import partial

import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform, Normal

from torchregress import losses
from torchregress.distributions import mixture, propagate
from torchregress.metrics import report, rmse

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
torch.manual_seed(0)
train, cal, test = torch.randperm(442).split([250, 90, 102])


def fit(x, y, loss_fn, n_outputs, seed=0, steps=100):
    """Train a small network; return the function from inputs to predictions."""
    torch.manual_seed(seed)
    units = AffineTransform(y.mean(), y.std())  # train on targets of unit spread
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, n_outputs)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(steps):  # few: with so few rows it soon overfits
        opt.zero_grad()
        loss_fn(net(x), units.inv(y)).backward()
        opt.step()
    return lambda x_new: propagate(units, loss_fn.distribution(net(x_new).detach()))


squared_error = losses.DistributionNLLLoss(partial(Normal, scale=1.0))
quantiles = losses.MultiQuantileLoss(torch.linspace(0.05, 0.95, 19).tolist())


def predictions(steps):
    data = X[train], y[train]
    point = fit(*data, squared_error, 1, steps=steps)
    members = [fit(*data, losses.GaussianNLLLoss(), 2, s, steps)(X[test]) for s in range(5)]
    return {
        "constant spread": Normal(point(X[test]).mean, rmse(point(X[cal]).mean, y[cal])),
        "Gaussian head": members[0],
        "19 quantiles": fit(*data, quantiles, 19, steps=steps)(X[test]),
        "ensemble of 5": mixture(members),
    }


names = {"rmse": "RMSE", "crps": "CRPS", "interval_score": "90% interval score", "coverage": "coverage"}
fig, axes = plt.subplots(1, 4, figsize=(10, 2.7), sharey=True, layout="constrained")
for steps, color in [(100, "C0"), (300, "C2")]:
    scores = {name: report(p, y[test], alpha=0.1) for name, p in predictions(steps).items()}
    for ax, key in zip(axes, names):
        values = [s[key] for s in scores.values()]
        ax.plot(values, list(scores), "o", c=color, ms=9, label=f"{steps} steps")
for ax, title in zip(axes, names.values()):
    ax.set_title(title, fontsize=10)
    ax.margins(x=0.1, y=0.15)
    ax.grid(axis="y", c="0.9")
axes[0].invert_yaxis()
axes[0].legend(fontsize=8)
axes[3].axvline(0.9, c="k", ls=":", lw=1)
```

![RMSE, CRPS, interval score and coverage of four models, trained for 100 and for 300 steps](../assets/gallery/compare-models.png)

- After 100 steps the four models score alike, within the noise of 102 patients.
- After 300, the constant spread has the worst RMSE and the best interval score: it was measured on held-out patients. The other models learned their spread on patients that they had seen, and their 90% intervals hold 68 to 76% of the new ones.

**Used here:** [`report`][torchregress.metrics.report], [`mixture`][torchregress.distributions.mixture], [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss], [proper scores](../math/scores.md).
