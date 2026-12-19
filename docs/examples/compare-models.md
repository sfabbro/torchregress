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

from torchregress.distributions import QuantileDistribution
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

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
train_rows, cal, test = slice(0, 250), slice(250, 340), slice(340, None)
levels = torch.linspace(0.05, 0.95, 19)


def train(x, y, out_dim, loss_fn, seed=0):
    """Small MLP fitted full-batch on standardised inputs and target."""
    torch.manual_seed(seed)
    xm, xs, ym, ys = x.mean(0), x.std(0), y.mean(), y.std()
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, out_dim),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(500):
        opt.zero_grad()
        loss_fn(net((x - xm) / xs), ((y - ym) / ys)[:, None]).backward()
        opt.step()
    # outputs stay in standardised units; ym and ys map them back
    return lambda x_new: net((x_new - xm) / xs).detach(), ym, ys


X_tr, y_tr = X[train_rows], y[train_rows]
net, ym, ys = train(X_tr, y_tr, 1, WeightedMSELoss())
point = ym + ys * net(X)[:, 0]
resid_std = (point[cal] - y[cal]).pow(2).mean().sqrt()
net, ym, ys = train(X_tr, y_tr, 2, GaussianNLLLoss())
gauss = net(X[test])  # [mean, log_var], standardised units
net, ym, ys = train(X_tr, y_tr, 19, MultiQuantileLoss(levels.tolist()))
quant = ym + ys * net(X[test])
members = []
for seed in range(5):
    net, ym, ys = train(X_tr, y_tr, 2, GaussianNLLLoss(), seed=seed)
    out = net(X[test])
    members.append(torch.stack([ym + ys * out[:, 0], ys**2 * out[:, 1].exp()]))
mu, var = torch.stack(members).unbind(1)  # each [M, n], target units

# every model becomes a torch distribution, so one set of metrics scores them all
preds = {
    "MSE + constant spread": Normal(point[test], resid_std),
    "Gaussian head": Normal(
        ym + ys * gauss[:, 0], ys * (0.5 * gauss[:, 1]).exp()
    ),
    "19 quantiles": QuantileDistribution(levels, quant),
    "deep ensemble (5)": ensemble_mixture(mu, var),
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
