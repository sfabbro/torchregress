---
icon: lucide/shield
---

# Losses that resist bad labels

A few grossly wrong training labels can drag a squared-error fit away; robust losses bound their influence.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. A fraction of the training labels is replaced by gross errors; the test labels stay clean.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.losses import (
    CauchyLoss,
    TukeyBiweightLoss,
    WeightedHuberLoss,
    WeightedMSELoss,
)
from torchregress.metrics import rmse

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
X_train, X_test, y_test = X[:340], X[340:], y[340:]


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


g = torch.Generator().manual_seed(0)
fractions = [0.0, 0.1, 0.2, 0.3]
losses = {
    "MSE": WeightedMSELoss(),
    "Huber": WeightedHuberLoss(delta=1.0),
    "Cauchy": CauchyLoss(c=1.0),
    "Tukey": TukeyBiweightLoss(c=4.685),
}
scores = {name: [] for name in losses}
for frac in fractions:
    y_dirty = y[:340].clone()
    bad = (
        torch.rand(340, generator=g) < frac
    )  # replace a fraction of labels by gross errors
    y_dirty[bad] += 400 * torch.rand(int(bad.sum()), generator=g)
    for name, loss in losses.items():
        net, ym, ys = train(X_train, y_dirty, 1, loss)
        pred = ym + ys * net(X_test)[:, 0]
        scores[name].append(float(rmse(pred, y_test)))

fig, ax = plt.subplots(figsize=(5.5, 4))
for name, s in scores.items():
    ax.plot([100 * f for f in fractions], s, "o-", label=name)
ax.set(
    xlabel="corrupted training labels (%)", ylabel="RMSE on clean test labels"
)
ax.legend()
```

![Losses that resist bad labels](../assets/gallery/robust-losses.png)

## What to look at

- With no corruption every loss does about as well as MSE, so robustness costs little.
- As corruption grows MSE degrades fastest; Cauchy, which down-weights large residuals most, degrades least.

**Used here:** [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss], [`CauchyLoss`][torchregress.losses.CauchyLoss], [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss], [robust estimation](../math/robust.md).
