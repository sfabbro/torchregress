---
icon: lucide/waves
---

# Predict a mean and a spread

A point prediction says nothing about how far off it may be; a Gaussian head predicts the spread too.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.distributions import interval, propagate
from torchregress.losses import GaussianNLLLoss

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target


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


pred = fit(X[:340], y[:340], GaussianNLLLoss(), 2)(X[340:])  # a Normal per patient
order = pred.mean[:, 0].argsort()

fig, ax = plt.subplots(figsize=(7, 3.6))
for alpha, shade in [(0.1, 0.2), (0.5, 0.35)]:  # 90% and 50% intervals
    low, high = interval(pred, alpha=alpha)
    ax.fill_between(range(102), low[order, 0], high[order, 0], color="C0", alpha=shade, lw=0)
ax.plot(pred.mean[order], c="C1", lw=1.5, label="predicted mean, 50% and 90% intervals")
ax.scatter(range(102), y[340:][order], s=10, c="k", label="observed")
ax.set(xlabel="test patients, sorted by predicted mean", ylabel="disease progression")
ax.legend(loc="upper left")
```

![Predicted mean with 50% and 90% intervals for 102 test patients](../assets/gallery/gaussian-head.png)

- The bands widen where the network expects larger errors: it learned one spread per patient.
- About 9 of 10 points should be inside the light band. [Reading a PIT histogram](pit-diagnostics.md) checks every level at once.

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`interval`][torchregress.distributions.interval], [Gaussian likelihood](../math/likelihood.md#eq-gaussian-nll).
