---
icon: lucide/chart-no-axes-column
---

# Conformalized quantile regression

Quantile regression gives intervals whose width follows the data, but no guarantee; CQR moves both ends by one calibrated amount.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.conformal import CQR
from torchregress.distributions import interval, propagate
from torchregress.losses import MultiQuantileLoss
from torchregress.metrics import coverage

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target

torch.manual_seed(3)
train, cal, test = torch.randperm(442).split([250, 100, 92])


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


predict = fit(X[train], y[train], MultiQuantileLoss([0.05, 0.95]), 2, steps=300)
raw = interval(predict(X[test]), alpha=0.1)
cqr = interval(CQR(alpha=0.1).fit(predict(X[cal]), y[cal])(predict(X[test])))

order = (raw[0] + raw[1]).argsort()
fig, ax = plt.subplots(figsize=(7, 3.6))
low, high = (end[order] for end in cqr)
label = f"after CQR: coverage {coverage(cqr, y[test]):.2f}"
ax.fill_between(range(92), low, high, alpha=0.25, lw=0, label=label)
low, high = (end[order] for end in raw)
ax.plot(low, c="C1", lw=1, label=f"5% and 95% quantiles: coverage {coverage(raw, y[test]):.2f}")
ax.plot(high, c="C1", lw=1)
ax.scatter(range(92), y[test][order], s=10, c="k")
ax.set(xlabel="test patients, sorted by interval centre", ylabel="disease progression")
ax.legend(loc="upper left")
```

![Quantile intervals of 92 test patients, before and after CQR](../assets/gallery/conformalized-quantiles.png)

- The quantiles alone hold 76% of these test patients instead of 90%; CQR moves both ends by the same amount and reaches 89%. Over twelve random splits the averages are 76% and 90%.
- The width still follows the data, which an interval of constant width cannot do.

**Used here:** [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss], [`CQR`][torchregress.conformal.CQR], [pinball loss](../math/quantiles.md#eq-pinball).
