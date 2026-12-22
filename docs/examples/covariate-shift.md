---
icon: lucide/move-right
---

# Intervals for patients of another kind

When the new patients differ from those used for calibration, conformal intervals lose their coverage; weights restore most of it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. The patients who came first, to train and calibrate the model, are more often at low risk, by body-mass index and blood serum.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.conformal import SplitConformal
from torchregress.losses import WeightedMSELoss
from torchregress.metrics import coverage
from torchregress.test_time import DensityRatio

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
risk = X[:, [2, 8]].sum(1)


def fit(x, y, loss_fn, n_outputs, seed=0, steps=100):
    """Train a small network; return the function from inputs to point predictions."""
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
    return lambda x_new: units(net(x_new).detach())


levels = torch.linspace(0.5, 0.95, 10)
plain, weighted = torch.zeros(10), torch.zeros(10)
for draw in range(10):  # ten random draws of who came first
    torch.manual_seed(draw)
    first = torch.rand(442) < torch.sigmoid(-0.6 * risk)
    old, new = first.nonzero()[:, 0], (~first).nonzero()[:, 0]
    train, cal = old[: len(old) // 2], old[len(old) // 2 :]
    predict = fit(X[train], y[train], WeightedMSELoss(), 1)
    ratio = DensityRatio().fit(X[old], X[new])  # how much more common each patient is now
    w_cal, w_new = ratio(X[cal]), ratio(X[new])
    for i, level in enumerate(levels.tolist()):
        cp = SplitConformal(alpha=1 - level).fit(predict(X[cal]), y[cal])
        plain[i] += coverage(cp(predict(X[new])), y[new]) / 10
        cp = SplitConformal(alpha=1 - level).fit(predict(X[cal]), y[cal], weights=w_cal)
        weighted[i] += coverage(cp(predict(X[new]), test_weights=w_new), y[new]) / 10

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0.5, 0.95], [0.5, 0.95], "k:", lw=1, label="as claimed")
ax.plot(levels, plain, "o-", c="C2", label="split conformal")
ax.plot(levels, weighted, "s-", c="C0", label="with weights")
ax.set(xlabel="claimed coverage", ylabel="coverage of the new patients")
ax.legend()
```

![Coverage of the new patients against the claimed level, with and without weights](../assets/gallery/covariate-shift.png)

- Without weights the intervals miss the new patients more often than claimed at every level: 83% instead of 90%. The weights close about two thirds of the gap.
- At the highest levels, some patients are so unlike the first ones that no finite interval can be promised. Theirs is infinite, with a warning, and counts as covered.

**Used here:** [`DensityRatio`][torchregress.test_time.DensityRatio], [`SplitConformal`][torchregress.conformal.SplitConformal], [data that change](../guide/shift.md).
