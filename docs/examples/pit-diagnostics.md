---
icon: lucide/chart-column
---

# Read a PIT histogram

The PIT value of a target is the predicted probability of a lower one; over calibrated predictions these values are uniform.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform, Normal

from torchregress.distributions import propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import crps
from torchregress.viz import plot_pit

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


pred = fit(X[:340], y[:340], GaussianNLLLoss(), 2)(X[340:])

fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.9), sharey=True, layout="constrained")
for ax, (name, k) in zip(axes, {"half the spread": 0.5, "as learned": 1, "twice the spread": 2}.items()):
    changed = Normal(pred.mean, k * pred.stddev)
    plot_pit(changed, y[340:], bins=10, ax=ax)
    ax.set_title(f"{name}: CRPS {crps(changed, y[340:]):.1f}", fontsize=10)
```

![PIT histograms with half the learned spread, the learned spread and twice the spread](../assets/gallery/pit-diagnostics.png)

- Too small a spread puts the targets in the tails: a U. Too large a spread piles them up in the middle: a hump. The band holds 95% of the bars of a calibrated prediction.
- The CRPS, a proper score, is lowest for the spread that the network learned.

**Used here:** [`plot_pit`][torchregress.viz.plot_pit], [`pit`][torchregress.metrics.pit], [`crps`][torchregress.metrics.crps], [definitions](../math/scores.md).
