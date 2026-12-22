---
icon: lucide/shield
---

# Losses that resist bad labels

A few grossly wrong labels drag a squared-error fit away; robust losses bound their influence.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. Some training labels are replaced by gross errors; the test labels stay clean.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress import losses
from torchregress.metrics import rmse

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target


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


loss_fns = {
    "squared error": losses.WeightedMSELoss(),
    "Huber": losses.WeightedHuberLoss(delta=0.5),
    "Cauchy": losses.RobustLoss(alpha=0.0, scale=0.5),
    "Tukey": losses.TukeyBiweightLoss(c=2.5),
}
shares = [0.0, 0.1, 0.2, 0.3]
errors = {name: [] for name in loss_fns}
torch.manual_seed(0)
for share in shares:
    bad = torch.rand(340, 1) < share
    dirty = y[:340] + bad * 400 * torch.rand(340, 1)  # errors of up to 400
    for name, loss_fn in loss_fns.items():
        errors[name].append(rmse(fit(X[:340], dirty, loss_fn, 1)(X[340:]), y[340:]))

fig, ax = plt.subplots(figsize=(5.5, 4))
for name, error in errors.items():
    ax.plot([100 * s for s in shares], error, "o-", label=name)
ax.set(xlabel="wrong training labels (%)", ylabel="RMSE on clean test labels")
ax.legend()
```

![Error on clean test labels against the share of wrong training labels](../assets/gallery/robust-losses.png)

- With clean labels, every loss does about as well. With 30% wrong labels, squared error is off by 81, the others by 56 to 59.
- Huber lets a wrong label pull with a constant force; Cauchy and Tukey give it almost none.

**Used here:** [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss], [`RobustLoss`][torchregress.losses.RobustLoss], [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss], [robust estimation](../math/robust.md).
