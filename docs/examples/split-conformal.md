---
icon: lucide/brackets
---

# Intervals with guaranteed coverage

The intervals of a model cover what they claim only if the model is right; split conformal fixes the coverage with 100 held-out rows.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.conformal import SplitConformal
from torchregress.distributions import propagate, tree_map
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage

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


# trained for too long, on purpose
predict = fit(X[:250], y[:250], GaussianNLLLoss(), 2, steps=500)
pred, y_new = predict(X[250:]), y[250:]  # 192 unseen patients

levels = torch.linspace(0.5, 0.95, 10)
model, conformal = torch.zeros(10), torch.zeros(10)
for _ in range(50):  # 50 random splits into calibration and test rows
    cal, test = torch.randperm(192).split([100, 92])
    pred_cal, pred_test = (tree_map(lambda t, rows=rows: t[rows], pred) for rows in (cal, test))
    for i, level in enumerate(levels.tolist()):
        cp = SplitConformal(alpha=1 - level, normalize=True).fit(pred_cal, y_new[cal])
        model[i] += coverage(pred_test, y_new[test], alpha=1 - level) / 50
        conformal[i] += coverage(cp(pred_test), y_new[test]) / 50

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0.5, 0.95], [0.5, 0.95], "k:", lw=1, label="as claimed")
ax.plot(levels, model, "o-", label="Gaussian head")
ax.plot(levels, conformal, "s-", label="split conformal")
ax.set(xlabel="claimed coverage", ylabel="coverage of the test rows, mean of 50 splits")
ax.legend()
```

![Coverage against the claimed level, for the network and after split conformal](../assets/gallery/split-conformal.png)

- Trained for too long, the network is far too sure of itself: its 90% intervals hold 67% of the patients. Split conformal is on the diagonal at every level.
- `normalize=True` divides the residuals by the predicted spread, so the intervals stay narrow where the network is sure.

**Used here:** [`SplitConformal`][torchregress.conformal.SplitConformal], [`coverage`][torchregress.metrics.coverage], [the guarantee](../math/conformal.md#eq-conformal-coverage).
