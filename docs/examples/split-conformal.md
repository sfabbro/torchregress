---
icon: lucide/brackets
---

# Intervals with guaranteed coverage

Model-based intervals cover what they claim only if the model is right; split conformal fixes the coverage with 100 held-out rows.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.conformal import SplitConformal
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)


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


net, ym, ys = train(X[:250], y[:250], 2, GaussianNLLLoss())
out = net(X[250:])  # the 192 rows the model never saw
mean, std, y_new = ym + ys * out[:, 0], ys * (0.5 * out[:, 1]).exp(), y[250:]

levels = torch.linspace(0.5, 0.95, 10)
gauss, conf = torch.zeros(10), torch.zeros(10)
for rep in range(50):  # 50 random calibration / test splits
    perm = torch.randperm(
        len(y_new), generator=torch.Generator().manual_seed(rep)
    )
    cal, test = perm[:100], perm[100:]
    for i, level in enumerate(levels):
        z = torch.distributions.Normal(0, 1).icdf((1 + level) / 2)
        gauss[i] += (
            coverage(
                (mean[test] - z * std[test], mean[test] + z * std[test]),
                y_new[test],
            )
            / 50
        )
        cp = SplitConformal(
            alpha=float(1 - level), normalize_fn=lambda pred, s: s
        )
        cp.calibrate(
            mean[cal], y_new[cal], x=std[cal]
        )  # residuals divided by std
        conf[i] += (
            coverage(cp.predict_interval(mean[test], x=std[test]), y_new[test])
            / 50
        )

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0.5, 0.95], [0.5, 0.95], "k:", lw=1, label="nominal")
ax.plot(levels, gauss, "o-", label="Gaussian head")
ax.plot(levels, conf, "s-", label="split conformal")
ax.set(xlabel="nominal coverage", ylabel="test coverage (mean of 50 splits)")
ax.legend()
```

![Intervals with guaranteed coverage](../assets/gallery/split-conformal.png)

## What to look at

- The Gaussian head's intervals cover more than they promise here (they are too wide); conformal intervals sit on the diagonal at every level.
- Dividing the residuals by the predicted spread keeps the conformal intervals narrow where the model is sure and wide where it is not.

**Used here:** [`SplitConformal`][torchregress.conformal.SplitConformal], [`coverage`][torchregress.metrics.coverage], [coverage guarantee](../math/conformal.md#eq-conformal-coverage).
