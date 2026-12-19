---
icon: lucide/waves
---

# Predict a mean and a spread

A point prediction says nothing about how far off it may be; a Gaussian head predicts the spread too.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.losses import GaussianNLLLoss

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
X_train, y_train, X_test, y_test = X[:340], y[:340], X[340:], y[340:]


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


net, ym, ys = train(X_train, y_train, 2, GaussianNLLLoss())
out = net(X_test)  # [n, 2] = [mean, log_var], standardised units
mean, std = ym + ys * out[:, 0], ys * (0.5 * out[:, 1]).exp()

order = mean.argsort()
rank = torch.arange(len(order))
fig, ax = plt.subplots(figsize=(7, 3.6))
for z, a in [(1.645, 0.2), (0.674, 0.35)]:  # 90% and 50% bands
    ax.fill_between(
        rank,
        (mean - z * std)[order],
        (mean + z * std)[order],
        color="C0",
        alpha=a,
        lw=0,
    )
ax.plot(
    rank, mean[order], c="C1", lw=1.5, label="predicted mean, 50% and 90% bands"
)
ax.scatter(rank, y_test[order], s=10, c="k", label="observed")
ax.set(
    xlabel="test patients, sorted by predicted mean",
    ylabel="disease progression",
)
ax.legend(loc="upper left")
```

![Predict a mean and a spread](../assets/gallery/gaussian-head.png)

## What to look at

- The bands widen where the model expects larger errors: the spread is learned per patient, not one number for everyone.
- Roughly 9 in 10 observed points should fall inside the light band. The [recalibration](recalibration.md) and [PIT](pit-diagnostics.md) examples check that properly.

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [Gaussian NLL](../math/likelihood.md#eq-gaussian-nll).
