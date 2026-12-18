---
icon: lucide/chart-no-axes-column
---

# Conformalized quantile regression

Quantile regression gives intervals whose width follows the data, but their coverage is not guaranteed; CQR adjusts both ends by one calibrated margin.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.conformal import CQR
from torchregress.distributions import interval
from torchregress.losses import MultiQuantileLoss
from torchregress.metrics import coverage

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
train_rows, cal, test = slice(0, 250), slice(250, 350), slice(350, None)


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


net, ym, ys = train(
    X[train_rows], y[train_rows], 2, MultiQuantileLoss([0.05, 0.95])
)
q = (ym + ys * net(X)).sort(dim=-1).values  # [n, 2] = 5% and 95% quantiles

cqr = CQR(alpha=0.1).fit(q[cal], y[cal])  # one margin added to both ends
lo, hi = (b[:, 0] for b in interval(cqr(q[test])))  # one target: [n, 1] -> [n]
raw_lo, raw_hi = q[test, 0], q[test, 1]

order = (lo + hi).argsort()
rank = torch.arange(len(order))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.fill_between(
    rank,
    lo[order],
    hi[order],
    alpha=0.25,
    lw=0,
    label=f"CQR: coverage {coverage((lo, hi), y[test]):.2f}",
)
ax.plot(
    rank,
    raw_lo[order],
    c="C1",
    lw=1,
    label=f"raw quantiles: coverage {coverage((raw_lo, raw_hi), y[test]):.2f}",
)
ax.plot(rank, raw_hi[order], c="C1", lw=1)
ax.scatter(rank, y[test][order], s=10, c="k")
ax.set(
    xlabel="test patients, sorted by interval centre",
    ylabel="disease progression",
)
ax.legend(loc="upper left")
```

![Conformalized quantile regression](../assets/gallery/conformalized-quantiles.png)

## What to look at

- The raw 5% and 95% quantiles cover 87% of test patients instead of 90%; CQR moves both ends out by the same margin and reaches 90%.
- The width still varies from patient to patient, which a constant-width conformal interval cannot do.

**Used here:** [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss], [`CQR`][torchregress.conformal.CQR], [pinball loss](../math/quantiles.md#eq-pinball).
