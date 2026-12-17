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
from torchregress.losses import MultiQuantileLoss
from torchregress.metrics import coverage
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)
train, cal, test = slice(0, 250), slice(250, 350), slice(350, None)

torch.manual_seed(0)
fit = fit_tabular(
    TabularMLP(10, 2),
    MultiQuantileLoss([0.05, 0.95]),
    X[train],
    y[train],
    epochs=200,
)
q = fit.predict(X).sort(dim=-1).values  # [n, 2] = 5% and 95% quantiles

cqr = CQR(alpha=0.1)
cqr.calibrate(q[cal], y[cal])  # one margin added to both ends
lo, hi = (b[:, 0] for b in cqr.predict_interval(q[test]))  # [n, 1] -> [n]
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
