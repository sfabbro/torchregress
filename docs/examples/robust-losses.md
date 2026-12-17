---
icon: lucide/shield
---

# Losses that resist bad labels

A few grossly wrong training labels can drag a squared-error fit away; robust losses bound their influence.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. A fraction of the training labels is replaced by gross errors; the test labels stay clean.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.losses import (
    CauchyLoss,
    TukeyBiweightLoss,
    WeightedHuberLoss,
    WeightedMSELoss,
)
from torchregress.metrics import rmse
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)
X_train, X_test, y_test = X[:340], X[340:], y[340:]

g = torch.Generator().manual_seed(0)
fractions = [0.0, 0.1, 0.2, 0.3]
losses = {
    "MSE": WeightedMSELoss(),
    "Huber": WeightedHuberLoss(delta=1.0),
    "Cauchy": CauchyLoss(c=1.0),
    "Tukey": TukeyBiweightLoss(c=4.685),
}
scores = {name: [] for name in losses}
for frac in fractions:
    y_dirty = y[:340].clone()
    bad = (
        torch.rand(340, generator=g) < frac
    )  # replace a fraction of labels by gross errors
    y_dirty[bad] += 400 * torch.rand(int(bad.sum()), generator=g)
    for name, loss in losses.items():
        torch.manual_seed(0)
        fit = fit_tabular(TabularMLP(10, 1), loss, X_train, y_dirty, epochs=150)
        scores[name].append(float(rmse(fit.predict(X_test)[:, 0], y_test)))

fig, ax = plt.subplots(figsize=(5.5, 4))
for name, s in scores.items():
    ax.plot([100 * f for f in fractions], s, "o-", label=name)
ax.set(
    xlabel="corrupted training labels (%)", ylabel="RMSE on clean test labels"
)
ax.legend()
```

![Losses that resist bad labels](../assets/gallery/robust-losses.png)

## What to look at

- With no corruption every loss does about as well as MSE, so robustness costs little.
- As corruption grows MSE degrades fastest; Cauchy, which down-weights large residuals most, degrades least.

**Used here:** [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss], [`CauchyLoss`][torchregress.losses.CauchyLoss], [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss], [robust estimation](../math/robust.md).
