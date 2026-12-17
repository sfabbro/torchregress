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
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
X_train, y_train, X_test, y_test = X[:340], y[:340], X[340:], y[340:]

torch.manual_seed(0)
fit = fit_tabular(
    TabularMLP(10, 2), GaussianNLLLoss(), X_train, y_train, epochs=200
)
out = fit.predict(X_test)  # [n, 2] = [mean, log_var], target units
mean, std = out[:, 0], out[:, 1].exp().sqrt()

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

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`fit_tabular`][torchregress.models.fit_tabular], [Gaussian NLL](../math/likelihood.md#eq-gaussian-nll).
