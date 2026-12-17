---
icon: lucide/filter
---

# Abstain on the hardest cases

If the model may defer some patients to a human, it should defer the ones it is least sure about.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.losses import GaussianNLLLoss
from torchregress.models import TabularMLP, fit_tabular_ensemble

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)
X_train, y_train, X_test, y_test = X[:300], y[:300], X[300:], y[300:]

ens = fit_tabular_ensemble(
    lambda seed: TabularMLP(10, 2),
    GaussianNLLLoss(),
    X_train,
    y_train,
    n_members=5,
    epochs=150,
)
members = ens.predict_members(X_test)  # [M, n, 2] = [mean, log_var]
mean = members[..., 0].mean(0)
total_std = (
    members[..., 1].exp().mean(0) + members[..., 0].var(0, unbiased=False)
).sqrt()
err = (mean - y_test).abs()

kept = torch.linspace(0.1, 1.0, 46)


def curve(score):  # mean error of the rows we keep
    order = score.argsort()
    return [float(err[order[: max(1, int(k * len(err)))]].mean()) for k in kept]


fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(kept, curve(total_std), label="reject the most uncertain first")
ax.axhline(float(err.mean()), c="C1", label="reject at random (on average)")
ax.plot(
    kept, curve(err), ls=":", c="k", label="oracle (reject the largest errors)"
)
ax.set(
    xlabel="fraction of patients kept",
    ylabel="mean absolute error of kept patients",
)
ax.legend()
```

![Abstain on the hardest cases](../assets/gallery/selective-prediction.png)

## What to look at

- Keeping the 20% of patients with the smallest predicted spread halves the mean error.
- The gap to the oracle curve is how much better a perfect uncertainty estimate would do.

**Used here:** [`fit_tabular_ensemble`][torchregress.models.fit_tabular_ensemble], [`plot_risk_coverage_curve`][torchregress.viz.plot_risk_coverage_curve].
