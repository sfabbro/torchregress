---
icon: lucide/move-right
---

# Intervals under covariate shift

When test patients differ from the calibration patients, plain conformal intervals lose their coverage; weighting the calibration rows by a density ratio restores most of it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. Lower-risk patients (by body-mass index and blood serum) are sampled for training and calibration; the rest form the test set.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LogisticRegression

from torchregress.conformal import SplitConformal
from torchregress.losses import WeightedMSELoss
from torchregress.metrics import coverage
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)
g = torch.Generator().manual_seed(0)
score = torch.tensor(X[:, 2] + X[:, 8])  # BMI + blood serum (s5)
source = torch.rand(len(y), generator=g) < torch.sigmoid(
    -30 * score
)  # low-risk patients
src, tgt = source.nonzero()[:, 0], (~source).nonzero()[:, 0]
train, cal = src[: len(src) // 2], src[len(src) // 2 :]

torch.manual_seed(0)
fit = fit_tabular(
    TabularMLP(10, 1), WeightedMSELoss(), X[train], y[train], epochs=200
)
pred = fit.predict(X)[:, 0]

# density ratio p_target(x) / p_source(x) from a classifier that tells the two apart
clf = LogisticRegression(C=10.0, max_iter=1000).fit(X, (~source).numpy())
p = torch.tensor(clf.predict_proba(X)[:, 1], dtype=torch.float32)
w = p / (1 - p)

alphas = 1 - torch.linspace(0.5, 0.95, 10)
plain, weighted = [], []
for a in alphas:
    cp = SplitConformal(alpha=float(a))
    cp.calibrate(pred[cal], y[cal])
    plain.append(coverage(cp.predict_interval(pred[tgt]), y[tgt]))
    cpw = SplitConformal(alpha=float(a))
    cpw.calibrate(pred[cal], y[cal], weights=w[cal])
    weighted.append(
        coverage(cpw.predict_interval(pred[tgt], test_weights=w[tgt]), y[tgt])
    )

fig, ax = plt.subplots(figsize=(5, 4))
nominal = 1 - alphas
ax.plot(nominal, nominal, "k:", lw=1, label="nominal")
ax.plot(nominal, plain, "o-", label="split conformal")
ax.plot(nominal, weighted, "s-", label="weighted split conformal")
ax.set(xlabel="nominal coverage", ylabel="coverage on the shifted patients")
ax.legend()
```

![Intervals under covariate shift](../assets/gallery/covariate-shift.png)

## What to look at

- Plain split conformal under-covers the shifted patients at every level.
- Weighting by the classifier's density ratio moves the curve most of the way back to the diagonal; it can only correct the shift the classifier sees.

**Used here:** [`SplitConformal`][torchregress.conformal.SplitConformal] with `weights=`, [`coverage`][torchregress.metrics.coverage], [weighted conformal](../math/conformal.md).
