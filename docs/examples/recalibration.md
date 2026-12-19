---
icon: lucide/gauge
---

# Recalibrate an over-confident model

A network trained too long predicts spreads that are too small; a monotone remap of its CDF, fitted on the PIT values of held-out rows, restores the coverage.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.calibration import PITCalibrator
from torchregress.distributions import interval
from torchregress.losses import GaussianNLLLoss

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
X = (X - X.mean(0)) / X.std(0)
y = torch.tensor(y, dtype=torch.float32)
y = (y - y.mean()) / y.std()
train, cal, test = slice(0, 250), slice(250, 350), slice(350, None)

torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(10, 128), torch.nn.SiLU(), torch.nn.Linear(128, 2)
)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(600):  # no early stopping: the spread shrinks too far
    opt.zero_grad()
    GaussianNLLLoss()(net(X[train]), y[train, None]).backward()
    opt.step()

def predict(rows):  # the predictive distribution of some rows
    with torch.no_grad():
        out = net(X[rows])
    return torch.distributions.Normal(out[:, 0], out[:, 1].exp().sqrt())


remap = PITCalibrator().fit(predict(cal), y[cal])  # monotone map fitted on held-out rows

levels = torch.linspace(0.05, 0.95, 19)
curves = {
    "over-fitted head": predict(test),
    "after PIT recalibration": remap(predict(test)),  # a distribution with CDF R(F(y))
}
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect")
for name, dist in curves.items():
    hit = []
    for level in levels.tolist():
        lo, hi = interval(dist, alpha=1 - level)
        hit.append(((y[test] >= lo) & (y[test] <= hi)).float().mean())
    ax.plot(levels, hit, "o-", ms=4, label=name)
ax.set(xlabel="nominal central-interval level", ylabel="observed coverage")
ax.legend()
```

![Recalibrate an over-confident model](../assets/gallery/recalibration.png)

## What to look at

- The over-fitted head's central intervals cover far less than their nominal level at every level.
- After the remap the curve follows the diagonal. A single variance factor (`VarianceTemperatureScaler`) does not suffice here: a few rows with tiny predicted spreads pull its fit far too wide.

**Used here:** [`PITCalibrator`][torchregress.calibration.PITCalibrator], [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler], [calibration](../math/scores.md).
