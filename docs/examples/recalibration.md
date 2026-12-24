---
icon: lucide/gauge
---

# Recalibrate an over-confident model

A spread measured on the training rows is too small, because the network has seen them; 100 held-out rows repair it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform, Normal

from torchregress.calibration import PITCalibrator, VarianceTemperatureScaler
from torchregress.losses import WeightedMSELoss
from torchregress.metrics import coverage, crps, rmse
from torchregress.viz import plot_calibration

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
torch.manual_seed(0)
train, cal, test = torch.randperm(442).split([200, 100, 142])


def fit(x, y, loss_fn, n_outputs, seed=0, steps=100):
    """Train a small network; return the function from inputs to point predictions."""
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
    return lambda x_new: units(net(x_new).detach())


predict = fit(X[train], y[train], WeightedMSELoss(), 1, steps=500)
spread = rmse(predict(X[train]), y[train])  # on rows that the network fits closely
pred_cal, pred = (Normal(predict(X[rows]), spread) for rows in (cal, test))

curves = {
    "Training spread": pred,
    "One factor": VarianceTemperatureScaler().fit(pred_cal, y[cal])(pred),
    "PIT map": PITCalibrator().fit(pred_cal, y[cal])(pred),
}
fig, ax = plt.subplots(figsize=(4.8, 4.4))
for color, (name, p) in zip(["C2", "C0", "C1"], curves.items()):
    plot_calibration(p, y[test], label=name, color=color, ax=ax)
    print(f"{name:16s} coverage {coverage(p, y[test], alpha=0.1):.2f} CRPS {crps(p, y[test]):.1f}")
```

![Share of targets below each predicted quantile, before and after two recalibrations](../assets/gallery/recalibration.png)

- With the spread of the training residuals, 90% intervals hold 51% of the test patients. The repairs bring that to 87 and 88%, and the CRPS falls from 55 to 49.
- One factor is enough here, because the shape was right. The PIT map can also repair a wrong shape, and needs more rows: a few hundred.

**Used here:** [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler], [`PITCalibrator`][torchregress.calibration.PITCalibrator], [`plot_calibration`][torchregress.viz.plot_calibration], [definitions](../math/calibration.md).
