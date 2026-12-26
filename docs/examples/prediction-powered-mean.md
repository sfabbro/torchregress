---
icon: lucide/sigma
---

# Estimate a mean from few labels

With a few labelled patients and predictions for many, the confidence interval of the mean gets narrower without a bias.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. A model trained on 150 patients predicts the other 292, of whom only a few get their label.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.inference import ppi_mean
from torchregress.losses import WeightedMSELoss

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target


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


pred = fit(X[:150], y[:150], WeightedMSELoss(), 1)(X[150:])[:, 0]
truth = y[150:, 0]

torch.manual_seed(0)
sizes = [15, 30, 60, 120]
errors = {"labels alone": [], "labels and predictions": []}
for n in sizes:
    draws = [torch.randperm(292).split([n, 292 - n]) for _ in range(200)]
    for name, power in [("labels alone", 0.0), ("labels and predictions", None)]:
        estimates = [ppi_mean(truth[a], pred[a], pred[b], power=power) for a, b in draws]
        errors[name].append(torch.stack([e.scale for e in estimates]).mean())

fig, ax = plt.subplots(figsize=(5.5, 4))
for name, color in zip(errors, ["C2", "C0"]):
    ax.plot(sizes, errors[name], "o-", c=color, label=name)
ax.set(xscale="log", xlabel="labelled patients", ylabel="standard error of the mean")
ax.set_xticks(sizes, sizes)
ax.minorticks_off()
ax.legend()
```

![Standard error of the mean against the number of labels, with and without predictions](../assets/gallery/prediction-powered-mean.png)

- With 15 labels, the predictions cut the error bar from 20 to 15, as if there were 25 labels. The gain shrinks when the labels are many or the predictions poor.
- The interval stays valid whatever the predictions: with 15 labels, the 95% interval holds the mean in 95% of the draws.

**Used here:** [`ppi_mean`][torchregress.inference.ppi_mean], [averages and effects](../guide/inference.md), [prediction-powered inference](../math/inference.md).
