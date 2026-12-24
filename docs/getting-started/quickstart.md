---
icon: lucide/rocket
---

# Quick start

Predict a distribution instead of a number, score it, and make the coverage of its intervals a
guarantee. The blocks run from top to bottom as one script.

## Train

The data ship with scikit-learn: 442 patients, 10 inputs, and the progression of their disease one
year later.

```python
import torch
import torchregress as tr
from sklearn.datasets import load_diabetes

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = (X - X.mean(0)) / X.std(0), ((y - y.mean()) / y.std())[:, None]  # [n, 10] and [n, 1]

torch.manual_seed(0)
train, cal, test = torch.randperm(len(X)).split([240, 100, 102])

net = torch.nn.Sequential(
    torch.nn.Linear(10, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 2),  # a mean and a spread per row
)
loss_fn = tr.GaussianNLLLoss()
opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=3e-2)
for _ in range(200):
    opt.zero_grad()
    loss_fn(net(X[train]), y[train]).backward()
    opt.step()
```

A loss is a PyTorch module, called with the output of the network and the target. This one is the
likelihood of a Gaussian ([definition](../math/likelihood.md#eq-gaussian-nll)), so the network also
learns how far off it is.

## Predict

```python
def predict(rows):
    with torch.no_grad():
        return loss_fn.distribution(net(X[rows]))  # a torch.distributions.Normal


pred = predict(test)
print(pred.mean[:3, 0], pred.stddev[:3, 0])
print("CRPS", tr.crps(pred, y[test]), "coverage", tr.coverage(pred, y[test], alpha=0.1))
```

A prediction is a [`torch.distributions`](https://pytorch.org/docs/stable/distributions.html)
object: it has a mean, quantiles and draws, and [the scores](../guide/metrics.md) take it as it is.

The 90% intervals of this one contain 84% of the new patients: a network trained on 240 rows is a
little too sure of itself.

## Guarantee

[`SplitConformal`][torchregress.conformal.SplitConformal] rescales the intervals on patients that the
network has not seen. They then contain at least 90% of new ones on average, however wrong the network
is ([why](../math/conformal.md#eq-conformal-coverage)):

```python
cp = tr.SplitConformal(alpha=0.1, normalize=True).fit(predict(cal), y[cal])
safe = cp(pred)                # the same prediction, with intervals that hold
low, high = tr.interval(safe)  # each [102, 1]
print("coverage", tr.coverage(safe, y[test]), "width", (high - low).mean())
```

```python
import matplotlib.pyplot as plt
from torchregress.viz import plot_intervals

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
plot_intervals(pred, y[test], ax=axes[0])
plot_intervals(safe, y[test], ax=axes[1])
```

![90% intervals of the test patients, from the network and after conformal prediction](../assets/images/plots/quickstart.png)

The coverage is now 92%, with intervals that are a fifth wider. They stay widest for the patients
that the network was least sure about, which is what `normalize=True` asks for.

## Or in one call

If you have a table and no network of your own, [`JointRegressor`][torchregress.joint.JointRegressor]
does all of this: it trains a residual network with early stopping, recalibrates it, and keeps rows
aside for the guarantee.

```python
from torchregress.joint import JointRegressor

rows = torch.cat([train, cal])
model = JointRegressor("gaussian").fit(X[rows], y[rows])
auto = model.predict(X[test])                                 # a distribution per patient
low, high = model.region(X[test], alpha=0.1).bounding_box()   # intervals that hold
print("CRPS", tr.crps(auto, y[test]), "coverage", tr.coverage((low, high), y[test]))
```

`"mixture"` allows skewed and two-peaked predictions. `JointRegressor()`, with no argument, trains
several kinds of network and weights them by their score on held-out rows: usually the best choice,
in a minute or two instead of a second. All of them take
[several targets](../guide/several-targets.md) at once.

## Next

- [Choose a method](choose.md): from your problem to the loss or method to start with.
- [Cookbook](../cookbook.md): quantiles, outliers, ensembles and several targets, next to the
  scikit-learn, MAPIE or torchmetrics code.
- [Examples](../examples/index.md): figures, most of them on real data, and the code that draws them.
- [Concepts](concepts.md): the ideas and the conventions behind every call.
