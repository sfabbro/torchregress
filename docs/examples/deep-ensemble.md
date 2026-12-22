---
icon: lucide/layers
---

# Know when the model is guessing

A single network is as sure of itself far from its training data as near it; the members of an ensemble disagree there.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. One input, the body-mass index, and only patients with a low one for training.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.distributions import mixture, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import uncertainty_decomposition

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
bmi = X[:, 2:3]
seen = bmi[:, 0] < 0.6


def fit(x, y, loss_fn, n_outputs, seed=0, steps=100):
    """Train a small network; return the function from inputs to predictions."""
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
    return lambda x_new: propagate(units, loss_fn.distribution(net(x_new).detach()))


grid = torch.linspace(-2.1, 3.8, 200)[:, None]
members = [fit(bmi[seen], y[seen], GaussianNLLLoss(), 2, seed=s)(grid) for s in range(5)]
mean = mixture(members).mean[:, 0]
parts = uncertainty_decomposition(members)  # variances: aleatoric, epistemic, total

fig, ax = plt.subplots(figsize=(7, 3.6))
for name, shade, part in [("in all", 0.2, "total"), ("the members disagree", 0.5, "epistemic")]:
    sd = parts[part][:, 0].sqrt()
    ax.fill_between(grid[:, 0], mean - 2 * sd, mean + 2 * sd, alpha=shade, lw=0, label=f"± 2 std, {name}")
for member in members:
    ax.plot(grid, member.mean, c="C1", lw=0.8, alpha=0.7)
ax.scatter(bmi[seen], y[seen], s=6, c="k", label="training patients")
ax.scatter(bmi[~seen], y[~seen], s=6, c="0.6", label="other patients")
ax.set(xlabel="body-mass index (standardized)", ylabel="disease progression")
ax.legend(loc="upper left", fontsize=8)
```

![Five networks that agree on the training data and fan out beyond it](../assets/gallery/deep-ensemble.png)

- Where there were training patients the members agree, and the spread is nearly all noise.
- Beyond them they fan out, and the band widens although nothing told it to. The band is still a guess there: more members do not make it right.

**Used here:** [`mixture`][torchregress.distributions.mixture], [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition], [the two parts](../math/uncertainty.md#eq-ensemble-decomposition).
