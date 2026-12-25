---
icon: lucide/filter
---

# Leave the hardest cases to a person

If a model may pass some patients on to a doctor, it should pass on the ones it is least sure about.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.distributions import mixture, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import risk_coverage_curve

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target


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


pred = mixture([fit(X[:300], y[:300], GaussianNLLLoss(), 2, seed=s)(X[300:]) for s in range(5)])
error = (pred.mean - y[300:]).abs()[:, 0]

fig, ax = plt.subplots(figsize=(5.5, 4))
by_spread = risk_coverage_curve(error, pred.stddev[:, 0])
by_error = risk_coverage_curve(error, error)
ax.plot(by_spread["coverage"], by_spread["risk"], label="drop the largest spreads first")
ax.axhline(error.mean(), c="C2", label="drop at random")
ax.plot(by_error["coverage"], by_error["risk"], ls=":", c="k", label="drop the largest errors first")
ax.set(xlabel="share of patients kept", ylabel="mean absolute error of those kept")
ax.legend()
```

![Mean error of the patients kept, by predicted spread, at random and by true error](../assets/gallery/selective-prediction.png)

- Keeping the tenth of the patients with the smallest predicted spread cuts the mean error from 42 to 16; keeping half, to 35.
- The dotted curve sorts by the true errors: no measure of uncertainty can do better.

**Used here:** [`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve], [`mixture`][torchregress.distributions.mixture], [risk and coverage](../math/checks.md#which-rows-to-trust).
