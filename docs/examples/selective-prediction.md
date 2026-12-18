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

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
X_train, y_train, X_test, y_test = X[:300], y[:300], X[300:], y[300:]


def train(x, y, out_dim, loss_fn, seed=0):
    """Small MLP fitted full-batch on standardised inputs and target."""
    torch.manual_seed(seed)
    xm, xs, ym, ys = x.mean(0), x.std(0), y.mean(), y.std()
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, out_dim),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(500):
        opt.zero_grad()
        loss_fn(net((x - xm) / xs), ((y - ym) / ys)[:, None]).backward()
        opt.step()
    # outputs stay in standardised units; ym and ys map them back
    return lambda x_new: net((x_new - xm) / xs).detach(), ym, ys


members = []
for seed in range(5):  # a deep ensemble of five Gaussian heads
    net, ym, ys = train(X_train, y_train, 2, GaussianNLLLoss(), seed=seed)
    out = net(X_test)
    members.append(torch.stack([ym + ys * out[:, 0], ys**2 * out[:, 1].exp()]))
mu, var = torch.stack(members).unbind(1)  # each [M, n], target units
mean = mu.mean(0)
total_std = (var.mean(0) + mu.var(0, unbiased=False)).sqrt()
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

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`plot_risk_coverage_curve`][torchregress.viz.plot_risk_coverage_curve].
