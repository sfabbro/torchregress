---
icon: lucide/scatter-chart
---

# Predict several targets together

Two targets that move together need a joint region; a full-covariance Gaussian head learns their correlation.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. Here body-mass index and disease progression are both predicted from the other nine inputs.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.losses import MultivariateGaussianLoss

data = load_diabetes()
X = torch.tensor(data.data, dtype=torch.float32)
Y = torch.stack(
    [X[:, 2], torch.tensor(data.target, dtype=torch.float32)], 1
)  # BMI, progression
X = torch.cat([X[:, :2], X[:, 3:]], 1)  # predict both from the other 9 inputs
X = (X - X.mean(0)) / X.std(0)
Y = (Y - Y.mean(0)) / Y.std(0)
train, test = slice(0, 340), slice(340, None)


def head(out):
    """[n, 5] -> mean [n, 2] and covariance [n, 2, 2] through a Cholesky factor."""
    L = torch.zeros(len(out), 2, 2)
    L[:, 0, 0], L[:, 1, 1] = out[:, 2].exp(), out[:, 3].exp()
    L[:, 1, 0] = out[:, 4]
    return out[:, :2], L @ L.transpose(1, 2)


torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(9, 64), torch.nn.SiLU(), torch.nn.Linear(64, 5)
)
opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
loss_fn = MultivariateGaussianLoss()
for _ in range(80):  # short training in place of early stopping
    opt.zero_grad()
    loss_fn(head(net(X[train])), Y[train]).backward()
    opt.step()

with torch.no_grad():
    mean, cov = head(net(X[test]))
diag = torch.diag_embed(
    cov.diagonal(dim1=1, dim2=2)
)  # same spreads, no correlation
r2 = 5.991  # chi-square(2) 90% quantile


def inside(c):
    d = (Y[test] - mean).unsqueeze(-1)
    return float(
        (d.transpose(1, 2) @ torch.linalg.solve(c, d))
        .squeeze()
        .le(r2)
        .float()
        .mean()
    )


t = torch.linspace(0, 2 * torch.pi, 100)
circle = torch.stack([t.cos(), t.sin()]) * r2**0.5
fig, ax = plt.subplots(figsize=(5.5, 4.5))
for i in range(4):
    for c, style, name in [
        (cov, "-", f"full covariance: joint coverage {inside(cov):.2f}"),
        (diag, "--", f"no correlation: joint coverage {inside(diag):.2f}"),
    ]:
        e = mean[i, :, None] + torch.linalg.cholesky(c[i]) @ circle
        ax.plot(
            e[0],
            e[1],
            style,
            c="C0" if style == "-" else "C2",
            lw=1.2,
            label=name if i == 0 else None,
        )
    ax.plot(*Y[test][i], "k*", ms=9)
ax.set(
    xlabel="body-mass index (standardised)",
    ylabel="disease progression (standardised)",
    title="90% joint regions for four test patients",
)
ax.legend(loc="lower right", fontsize=8)
```

![Predict several targets together](../assets/gallery/joint-targets.png)

## What to look at

- The full-covariance ellipses tilt with the learned correlation; the diagonal ones are axis-aligned.
- Over all test patients, the joint 90% region covers more often with the correlation than without it.

**Used here:** [`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss], [joint regression guide](../guide/joint-regression.md), [multivariate likelihood](../math/likelihood.md).
