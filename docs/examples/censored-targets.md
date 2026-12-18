---
icon: lucide/arrow-up-to-line
---

# Targets cut off at a limit

An instrument that reads at most 200 records 200 for every larger value; treating those readings as exact biases every fit near the limit.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. Every target above 200 is recorded as 200 and flagged as right-censored.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import Normal

from torchregress.distributions import censor
from torchregress.metrics import nll

X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
X = (X - X.mean(0)) / X.std(0)
y = torch.tensor(y, dtype=torch.float32)
limit = 200.0  # the assay reads at most 200
y_seen = y.clamp(max=limit)
censored = y > limit  # these rows read 200: the true value is at least 200
train, test = slice(0, 340), slice(340, None)
scale = 100.0  # work in units of 100


def train_head(censored_at=None):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(10, 32), torch.nn.SiLU(), torch.nn.Linear(32, 2)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(300):
        opt.zero_grad()
        out = net(X[train])  # [mean, log_var]
        pred = Normal(out[:, 0], (0.5 * out[:, 1]).exp())
        if censored_at is not None:
            # A reading of 200 only says "at least 200": a point mass 1 - F(200) there.
            pred = censor(pred, high=censored_at)
        nll(pred, y_seen[train] / scale).backward()
        opt.step()
    with torch.no_grad():
        return net(X[test])[:, 0] * scale


naive = train_head()  # treats 200 as the true value
aware = train_head(censored_at=limit / scale)

fig, ax = plt.subplots(figsize=(5, 4.2))
ax.plot([0, 350], [0, 350], "k:", lw=1)
ax.axvline(limit, c="0.7", lw=1)
ax.scatter(y[test], naive, s=12, label="Gaussian NLL on clipped values")
ax.scatter(y[test], aware, s=12, marker="s", label="censored Gaussian NLL")
ax.set(
    xlabel="true disease progression (test)",
    ylabel="predicted mean",
    title=f"{int(censored.sum())} of {len(y)} labels censored at {int(limit)}",
)
ax.legend(fontsize=8)
```

![Targets cut off at a limit](../assets/gallery/censored-targets.png)

## What to look at

- The plain Gaussian NLL flattens out near 200: it learned the instrument's limit, not the disease.
- The censored likelihood keeps predicting above the limit, because it knows those labels only say "at least 200".

**Used here:** [`censor`][torchregress.distributions.censor], [`nll`][torchregress.metrics.nll], [censored losses](../losses/censored.md).
