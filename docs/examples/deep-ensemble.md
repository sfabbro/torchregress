---
icon: lucide/layers
---

# Know when the model is guessing

A single network is as confident far from its training data as near it; the disagreement between ensemble members grows there.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. One input (body-mass index); the model is trained only on patients below 0.03.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.losses import GaussianNLLLoss

X, y = load_diabetes(return_X_y=True)
bmi = torch.tensor(X[:, 2:3], dtype=torch.float32)  # one input: body-mass index
y = torch.tensor(y, dtype=torch.float32)
seen = bmi[:, 0] < 0.03  # train on the lower-BMI patients only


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


grid = torch.linspace(-0.1, 0.18, 200)[:, None]
members = []
for seed in range(5):  # five members, each from its own random start
    net, ym, ys = train(bmi[seen], y[seen], 2, GaussianNLLLoss(), seed=seed)
    out = net(grid)  # [n, 2] = [mean, log_var], standardised units
    members.append(torch.stack([ym + ys * out[:, 0], ys**2 * out[:, 1].exp()]))
mu, var = torch.stack(members).unbind(1)  # each [M, n], target units
mean = mu.mean(0)
aleatoric = var.mean(0)  # noise the members agree on
epistemic = mu.var(0, unbiased=False)  # disagreement between members

g = grid[:, 0]
fig, ax = plt.subplots(figsize=(7, 3.6))
total = (aleatoric + epistemic).sqrt()
ax.fill_between(
    g,
    mean - 2 * total,
    mean + 2 * total,
    alpha=0.2,
    lw=0,
    label="± 2 total std",
)
ax.fill_between(
    g,
    mean - 2 * epistemic.sqrt(),
    mean + 2 * epistemic.sqrt(),
    alpha=0.5,
    lw=0,
    label="± 2 epistemic std",
)
ax.plot(g, mu.T, c="C1", lw=0.8, alpha=0.7)
ax.scatter(bmi[seen, 0], y[seen], s=6, c="k", label="training patients")
ax.scatter(bmi[~seen, 0], y[~seen], s=6, c="0.6", label="held-out patients")
ax.set(xlabel="body-mass index (scaled)", ylabel="disease progression")
ax.legend(loc="upper left", fontsize=8)
```

![Know when the model is guessing](../assets/gallery/deep-ensemble.png)

## What to look at

- Inside the training range the members agree and the epistemic band is thin: the spread is almost all noise (aleatoric).
- Beyond it the members fan out, so the epistemic band widens even though no new data told it to.

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [uncertainty decomposition](../math/uncertainty.md#eq-ensemble-decomposition).
