---
icon: lucide/git-fork
---

# Targets with several modes

When the same input can lead to two different outcomes, the conditional mean falls between them; a mixture density network keeps both.

**Data.** Synthetic, on purpose: two branches of noisy data, so the right answer is known. (No small real data set has a clean two-mode target.)

```python
import matplotlib.pyplot as plt
import torch

from torchregress.losses import GaussianNLLLoss, MixtureDensityLoss

# synthetic: two branches, so the mean of y given x lies where no data is
g = torch.Generator().manual_seed(0)
x = torch.rand(2000, 1, generator=g) * 2 - 1
branch = torch.randint(0, 2, (2000, 1), generator=g) * 2 - 1
y = branch * (0.6 + 0.4 * x) + 0.1 * torch.randn(2000, 1, generator=g)


def train(out_dim, loss_fn):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, out_dim),
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(1500):
        opt.zero_grad()
        loss_fn(net(x), y).backward()
        opt.step()
    return net


mdn_loss = MixtureDensityLoss(n_components=2, n_features=1)
mdn = train(2 + 2 * 2 * 1, mdn_loss)  # 2 weights, 2 means, 2 stds
gauss = train(2, GaussianNLLLoss())

grid = torch.linspace(-1, 1, 200)[:, None]
ys = torch.linspace(-1.6, 1.6, 200)
with torch.no_grad():
    params = mdn(grid)
    density = torch.stack(
        [mdn_loss.log_prob(params, v.expand(200, 1)).exp() for v in ys]
    )  # [y, x]
    g_out = gauss(grid)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.scatter(x[:400], y[:400], s=4, c="0.6", label="data")
ax.contour(grid[:, 0], ys, density, levels=6, colors="C0", linewidths=0.8)
ax.plot(grid, g_out[:, 0], c="C2", label="Gaussian head mean")
ax.plot([], [], c="C0", label="mixture density")
ax.set(xlabel="x", ylabel="y")
ax.legend(loc="upper left", fontsize=8)
```

![Targets with several modes](../assets/gallery/mixture-density.png)

## What to look at

- The Gaussian head's mean runs through the empty middle, where no data point lies.
- The mixture's contours follow both branches. Its log-likelihood, not its mean, is what to compare.

**Used here:** [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss], [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [mixture likelihood](../math/likelihood.md).
