---
icon: lucide/git-fork
---

# Targets with several modes

When one input leads to two outcomes, the mean falls between them, where no data are; a mixture density network keeps both.

**Data.** Synthetic, so that the right answer is known: two noisy branches.

```python
import matplotlib.pyplot as plt
import torch

from torchregress.losses import GaussianNLLLoss, MixtureDensityLoss

torch.manual_seed(0)
x = 2 * torch.rand(2000, 1) - 1
branch = 2 * torch.randint(0, 2, (2000, 1)) - 1
y = branch * (0.6 + 0.4 * x) + 0.1 * torch.randn(2000, 1)


def fit(loss_fn, n_outputs):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, n_outputs),
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(600):
        opt.zero_grad()
        loss_fn(net(x), y).backward()
        opt.step()
    return lambda x_new: loss_fn.distribution(net(x_new).detach())


mixture_loss = MixtureDensityLoss(n_components=2)
grid, values = torch.linspace(-1, 1, 200)[:, None], torch.linspace(-1.6, 1.6, 200)
two_modes = fit(mixture_loss, mixture_loss.n_outputs)(grid)
density = two_modes.log_prob(values[:, None, None].expand(200, 200, 1)).exp()  # [value, x]
one_mode = fit(GaussianNLLLoss(), 2)(grid)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.scatter(x[:400], y[:400], s=4, c="0.6", label="data")
ax.contour(grid[:, 0], values, density.reshape(200, 200), levels=[0.2, 0.6, 1.0, 1.4], colors="C0", linewidths=0.8)
ax.plot([], [], c="C0", label="mixture of two Gaussians")
ax.plot(grid, one_mode.mean, c="C2", label="mean of a Gaussian head")
ax.set(xlabel="x", ylabel="y")
ax.legend(loc="upper left", fontsize=8)
```

![Contours of a two-component mixture over two-branch data, and the mean of a Gaussian head](../assets/gallery/mixture-density.png)

- The mean of the Gaussian head runs through the empty middle.
- The contours of the mixture follow both branches. Compare such models by their likelihood, not by their mean.

**Used here:** [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss], [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [mixture likelihood](../math/likelihood.md).
