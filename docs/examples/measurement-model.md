---
icon: lucide/telescope
---

# See through noise and limits

The labels of an instrument carry its errors and stop at its detection limit; two operators put both into the likelihood, and the network learns what lies behind.

**Data.** Synthetic, so that the right answer is known: a curve with a scatter of 0.15. Every reading has an error bar and a detection limit of its own, and 18% are only known to be below their limit.

```python
import matplotlib.pyplot as plt
import torch
from torch.distributions import Normal

from torchregress.distributions import censor, convolve, interval
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import nll


def curve(x):
    return torch.tanh(2 * x) + 0.5 * x


torch.manual_seed(0)
x = 4 * torch.rand(2000, 1) - 2
target = curve(x) + 0.15 * torch.randn(2000, 1)  # what we want to predict
error = 0.1 + 0.6 * torch.rand(2000, 1)          # the error bar of each reading
limit = 2 * error - 2.4                          # and its detection limit
reading = torch.maximum(target + error * torch.randn(2000, 1), limit)
head = GaussianNLLLoss()


def fit(instrument):
    """Fit the readings; ``instrument``: prediction of the target -> of the reading."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(500):
        opt.zero_grad()
        nll(instrument(head.distribution(net(x))), reading).backward()
        opt.step()
    return lambda x_new: head.distribution(net(x_new).detach())


grid = torch.linspace(-2, 2, 200)[:, None]
fits = {
    "readings taken as exact": fit(lambda pred: pred)(grid),
    "errors and limits in the likelihood": fit(
        lambda pred: censor(convolve(pred, Normal(0.0, error)), low=limit)
    )(grid),
}

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
seen = (reading > limit)[:, 0]
for ax, (title, pred), color in zip(axes, fits.items(), ["C2", "C0"]):
    ax.scatter(x[seen], reading[seen], s=3, c="0.7", label="readings")
    ax.scatter(x[~seen], reading[~seen], s=6, c="0.55", marker="v", lw=0, label="limits")
    low, high = interval(pred, alpha=0.1)
    ax.fill_between(grid[:, 0], low[:, 0], high[:, 0], color=color, alpha=0.3, lw=0)
    ax.plot(grid, pred.mean, c=color, label="predicted target, 90%")
    for z in (-1.645, 0, 1.645):
        ax.plot(grid, curve(grid) + 0.15 * z, "k:", lw=1)  # the truth
    ax.set(title=f"{title}: spread {pred.stddev.mean():.2f}", xlabel="x")
axes[0].legend(fontsize=8)
```

![Two fits of the same noisy readings with limits; dotted, the true curve and its 90% band](../assets/gallery/measurement-model.png)

- Taken as exact, the readings give a spread of 0.41, nearly three times that of the target, and the limits pull up the left end.
- `convolve` adds the known error to the prediction, and `censor` scores a limit by the probability of anything below it. The network finds the curve and a spread of 0.14.
- The instrument is in the likelihood, not in the network. Leave the operators out to predict the target; use others to predict what another instrument would read.

**Used here:** [`convolve`][torchregress.distributions.convolve], [`censor`][torchregress.distributions.censor], [`nll`][torchregress.metrics.nll], [compose predictions](../guide/compose.md), [noise in the data](../guide/noise.md).
