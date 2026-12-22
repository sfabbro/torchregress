---
icon: lucide/arrow-up-to-line
---

# Targets cut off at a limit

An instrument that stops at 200 records 200 for every larger value; taking those readings as exact biases the fit near the limit.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. Every target above 200 is recorded as 200.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.distributions import censor, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import nll

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
limit = 200.0
reading = y.clamp(max=limit)  # 200 now means "at least 200"
units, head = AffineTransform(150.0, 75.0), GaussianNLLLoss()


def fit(high):
    """Fit the readings; those at ``high`` say only that the value is not lower."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(100):
        opt.zero_grad()
        pred = propagate(units, head.distribution(net(X[:340])))
        nll(censor(pred, high=high), reading[:340]).backward()
        opt.step()
    return units(net(X[340:]).detach()[:, 0])


fig, ax = plt.subplots(figsize=(5, 4.2))
ax.plot([40, 340], [40, 340], "k:", lw=1)
ax.axvline(limit, c="0.7", lw=1)
ax.scatter(y[340:], fit(high=torch.inf), s=12, c="C2", label="readings taken as exact")
ax.scatter(y[340:], fit(high=limit), s=12, marker="s", label="200 means at least 200")
ax.set(xlabel="true disease progression", ylabel="predicted mean")
ax.legend(fontsize=8)
```

![Predicted mean against the true value, with and without the limit in the likelihood](../assets/gallery/censored-targets.png)

- Taken as exact, the readings teach the network the limit of the instrument: it puts 2 patients above 200, when 32 are.
- With `censor`, a reading of 200 only says "at least 200": the predictions go on beyond the limit, for 23 patients.

**Used here:** [`censor`][torchregress.distributions.censor], [`nll`][torchregress.metrics.nll], [special targets](../guide/special-targets.md).
