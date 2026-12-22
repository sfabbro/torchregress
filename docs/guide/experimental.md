---
icon: lucide/flask-round
---

# Experimental methods

Methods with a published idea and a tested implementation, but little evidence yet on real data. They
live in `torchregress.experimental`, one module each, and their names can change in any release.

| Module | For |
|:--|:--|
| [`drift`](../api/experimental.md#experimentaldrift) | Coverage when the relation itself drifts, by an amount that you declare or measure between groups |
| [`latent`](../api/experimental.md#experimentallatent) | Several noisy, biased and incomplete sources of labels for one true label |
| [`semi_supervised`](../api/experimental.md#experimentalsemi_supervised) | Few labels and many inputs: a teacher, a student, and doubly robust pseudo-labels |
| [`ppi_selection`](../api/experimental.md#experimentalppi_selection) | Prediction-powered inference when the chance to be labelled depends on the label |
| [`imbalanced`](../api/experimental.md#experimentalimbalanced) | ConR, a contrastive loss for rare targets |
| [`multisource`](../api/experimental.md#experimentalmultisource) | Smooth offsets between surveys or instruments |
| [`wifi`](../api/experimental.md#experimentalwifi) | Error bars of a learned density ratio, from an ensemble |
| [`multiple_testing`](../api/experimental.md#experimentalmultiple_testing) | Many hypotheses at once: false discovery rates |

## Intervals for a relation that drifts

No unlabelled data can show that `p(y | x)` changed. What can be kept is the coverage under a
declared amount of change, measured here between groups of the old data:

```python
import torch
from torchregress.experimental.drift import (
    DriftBudget,
    DriftRobustConformal,
    check_budget,
    worst_subgroup_budget,
)

torch.manual_seed(0)
site = torch.randint(0, 5, (10_000,))                     # five sites, some noisier
noise = 1 + 0.15 * site
scores = (noise * torch.randn(10_000)).abs()              # absolute errors on old rows
new_scores = (1.6 * torch.randn(1000)).abs()              # a sixth site, as bad as the worst

budget = worst_subgroup_budget(scores, site, "kl", alpha=0.1).budget
for name, declared in {"plain": DriftBudget.none(), "drift": budget}.items():
    cp = DriftRobustConformal(alpha=0.1, budget=declared).fit(scores)
    lower, upper = cp.interval(torch.zeros(1000))
    covered = new_scores <= upper
    print(name, upper[0], covered.float().mean(), check_budget(covered[:100], alpha=0.1).rejected)
```

`check_budget` tests the claim with a few labels from the new site. `DriftRobustConformal` also takes
weights, when the inputs move as well.

## Several sources for one label

Each source reports the same true label with its own noise, offset and gaps. One of them is the
anchor, without an offset. The likelihood averages over the true label, and learns the offsets, the
extra scatter and the wrong labels together with the network:

```python
import math
from torchregress.experimental.latent import (
    GaussianMeasurement,
    LatentLabelNLL,
    OutlierMixtureMeasurement,
)

x = 4 * torch.rand(2000, 1) - 2
y = torch.sin(1.5 * x[:, 0]) + 0.25 * torch.randn(2000)
nan = torch.tensor(math.nan)
precise = torch.where(torch.rand(2000) < 0.2, y + 0.05 * torch.randn(2000), nan)
precise = torch.where(torch.rand(2000) < 0.05, 6 * torch.rand(2000) - 3, precise)  # wrong labels
cheap = y + 0.4 + 0.3 * torch.randn(2000)                 # for every row, with an offset

labels = {"precise": precise, "cheap": cheap}
errors = {"precise": torch.full((2000,), 0.05), "cheap": torch.full((2000,), 0.3)}
loss_fn = LatentLabelNLL(
    {
        "precise": OutlierMixtureMeasurement(
            GaussianMeasurement(1, learn_bias=False), low=-3.0, high=3.0
        ),
        "cheap": GaussianMeasurement(1),
    }
)
net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, 2))
opt = torch.optim.Adam([*net.parameters(), *loss_fn.parameters()], lr=1e-2)
for _ in range(200):
    out = net(x)
    mean, std = out[:, 0], torch.nn.functional.softplus(out[:, 1]) + 1e-3
    nodes = loss_fn.adaptive_nodes(mean, std, labels, noise_std=errors, order=8)
    opt.zero_grad()
    loss_fn(nodes, labels, noise_std=errors).backward()
    opt.step()

print((mean - torch.sin(1.5 * x[:, 0])).square().mean().sqrt())  # against the true curve
print(loss_fn.measurement["cheap"].bias)                  # the offset was 0.4
```

API: [experimental](../api/experimental.md).
