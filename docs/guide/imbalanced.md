---
icon: lucide/scale
---

# Rare targets

Most rows have ordinary targets, and the interesting ones are rare. A fit then pulls the rare ones
towards the crowd: when a measurement is ambiguous, the common value is the better bet.

So first decide what you need. If new data are distributed like the training data, that pull is
right: keep the plain loss. If every target value counts the same however rare it is, weight the
rows or balance the loss:

```python
import torch
from torchregress.losses import BalancedMSELoss, DensityWeights, WeightedMSELoss
from torchregress.metrics import bias

torch.manual_seed(0)
y = -2 * torch.log1p(-0.9933 * torch.rand(5000, 1))     # from 0 to 10, 150 times rarer at the end
x = y + torch.randn_like(y)                             # one measurement with error 1
y_test = 10 * torch.rand(20_000, 1)                     # every value equally common
x_test = y_test + torch.randn_like(y_test)

balance = DensityWeights(strength=1.0).fit(y)           # weights that rise where targets are rare
losses = {
    "plain": WeightedMSELoss(),
    "DensityWeights": lambda pred, y: WeightedMSELoss()(pred, y, weights=balance(y)),
    "BalancedMSELoss": BalancedMSELoss(),
}
for name, loss_fn in losses.items():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(400):
        rows = torch.randint(len(y), (256,))
        opt.zero_grad()
        loss_fn(net(x[rows]), y[rows]).backward()
        opt.step()
    with torch.no_grad():
        pred = net(x_test)
    rare = y_test > 6
    print(f"{name:16s} {bias(pred, y_test, mask=~rare):6.2f} {bias(pred, y_test, mask=rare):6.2f}")
```

| Mean error | Common targets | Targets above 6 |
| --- | --- | --- |
| Plain | −0.37 | −0.83 |
| [`DensityWeights`][torchregress.losses.DensityWeights] | 0.10 | −0.40 |
| [`BalancedMSELoss`][torchregress.losses.BalancedMSELoss] | −0.08 | −0.17 |

`DensityWeights` gives weights for any loss, a likelihood or quantiles included. `strength` goes from
0, no correction, to 1, full. Weights only move a network that cannot fit every row anyway: one that
interpolates its training data hardly feels them.

`BalancedMSELoss` is for point predictions, and finds their error by itself in every batch. It
corrects as if the targets went on beyond both ends. Where they stop, take the mean of the
distribution cut there:

```python
from torch.distributions import Normal
from torchregress.distributions import truncate

sigma = losses["BalancedMSELoss"].noise(net(x[:1000]), y[:1000]).detach()  # 0.94, and 1 is right
balanced = truncate(Normal(pred, sigma), 0.0, 10.0).mean                   # the range of the targets
```

With an error of 2 instead of 1 in this example, that lowers the RMSE from 1.95 to 1.58, the best
possible.

A distribution trained with weights describes the balanced world. For new data with the frequencies
of the training set, [recalibrate it](calibration.md) on rows without weights.

## Better features from the order of the targets

With many inputs, a second loss on the hidden features can help the rare targets borrow from the
common ones: rows with close targets should have close features.

```python
from torchregress.losses import RankNContrastLoss

body = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU())
head = torch.nn.Linear(64, 1)
inputs, targets = torch.randn(128, 16), torch.randn(128, 1)

z = body(inputs)
loss = WeightedMSELoss()(head(z), targets) + 1.0 * RankNContrastLoss()(z, targets)
```

[`RankSimLoss`][torchregress.losses.RankSimLoss] goes in the same place, and compares the ranks of the
similarities with those of the targets. In a review on images it adds a few percent, and
Rank-N-Contrast, used first to train the encoder alone, does best overall
([Puetz et al. 2026](https://doi.org/10.1007/s10462-026-11570-1)). On small tables expect less.

## The worst group

When some group of rows does badly, such as one instrument or one range of the target, train for that
group. `GroupDROLoss` moves the weight to the groups with the largest loss at every step:

```python
from torchregress.losses import GroupDROLoss

group = (torch.rand(5000) < 0.05).long()                # 5% of the rows follow another line
x = torch.randn(5000, 1)
y = torch.where(group[:, None] == 1, -x, x) + 0.1 * torch.randn_like(x)

for name in ("average", "worst group"):
    line = torch.nn.Linear(1, 1)
    dro = GroupDROLoss(n_groups=2, step_size=0.05)
    opt = torch.optim.Adam(line.parameters(), lr=1e-2)
    for _ in range(600):
        opt.zero_grad()
        loss = dro(line(x), y, group=group) if name == "worst group" else WeightedMSELoss()(line(x), y)
        loss.backward()
        opt.step()
    error = (line(x) - y).square().detach()
    print(name, error[group == 0].mean(), error[group == 1].mean())
```

One line cannot fit both groups; the second one splits the error between them. `CVaRLoss(alpha)`
needs no groups: it averages the worst fraction `alpha` of the rows, and therefore also follows
outliers.

Definitions: [Imbalanced targets](../math/special.md#imbalanced-targets). API:
[losses](../api/losses.md).
