---
icon: lucide/activity
---

# Intervals that follow a time series

The rows that calibrated an interval stop standing for the new ones when the world changes; one line per new label keeps the coverage.

**Data.** The [carbon dioxide in the air of Mauna Loa](https://www.statsmodels.org/stable/datasets/generated/co2.html), from statsmodels: one value a week from 1958 to 2001. The prediction for a week is the value a year earlier plus the mean rise per year in the first five years.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch

from torchregress.conformal import SplitConformal
from torchregress.distributions import interval

series = sm.datasets.co2.load_pandas().data["co2"].interpolate()
co2 = torch.tensor(series.to_numpy())
last_year, y, week = co2[:-52], co2[52:], series.index[52:]
pred = last_year + (y - last_year)[:260].mean()

cal = slice(260, 520)  # the next five years
cp = SplitConformal(alpha=0.1).fit(pred[cal], y[cal])
fixed = interval(cp(pred))

low, high = pred.clone(), pred.clone()
for t in range(520, len(y)):
    now = slice(t, t + 1)
    low[now], high[now] = interval(cp(pred[now]))  # predict the week first,
    cp.update(pred[now], y[now])  # then learn from it

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
week, y, pred = week[520:], y[520:], pred[520:]
bands = {
    "fixed": ("C2", [b[520:] for b in fixed]),
    "with update": ("C0", [low[520:], high[520:]]),
}
axes[0].plot(week, y - pred, c="0.6", lw=0.8)
axes[0].set_ylabel("CO$_2$ minus prediction [ppm]")
for name, (color, (a, b)) in bands.items():
    for edge in (a, b):
        axes[0].plot(week, edge - pred, c=color, lw=1.2)
    inside = ((a <= y) & (y <= b)).double()
    mean = inside.unfold(0, 156, 1).mean(-1)  # of three years
    axes[1].plot(week[155:], mean, c=color, label=f"{name}: {inside.mean():.0%} of all weeks")
axes[1].axhline(0.9, c="k", ls=":", lw=1)
axes[1].set(ylabel="weeks inside, last 3 years", ylim=(0.2, 1.05))
axes[1].legend(loc="lower left")
```

![Errors of the prediction with fixed and updated 90% intervals, and the share of weeks inside](../assets/gallery/time-series.png)

- After the 1960s carbon dioxide rises up to twice as fast, so the prediction is too low, and the fixed 90% intervals hold 73% of the weeks.
- `update` moves the threshold after each week: up when the value was outside, a little down when it was inside. The share outside then returns to 10%, whatever the series does.
- It widens the intervals and leaves the prediction alone. To correct that too, put a [`BayesianLinearHead`](../guide/shift.md#the-relation-drifts) before it.

**Used here:** [`SplitConformal.update`][torchregress.conformal.SplitConformal.update], [`interval`][torchregress.distributions.interval], [the bound that it keeps](../math/conformal.md#streams), [data that change](../guide/shift.md).
