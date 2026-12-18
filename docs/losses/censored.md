# Censored Regression Losses

> ← [Ordinal Losses](ordinal.md) | [Poisson & Tweedie](poisson_tweedie.md) →

Censored regression handles data where the true target value is only **partially observed**.  The model knows that the true value exceeds (or falls below) a threshold, but not the exact value.

---

## When Does Censoring Arise?

!!! example "Common scenarios"

    - **Survival analysis** — time-to-event is right-censored when a subject is still alive at study end
    - **Sensor saturation** — detector readings clamped at hardware limits
    - **Detection limits** — flux below sensitivity → only an upper bound is known
    - **Administrative** — study ends before all events are observed

---

## Censoring any predictive

[`censor`][torchregress.distributions.censor] turns any univariate predictive with a CDF into the distribution of the recorded value: values below `low` are reported at `low` and values above `high` at `high`, so the bounds carry point masses $F(\text{low})$ and $1 - F(\text{high})$. Its log density is the censored log-likelihood (Tobin 1958):

$$\log p(y_i) = \begin{cases}
\log F(y_i) & y_i = \text{low}_i \;\text{(left-censored: only } y^* \le y_i \text{ is known)} \\[4pt]
\log f(y_i) & \text{low}_i < y_i < \text{high}_i \;\text{(observed)} \\[4pt]
\log\big(1 - F(y_i)\big) & y_i = \text{high}_i \;\text{(right-censored: only } y^* \ge y_i \text{ is known)}
\end{cases}$$

A detection limit (an upper limit on a flux) is a left-censored row: `low = y = limit`. A saturated reading or a subject still alive at the end of a study is right-censored: `high = y`. Rows without a bound get `-inf` or `inf`. The tails use log-CDFs, so the gradient survives far beyond the bound for Normal, Student-t and Laplace predictives.

```python
import math

import torch
from torch.distributions import Normal

from torchregress.distributions import censor, truncate
from torchregress.metrics import nll

mean, std = torch.randn(64), torch.rand(64) + 0.5          # a model's Gaussian head
y = torch.rand(64) * 5.0
codes = torch.randint(-1, 2, (64,))                       # 0 observed, 1 right, -1 left
inf = torch.full_like(y, math.inf)
pred = censor(
    Normal(mean, std),
    low=torch.where(codes == -1, y, -inf),
    high=torch.where(codes == 1, y, inf),
)
loss = nll(pred, y)
```

An interval-censored row (only $a \le y^* \le b$ is known) scores the mass of the interval, which [`truncate`][torchregress.distributions.truncate] computes from whichever tail keeps the precision:

```python
a, b = y - 0.5, y + 0.5
interval_nll = -truncate(Normal(mean, std), low=a, high=b).log_mass   # [64]
```

The same calls work for any family with a CDF (Student-t, Laplace, mixtures, flows), and `censor` composes with the other operators: `censor(convolve(pred, Normal(0.0, sigma)), low=limit)` is a noisy measurement with an upper limit.

---

## Mathematical Background

### Accelerated Failure Time (AFT)

The AFT model assumes the log of survival time is linear:

$$\log T = \mu(x) + \sigma \cdot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1)$$

The loss is the negative log-likelihood under this log-normal model, with censoring handled through $\Phi$.

---

## Available Losses

### CensoredQuantileLoss

Quantile regression adapted for censored data — provides non-parametric intervals without assuming Gaussian noise. See [CensoredQuantileLoss API](../api/losses-distributional.md).

```python
from torchregress.losses import CensoredQuantileLoss

loss_fn = CensoredQuantileLoss(quantile=0.5)
loss = loss_fn(y_pred, target, censoring=censoring)
```

### AFTLoss

Log-normal Accelerated Failure Time model for survival analysis. See [AFTLoss API](../api/losses-distributional.md).

```python
from torchregress.losses import AFTLoss

loss_fn = AFTLoss()
# y_pred: (loc, log_scale) for log-normal AFT (log_scale = log σ, not log variance)
# censoring: 0 = observed, +1 = right-censored, -1 = left-censored
# (not sklearn's event_indicator where 1 = event)
loss = loss_fn((loc, log_scale), survival_time, censoring=censoring)
```

---

## Complete Example: Survival Analysis

```python
import torch
import torch.nn as nn
from torch.distributions import Normal

from torchregress.distributions import censor
from torchregress.metrics import nll

# Simulate survival data with right censoring
torch.manual_seed(42)
n = 500
x = torch.randn(n, 5)
true_time = torch.exp(x @ torch.randn(5, 1) + 0.5 * torch.randn(n, 1))

# 30% of subjects are right-censored (study ended before event)
censor_time = torch.rand(n, 1) * true_time.median() * 3
observed_time = torch.min(true_time, censor_time)
right_censored = censor_time < true_time  # the event had not happened yet

# Model predicts (mean, log_variance)
class SurvivalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.mean_head = nn.Linear(32, 1)
        self.logvar_head = nn.Linear(32, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.mean_head(h), self.logvar_head(h)

model = SurvivalModel()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
high = torch.where(right_censored, observed_time, torch.inf)  # censored at the last visit

for epoch in range(200):
    mean, logvar = model(x)
    pred = censor(Normal(mean, (0.5 * logvar).exp()), high=high)
    loss = nll(pred, observed_time)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

---

## Limitations

1. **Censoring indicator convention**: `CensoredQuantileLoss` and `AFTLoss` use `0` = observed, `+1` = right-censored, `-1` = left-censored. This is the **opposite** of survival analysis conventions where `1` = event observed. Double-check your indicator encoding before training. `censor` takes the bounds themselves.
2. **Family assumption**: a censored likelihood is only as good as the family it censors. For heavy-tailed or multimodal survival times, censor a Student-t or a mixture, or use `CensoredQuantileLoss` (distribution-free) or log-normal AFT models (`AFTLoss`).
3. **Boundary sensitivity**: When a large fraction of targets are censored near the same threshold, the CDF term $\Phi((\mu - y)/\sigma)$ dominates the loss and can pull $\mu$ toward the boundary. Monitor prediction distributions for boundary artefacts.
4. **No built-in non-informative censoring test**: The loss assumes censoring is non-informative (independent of the true target value given $X$). If censoring depends on the unobserved target (informative censoring), estimates will be biased. Validate this assumption on your data before deploying.

## Practical Tips

!!! tip "Creating the censoring indicator"
    Use `0` for fully observed, `+1` for right-censored, `-1` for left-censored. For survival analysis, `censoring = (event_not_observed).long()`.

!!! tip "Combining with conformal prediction"
    Wrap censored quantile predictions with [CQR](../methods/conformal/predictors.md) for **coverage-guaranteed** survival intervals.

---

## Next steps

- [Censored metrics](../metrics/censored.md) — concordance index, Brier score, observed MAE
- [Conformal + Censored](../methods/conformal/index.md) — wrap censored quantile predictions with CQR for coverage-guaranteed survival intervals
- [Censored comparison](../examples/censored-targets.md) — benchmark Gaussian vs quantile vs AFT
- [Ordinal losses](ordinal.md) — ordered discrete targets (another type of partial observation)

---

## References

| # | Reference |
|:-:|:----------|
| 1 | J. Tobin. ["Estimation of Relationships for Limited Dependent Variables."](https://www.jstor.org/stable/1907382) *Econometrica*, 26(1):24–36, **1958**. |
| 2 | D.R. Cox. ["Regression Models and Life-Tables."](https://www.jstor.org/stable/2985181) *JRSS B*, 34(2):187–220, **1972**. |
| 3 | J.L. Buckley, I.R. James. ["Linear Regression with Censored Data."](https://www.jstor.org/stable/2335161) *Biometrika*, 66(3):429–436, **1979**. |
