---
icon: lucide/split
---

# Estimate a treatment effect

When sicker patients are treated more often, comparing treated and untreated means gets even the sign wrong; a doubly robust estimator corrects for it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. The treatment is simulated: patients with a higher body-mass index and serum level are more likely to receive it, and it lowers progression by 25.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, LogisticRegression

from torchregress.causal import dr_ate

X, y = load_diabetes(return_X_y=True)
x = torch.tensor(X, dtype=torch.float32)
y0 = torch.tensor(y, dtype=torch.float32)
risk = 12 * (x[:, 2] + x[:, 8])  # sicker patients are treated more often
true_effect = -25.0  # a treatment that lowers progression by 25

naive, dr, lo, hi = [], [], [], []
for rep in range(20):
    g = torch.Generator().manual_seed(rep)
    t = torch.bernoulli(torch.sigmoid(risk), generator=g)
    y_obs = y0 + true_effect * t  # real outcomes plus a known effect
    naive.append(float(y_obs[t == 1].mean() - y_obs[t == 0].mean()))
    res = dr_ate(
        x,
        t,
        y_obs,
        outcome_model=LinearRegression,
        propensity_model=LogisticRegression,
        seed=rep,
    )
    dr.append(res["estimate"])
    lo.append(res["ci_lower"])
    hi.append(res["ci_upper"])

fig, ax = plt.subplots(figsize=(7.5, 3.6))
reps = torch.arange(20)
ax.axhline(true_effect, c="k", ls=":", label="true effect")
ax.scatter(reps, naive, marker="x", c="C2", label="difference of means")
ax.errorbar(
    reps,
    dr,
    yerr=[
        torch.tensor(dr) - torch.tensor(lo),
        torch.tensor(hi) - torch.tensor(dr),
    ],
    fmt="o",
    ms=4,
    capsize=2,
    c="C1",
    label="doubly robust, 95% CI",
)
ax.set(xlabel="simulated treatment assignment", ylabel="estimated effect")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
```

![Estimate a treatment effect](../assets/gallery/causal-effect.png)

## What to look at

- The difference of means is positive in every run: it mostly measures who got treated.
- The doubly robust estimates scatter around the true effect, and their 95% intervals cover it in most runs.

**Used here:** [`dr_ate`][torchregress.causal.dr_ate], [causal guide](../methods/causal.md).
