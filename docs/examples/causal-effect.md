---
icon: lucide/split
---

# Estimate the effect of a treatment

When sicker patients are treated more often, the difference of the two means has even the wrong sign; a doubly robust estimate corrects it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. The treatment is simulated: it lowers the progression by 25, and patients at high risk receive it more often.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, LogisticRegression

from torchregress.inference import doubly_robust_scores

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
treated_often = torch.sigmoid(0.6 * X[:, [2, 8]].sum(1))  # by body-mass index and serum
effect = -25.0

torch.manual_seed(0)
naive, robust, error = [], [], []
for _ in range(20):  # 20 random assignments of the treatment
    t = torch.bernoulli(treated_often)
    outcome = y[:, 0] + effect * t
    naive.append(outcome[t == 1].mean() - outcome[t == 0].mean())
    scores = doubly_robust_scores(
        outcome, t, X, outcome_model=LinearRegression(), propensity_model=LogisticRegression()
    )["scores"]
    gain = scores[:, 1] - scores[:, 0]  # one per patient; their mean is the effect
    robust.append(gain.mean())
    error.append(1.96 * gain.std() / len(gain) ** 0.5)

fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.axhline(effect, c="k", ls=":", label="true effect")
ax.scatter(range(20), naive, marker="x", c="C2", label="difference of means")
ax.errorbar(range(20), robust, yerr=error, fmt="o", ms=4, capsize=2, label="doubly robust, 95% interval")
ax.set(xlabel="random assignment", ylabel="estimated effect", xticks=range(0, 20, 5))
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
```

![Estimated effect in 20 random assignments, from the difference of means and doubly robust](../assets/gallery/causal-effect.png)

- The difference of means is positive in every assignment: it measures who was treated.
- The doubly robust estimates scatter around the true effect, and all 20 intervals contain it.

**Used here:** [`doubly_robust_scores`][torchregress.inference.doubly_robust_scores], [averages and effects](../guide/inference.md#effects), [definitions](../math/inference.md#effects).
