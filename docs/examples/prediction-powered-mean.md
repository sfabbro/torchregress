---
icon: lucide/sigma
---

# Estimate a mean with few labels

With only a few labelled patients, predictions on the unlabelled ones shrink the confidence interval of a population mean, without biasing it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) that ships with scikit-learn: 442 patients, 10 inputs, disease progression one year later. A model trained on 150 patients predicts the other 292; only n of those get their label.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.inference import ppi_mean_ci
from torchregress.losses import WeightedMSELoss
from torchregress.models import TabularMLP, fit_tabular

X, y = load_diabetes(return_X_y=True)
y = torch.tensor(y, dtype=torch.float32)

torch.manual_seed(0)
fit = fit_tabular(
    TabularMLP(10, 1), WeightedMSELoss(), X[:150], y[:150], epochs=200
)
pred = fit.predict(X[150:])[:, 0]  # predictions for the other 292 patients
y_rest = y[150:]
truth = float(y_rest.mean())  # the mean we want to estimate

sizes = [15, 30, 60, 120]
ppi_w, classic_w = [], []
for n in sizes:
    pw, cw = [], []
    for rep in range(100):  # only n of the 292 patients get a label
        perm = torch.randperm(
            len(y_rest), generator=torch.Generator().manual_seed(rep)
        )
        lab, unl = perm[:n], perm[n:]
        res = ppi_mean_ci(y_rest[lab], pred[lab], pred[unl])
        pw.append(float(res["ci_upper"] - res["ci_lower"]))
        cw.append(2 * 1.96 * float(y_rest[lab].std() / n**0.5))
    ppi_w.append(sum(pw) / len(pw))
    classic_w.append(sum(cw) / len(cw))

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(sizes, classic_w, "o-", label="labels only")
ax.plot(sizes, ppi_w, "s-", label="prediction-powered")
ax.set(
    xscale="log",
    xlabel="labelled patients",
    ylabel="width of 95% CI for the mean",
)
ax.set_xticks(sizes, [str(s) for s in sizes])
ax.minorticks_off()
ax.legend()
```

![Estimate a mean with few labels](../assets/gallery/prediction-powered-mean.png)

## What to look at

- For the same number of labels the prediction-powered interval is much narrower; with 15 labels it is about 40% narrower.
- The gain shrinks as labels become plentiful or the predictions get worse; the interval stays valid either way.

**Used here:** [`ppi_mean_ci`][torchregress.inference.ppi_mean_ci], [inference guide](../methods/inference.md).
