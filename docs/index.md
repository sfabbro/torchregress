---
hide:
  - navigation
  - toc
---

<div class="tr-hero" markdown>
<div class="tr-hero__fan"></div>
<div class="tr-hero__inner" markdown>
<p class="tr-hero__headline">Regression that says how sure it is</p>
<p class="tr-hero__lede">torchregress is a PyTorch library of losses, metrics and methods for
predictive distributions, intervals with guaranteed coverage, and robust fits.</p>
<div class="tr-hero__actions" markdown>
[:lucide-rocket: Quick start](getting-started/quickstart.md){ .tr-btn .tr-btn--primary }
[:lucide-chef-hat: Cookbook](cookbook.md){ .tr-btn .tr-btn--ghost }
[:lucide-download: Install](getting-started/installation.md){ .tr-btn .tr-btn--ghost }
[:lucide-book-open: API](api/index.md){ .tr-btn .tr-btn--ghost }
</div>
<div class="tr-hero__code" markdown>

```bash
pip install torchregress
```

</div>
</div>
</div>

<div class="tr-below" markdown>

# torchregress

## What it does

<div class="grid cards" markdown>

-   :lucide-waves:{ .lg .middle } **Predictive distributions**

    ---

    Train a network to output a Gaussian, a Student-t, a mixture or a flow,
    and score it with the negative log-likelihood or the CRPS.

    [:octicons-arrow-right-24: Distributions](losses/gaussian.md)

-   :lucide-brackets:{ .lg .middle } **Intervals you can trust**

    ---

    Wrap any trained model in split conformal, CQR or Mondrian conformal
    prediction: 90% intervals cover 90% of new points.

    [:octicons-arrow-right-24: Conformal](methods/conformal/index.md)

-   :lucide-shield:{ .lg .middle } **Robust to bad data**

    ---

    Outlier-resistant losses, noisy and censored labels, imbalanced
    targets, errors in the inputs.

    [:octicons-arrow-right-24: Robust losses](losses/robust.md)

-   :lucide-scatter-chart:{ .lg .middle } **Several targets at once**

    ---

    Joint predictive distributions over several outputs, with dependence,
    joint regions and calibration checks.

    [:octicons-arrow-right-24: Several targets](guide/multi-target-regression.md)

</div>

## At a glance

=== "Train a distribution"

    ```python
    import torch
    from torchregress.losses import GaussianNLLLoss

    net = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2))
    loss_fn = GaussianNLLLoss()               # the head outputs [mean, log_var]

    x, y = torch.randn(256, 8), torch.randn(256, 1)
    loss = loss_fn(net(x), y)                 # a proper scoring rule
    loss.backward()
    ```

=== "Wrap it in conformal"

    ```python
    import torch
    from torchregress.conformal import SplitConformal
    from torchregress.distributions import interval

    y_cal, pred_cal = torch.randn(500), torch.randn(500)   # any model's predictions
    cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal)    # 90% intervals
    lower, upper = interval(cp(torch.randn(100)))
    ```

=== "Score it"

    ```python
    import torch
    from torchregress.metrics import interval_score, rmse

    y, y_pred = torch.randn(100), torch.randn(100)
    lower, upper = y_pred - 1.64, y_pred + 1.64
    print(rmse(y_pred, y), interval_score((lower, upper), y, alpha=0.1))
    ```

## Why torchregress

| You need | In plain PyTorch | With torchregress |
|:--|:--|:--|
| A predictive distribution | `nn.GaussianNLLLoss`, Gaussian only | Gaussian, Student-t, skewed and count families, mixtures, flows; masks and weights on every loss |
| Coverage you can state | write split conformal by hand | `SplitConformal`, `CQR`, Mondrian, jackknife+, weighted conformal under shift |
| Outliers in the labels | `nn.HuberLoss` | Huber, Cauchy, Tukey, Barron's adaptive loss, IRLS refits |
| Honest evaluation | MSE | CRPS, energy and variogram scores, PIT, interval score, calibration error, each checked against reference implementations |
| Several targets | independent heads | full and low-rank covariance, copulas, joint conformal regions |

Every loss is an `nn.Module` and every metric a function on tensors, so they
drop into your own training loop. Results against MAPIE, LightGBM, TabPFN and
other libraries are on the [Benchmarks](benchmarks/index.md) pages.

## Where to go next

<div class="grid cards" markdown>

-   :lucide-rocket:{ .lg .middle } **[Quick start](getting-started/quickstart.md)**

    ---

    Train a model, get 90% intervals and check their coverage, in 30 lines.

-   :lucide-compass:{ .lg .middle } **[Choose a method](getting-started/choose.md)**

    ---

    One table from your problem to the loss or method to start with.

-   :lucide-chef-hat:{ .lg .middle } **[Cookbook](cookbook.md)**

    ---

    Common tasks as short recipes, next to the scikit-learn, MAPIE or
    torchmetrics code that does the same job.

-   :lucide-sigma:{ .lg .middle } **[Math](math/index.md)**

    ---

    Notation, definitions and the properties each loss and score relies on.

</div>

</div>
