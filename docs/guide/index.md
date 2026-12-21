---
icon: lucide/map
---

# Guide

One page per task. Each starts with the code, then says when to use it and
links to the math and the API entry. To pick a task, see
[Choose a method](../getting-started/choose.md).

<div class="grid cards" markdown>

-   :lucide-blocks:{ .lg .middle } **Compose predictions**

    ---

    [Known label errors, upper limits, constraints, ensembles, post-hoc chains
    and tables](compose.md), as one runnable page.

-   :lucide-waves:{ .lg .middle } **Predictive distributions**

    ---

    [Gaussian](../losses/gaussian.md), [CRPS-trained Gaussian](../losses/faithful_gaussian.md),
    [skewed and heavy-tailed families](../losses/families.md),
    [mixtures](../losses/mdn.md), [flows](../losses/nflows.md).

-   :lucide-crosshair:{ .lg .middle } **Quantiles and robust fits**

    ---

    [Quantiles and expectiles](../losses/quantile_expectile.md),
    [outlier-resistant losses](../losses/robust.md),
    [IRLS refits](../methods/algorithms/irls.md),
    [target transforms](../losses/transforms.md).

-   :lucide-brackets:{ .lg .middle } **Intervals and calibration**

    ---

    [Conformal prediction](../methods/conformal/index.md),
    [post-training calibration](../methods/calibration.md),
    [output constraints](../methods/constraints.md).

-   :lucide-layers:{ .lg .middle } **Uncertainty and ensembles**

    ---

    [Aleatoric and epistemic](uncertainty-decomposition.md),
    [deep ensembles, SWAG, Laplace, MC dropout](../methods/ensemble/index.md).

-   :lucide-scatter-chart:{ .lg .middle } **Several targets**

    ---

    [Multi-target regression](multi-target-regression.md),
    [joint predictive distributions and regions](joint-regression.md).

-   :lucide-shapes:{ .lg .middle } **Special targets**

    ---

    [Ordinal](../losses/ordinal.md), [censored](../losses/censored.md),
    [counts](../losses/poisson_tweedie.md).

-   :lucide-triangle-alert:{ .lg .middle } **Data problems**

    ---

    [Imbalanced targets](../losses/imbalanced.md),
    [noisy labels](../losses/noisy_labels.md),
    [errors in the inputs](../losses/eiv.md).

-   :lucide-radar:{ .lg .middle } **Shift and test time**

    ---

    [Bayesian linear head](../methods/test-time/bayesian-linear-regression.md),
    [optimal transport conformal](../methods/test-time/ot-shift-conformal.md).

-   :lucide-sigma:{ .lg .middle } **Inference**

    ---

    [Prediction-powered inference](../methods/inference.md),
    [causal effects](../methods/causal.md),
    [likelihood ratios and Neyman sets](../methods/likelihood_inference.md).

-   :lucide-wrench:{ .lg .middle } **Practice**

    ---

    [Diagnostic plots](../methods/visualization.md),
    [best practices](best-practices.md), [debugging](debugging.md),
    [performance](performance.md), [your own loss](../losses/base.md).

</div>

## Three ways to use the library

| Style | Looks like | Use it when |
|:--|:--|:--|
| PyTorch modules | `loss = GaussianNLLLoss()(net(x), y)` | you own the training loop |
| Post-hoc objects | `cp = SplitConformal().fit(pred_cal, y_cal)`, then `interval(cp(pred))` | you already have a trained model |
| Estimators | `ConformalRegressor(model).fit(X_cal, y_cal)`, `JointRegressor().fit(X, y)` | you want arrays in, predictions out |

Losses take `(prediction, target, mask=None, weights=None)`; metrics take
`(prediction, truth)`. Masks and weights work the same everywhere
([N1](../math/index.md#eq-reduction)).
