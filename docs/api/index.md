---
icon: lucide/book-open
---

# API reference

One entry per public object: signature, what it computes, the arguments and an example. Signatures come from the code. The math behind each family is in the [Math](../math/index.md) section.

```python
import torchregress as tr
```

The top level holds the subpackages below and the names most workflows start with, so `tr.fit_tabular` is `tr.models.fit_tabular`: [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss], [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss], [`crps`][torchregress.metrics.crps], [`coverage`][torchregress.metrics.coverage], [`interval_score`][torchregress.metrics.interval_score], [`rmse`][torchregress.metrics.rmse], [`SplitConformal`][torchregress.conformal.SplitConformal], [`CQR`][torchregress.conformal.CQR], [`ConformalRegressor`][torchregress.estimators.ConformalRegressor], [`CalibratedRegressor`][torchregress.estimators.CalibratedRegressor], [`TabularMLP`][torchregress.models.TabularMLP], [`fit_tabular`][torchregress.models.fit_tabular], [`fit_tabular_ensemble`][torchregress.models.fit_tabular_ensemble].

<div class="grid cards" markdown>

-   :lucide-waves:{ .lg .middle } **[Losses: distributional](losses-distributional.md)**

    ---

    Negative log-likelihoods and proper scores for predictive distributions. <small>80 names</small>

-   :lucide-crosshair:{ .lg .middle } **[Losses: point, robust, quantile](losses-point.md)**

    ---

    Point, outlier-resistant, quantile and expectile losses. <small>21 names</small>

-   :lucide-shapes:{ .lg .middle } **[Losses: special targets](losses-targets.md)**

    ---

    Censored, ordinal and count targets. <small>18 names</small>

-   :lucide-triangle-alert:{ .lg .middle } **[Losses: data problems](losses-data.md)**

    ---

    Imbalanced targets, noisy or uncertain labels, input measurement error. <small>37 names</small>

-   :lucide-chart-area:{ .lg .middle } **[Distributions](distributions.md)**

    ---

    Predictive distributions that losses and metrics accept (draws, quantiles, histograms, flexible-shape families), operators that compose them, their prediction intervals, and tables that store them. <small>23 names</small>

-   :lucide-ruler:{ .lg .middle } **[Metrics](metrics.md)**

    ---

    Point, interval, distributional, calibration, ensemble and OOD scores. <small>93 names</small>

-   :lucide-brackets:{ .lg .middle } **[Conformal](conformal.md)**

    ---

    Split, CQR, Mondrian, jackknife+ and other conformal predictors. <small>21 names</small>

-   :lucide-scatter-chart:{ .lg .middle } **[Joint (several targets)](joint.md)**

    ---

    Joint predictive distributions over several targets, regions and diagnostics. <small>63 names</small>

-   :lucide-layers:{ .lg .middle } **[Ensembles and Bayesian](ensemble.md)**

    ---

    Deep ensembles, MC dropout, SWAG, Laplace, BNN, combiners and stacking weights. <small>26 names</small>

-   :lucide-gauge:{ .lg .middle } **[Calibration](calibration.md)**

    ---

    Post-hoc recalibration and shift calibration. <small>19 names</small>

-   :lucide-sigma:{ .lg .middle } **[Inference](inference.md)**

    ---

    Prediction-powered inference, estimating equations, likelihood and Neyman sets. <small>48 names</small>

-   :lucide-cog:{ .lg .middle } **[Algorithms](algorithms.md)**

    ---

    IRLS, measurement-error correction, Bayesian heads and robust optimisation. <small>41 names</small>

-   :lucide-radar:{ .lg .middle } **[Test-time adaptation](test_time.md)**

    ---

    Adapting a trained model to shifted test data. <small>35 names</small>

-   :lucide-network:{ .lg .middle } **[Models](models.md)**

    ---

    Tabular MLP, FT-Transformer, flows and flow matching. <small>15 names</small>

-   :lucide-box:{ .lg .middle } **[Estimators](estimators.md)**

    ---

    sklearn-style wrappers that return intervals. <small>3 names</small>

-   :lucide-lock:{ .lg .middle } **[Constraints](constraints.md)**

    ---

    Output heads and projections that respect bounds, sums and monotonicity. <small>9 names</small>

-   :lucide-git-fork:{ .lg .middle } **[Causal](causal.md)**

    ---

    Doubly robust effect estimates and overlap diagnostics. <small>4 names</small>

-   :lucide-package:{ .lg .middle } **[Prediction containers](prediction.md)**

    ---

    Containers that carry predictions between losses, metrics and plots. <small>4 names</small>

-   :lucide-chart-line:{ .lg .middle } **[Visualisation](viz.md)**

    ---

    Diagnostic plots: reliability, PIT, intervals, corner plots. <small>29 names</small>

-   :lucide-wrench:{ .lg .middle } **[Utilities](utils.md)**

    ---

    Target transforms, bases, augmentation and propensity weights. <small>22 names</small>

-   :lucide-scale:{ .lg .middle } **[Comparison helpers](comparison.md)**

    ---

    Helpers used by the example scripts to compare methods. <small>6 names</small>

-   :lucide-flask-conical:{ .lg .middle } **[Experimental](experimental.md)**

    ---

    Research-track subpackages; their API may change in any release. <small>7 names</small>

</div>
