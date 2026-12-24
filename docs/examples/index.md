---
icon: lucide/images
---

# Examples

Figures with the code that draws them, most of them on real data. Each runs as it is in a
few seconds on a laptop: open one, copy the code, change the data.

<!-- generated below: tools/render_figures.py -->

<div class="grid cards tr-gallery" markdown>

-   [![Predict a mean and a spread](../assets/gallery/gaussian-head.png)](gaussian-head.md)

    :lucide-waves: **[Predict a mean and a spread](gaussian-head.md)**

    A point prediction says nothing about how far off it may be; a Gaussian head predicts the spread too.

-   [![Intervals with guaranteed coverage](../assets/gallery/split-conformal.png)](split-conformal.md)

    :lucide-brackets: **[Intervals with guaranteed coverage](split-conformal.md)**

    The intervals of a model cover what they claim only if the model is right; split conformal fixes the coverage with 100 held-out rows.

-   [![Conformalized quantile regression](../assets/gallery/conformalized-quantiles.png)](conformalized-quantiles.md)

    :lucide-chart-no-axes-column: **[Conformalized quantile regression](conformalized-quantiles.md)**

    Quantile regression gives intervals whose width follows the data, but no guarantee; CQR moves both ends by one calibrated amount.

-   [![Read a PIT histogram](../assets/gallery/pit-diagnostics.png)](pit-diagnostics.md)

    :lucide-chart-column: **[Read a PIT histogram](pit-diagnostics.md)**

    The PIT value of a target is the predicted probability of a lower one; over calibrated predictions these values are uniform.

-   [![Recalibrate an over-confident model](../assets/gallery/recalibration.png)](recalibration.md)

    :lucide-gauge: **[Recalibrate an over-confident model](recalibration.md)**

    A spread measured on the training rows is too small, because the network has seen them; 100 held-out rows repair it.

-   [![Know when the model is guessing](../assets/gallery/deep-ensemble.png)](deep-ensemble.md)

    :lucide-layers: **[Know when the model is guessing](deep-ensemble.md)**

    A single network is as sure of itself far from its training data as near it; the members of an ensemble disagree there.

-   [![Compare models with proper scores](../assets/gallery/compare-models.png)](compare-models.md)

    :lucide-trophy: **[Compare models with proper scores](compare-models.md)**

    Points with a constant spread, a Gaussian head, quantiles and an ensemble all predict distributions, so the same scores rank them.

-   [![Losses that resist bad labels](../assets/gallery/robust-losses.png)](robust-losses.md)

    :lucide-shield: **[Losses that resist bad labels](robust-losses.md)**

    A few grossly wrong labels drag a squared-error fit away; robust losses bound their influence.

-   [![Targets with several modes](../assets/gallery/mixture-density.png)](mixture-density.md)

    :lucide-git-fork: **[Targets with several modes](mixture-density.md)**

    When one input leads to two outcomes, the mean falls between them, where no data are; a mixture density network keeps both.

-   [![Targets cut off at a limit](../assets/gallery/censored-targets.png)](censored-targets.md)

    :lucide-arrow-up-to-line: **[Targets cut off at a limit](censored-targets.md)**

    An instrument that stops at 200 records 200 for every larger value; taking those readings as exact biases the fit near the limit.

-   [![See through noise and limits](../assets/gallery/measurement-model.png)](measurement-model.md)

    :lucide-telescope: **[See through noise and limits](measurement-model.md)**

    The labels of an instrument carry its errors and stop at its detection limit; two operators put both into the likelihood, and the network learns what lies behind.

-   [![Predict several targets together](../assets/gallery/joint-targets.png)](joint-targets.md)

    :lucide-scatter-chart: **[Predict several targets together](joint-targets.md)**

    Two targets that move together need one region, not two intervals; a Gaussian head with a covariance learns the link between them.

-   [![Intervals for patients of another kind](../assets/gallery/covariate-shift.png)](covariate-shift.md)

    :lucide-move-right: **[Intervals for patients of another kind](covariate-shift.md)**

    When the new patients differ from those used for calibration, conformal intervals lose their coverage; weights restore most of it.

-   [![Intervals that follow a time series](../assets/gallery/time-series.png)](time-series.md)

    :lucide-activity: **[Intervals that follow a time series](time-series.md)**

    The rows that calibrated an interval stop standing for the new ones when the world changes; one line per new label keeps the coverage.

-   [![Leave the hardest cases to a person](../assets/gallery/selective-prediction.png)](selective-prediction.md)

    :lucide-filter: **[Leave the hardest cases to a person](selective-prediction.md)**

    If a model may pass some patients on to a doctor, it should pass on the ones it is least sure about.

-   [![Estimate a mean from few labels](../assets/gallery/prediction-powered-mean.png)](prediction-powered-mean.md)

    :lucide-sigma: **[Estimate a mean from few labels](prediction-powered-mean.md)**

    With a few labelled patients and predictions for many, the confidence interval of the mean gets narrower without a bias.

-   [![Estimate the effect of a treatment](../assets/gallery/causal-effect.png)](causal-effect.md)

    :lucide-split: **[Estimate the effect of a treatment](causal-effect.md)**

    When sicker patients are treated more often, the difference of the two means has even the wrong sign; a doubly robust estimate corrects it.

</div>
