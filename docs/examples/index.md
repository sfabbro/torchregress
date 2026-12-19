---
icon: lucide/images
---

# Examples

Fifteen short examples, each on real data where the method allows: the problem in
one sentence, the code, the figure it draws and what to look at. Every block runs
as it is in a few seconds on a laptop CPU (the docs tests run them all). Open
one, copy the code, change the data.

Longer scripts, including method comparisons with JSON summaries, are in the
[`examples/` folder](https://github.com/astroai/torchregress/tree/main/examples)
of the repository.

<!-- generated below: tools/render_gallery.py -->

<div class="grid cards tr-gallery" markdown>

-   [![Predict a mean and a spread](../assets/gallery/gaussian-head.png)](gaussian-head.md)

    :lucide-waves: **[Predict a mean and a spread](gaussian-head.md)**

    A point prediction says nothing about how far off it may be; a Gaussian head predicts the spread too.

-   [![Intervals with guaranteed coverage](../assets/gallery/split-conformal.png)](split-conformal.md)

    :lucide-brackets: **[Intervals with guaranteed coverage](split-conformal.md)**

    Model-based intervals cover what they claim only if the model is right; split conformal fixes the coverage with 100 held-out rows.

-   [![Conformalized quantile regression](../assets/gallery/conformalized-quantiles.png)](conformalized-quantiles.md)

    :lucide-chart-no-axes-column: **[Conformalized quantile regression](conformalized-quantiles.md)**

    Quantile regression gives intervals whose width follows the data, but their coverage is not guaranteed; CQR adjusts both ends by one calibrated margin.

-   [![Read a PIT histogram](../assets/gallery/pit-diagnostics.png)](pit-diagnostics.md)

    :lucide-chart-column: **[Read a PIT histogram](pit-diagnostics.md)**

    The probability integral transform of a calibrated forecast is uniform; its histogram shows at a glance whether the spread is too small or too large.

-   [![Recalibrate an over-confident model](../assets/gallery/recalibration.png)](recalibration.md)

    :lucide-gauge: **[Recalibrate an over-confident model](recalibration.md)**

    A network trained too long predicts spreads that are too small; a monotone remap of its CDF, fitted on the PIT values of held-out rows, restores the coverage.

-   [![Know when the model is guessing](../assets/gallery/deep-ensemble.png)](deep-ensemble.md)

    :lucide-layers: **[Know when the model is guessing](deep-ensemble.md)**

    A single network is as confident far from its training data as near it; the disagreement between ensemble members grows there.

-   [![Compare models with proper scores](../assets/gallery/compare-models.png)](compare-models.md)

    :lucide-trophy: **[Compare models with proper scores](compare-models.md)**

    Point, Gaussian, quantile and ensemble models all become torch distributions, so the same proper scores rank them.

-   [![Losses that resist bad labels](../assets/gallery/robust-losses.png)](robust-losses.md)

    :lucide-shield: **[Losses that resist bad labels](robust-losses.md)**

    A few grossly wrong training labels can drag a squared-error fit away; robust losses bound their influence.

-   [![Targets with several modes](../assets/gallery/mixture-density.png)](mixture-density.md)

    :lucide-git-fork: **[Targets with several modes](mixture-density.md)**

    When the same input can lead to two different outcomes, the conditional mean falls between them; a mixture density network keeps both.

-   [![Targets cut off at a limit](../assets/gallery/censored-targets.png)](censored-targets.md)

    :lucide-arrow-up-to-line: **[Targets cut off at a limit](censored-targets.md)**

    An instrument that reads at most 200 records 200 for every larger value; treating those readings as exact biases every fit near the limit.

-   [![Predict several targets together](../assets/gallery/joint-targets.png)](joint-targets.md)

    :lucide-scatter-chart: **[Predict several targets together](joint-targets.md)**

    Two targets that move together need a joint region; a full-covariance Gaussian head learns their correlation.

-   [![Intervals under covariate shift](../assets/gallery/covariate-shift.png)](covariate-shift.md)

    :lucide-move-right: **[Intervals under covariate shift](covariate-shift.md)**

    When test patients differ from the calibration patients, plain conformal intervals lose their coverage; weighting the calibration rows by a density ratio restores most of it.

-   [![Abstain on the hardest cases](../assets/gallery/selective-prediction.png)](selective-prediction.md)

    :lucide-filter: **[Abstain on the hardest cases](selective-prediction.md)**

    If the model may defer some patients to a human, it should defer the ones it is least sure about.

-   [![Estimate a mean with few labels](../assets/gallery/prediction-powered-mean.png)](prediction-powered-mean.md)

    :lucide-sigma: **[Estimate a mean with few labels](prediction-powered-mean.md)**

    With only a few labelled patients, predictions on the unlabelled ones shrink the confidence interval of a population mean, without biasing it.

-   [![Estimate a treatment effect](../assets/gallery/causal-effect.png)](causal-effect.md)

    :lucide-split: **[Estimate a treatment effect](causal-effect.md)**

    When sicker patients are treated more often, comparing treated and untreated means gets even the sign wrong; a doubly robust estimator corrects for it.

</div>
