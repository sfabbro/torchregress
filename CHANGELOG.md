# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added: compose and store distributions (0.7, first part)

- Every `torch.distributions` family and transform (except the two relaxed Gumbel-softmax
  families) and every torchregress distribution is a pytree node whose leaves are its
  parameters, each with the batch shape in front. So
  `torch.func.vmap`, `torch.export` and `torch.compile(fullgraph=True)` take and return
  distributions (compiled code that builds distributions needs torch's argument checks
  off, `Distribution.set_default_validate_args(False)`, as dynamo does not trace them),
  and `distributions.tree_map(fn, dist)` maps a function over the
  parameters (index rows, stack, cast, move) and returns the same family.
- Five operators in `torchregress.distributions`, each taking and returning a
  `Distribution`: `mixture` (any families, weighted), `convolve` (add independent noise:
  closed forms for Gaussians and Gaussian mixtures, else Gauss-Hermite or Monte Carlo),
  `censor` (mass at the bounds: Tobit and upper-limit likelihoods), `truncate`
  (renormalised to the bounds) and `marginal` (a subset of the event components).
  Losses, metrics and `crps` accept their results; `crps` has closed forms for a censored
  or truncated Normal.
- `to_table(dist, kind)` and `from_table(columns, meta)` store predictions as tensor
  columns plus string metadata (`TRKIND`, `TRVERS`, `TRMETA`) that a FITS header or Parquet
  schema metadata takes as is. Kinds: `params` (exact), `quantiles`, `samples`, `histogram`
  and `mixture`. Reading back runs no pickle.
- `QuantileDistribution` takes per-row levels `[..., Q]`; it and `Histogram` skip their
  value checks with `validate_args=False`, as `vmap` and `torch.export` need.

### Changed (breaking): joint predictives are torch distributions (0.7, second part)

Every `JointPredictive` (each head of `torchregress.joint`, `RatioPosterior` included) is
now a `torch.distributions.Distribution` with batch shape `[n]` and event shape `[d]`, and
every `Marginals` one with batch shape `[n, d]` and event shape `[]`. The losses, metrics
and the five operators take them as they are: `energy_score(dist, y)`, `mixture([a, b])`,
`marginal(dist, [0, 2])`, `to_table(dist, kind="samples")`. Draws come first, as in torch:
`sample((S,))` returns `[S, n, d]`, and everything that takes draws or candidate points
takes them first. `sample(S)` with an int raises a `TypeError`, so old calls fail loudly;
a tensor built by hand in the old `[n, S, d]` layout is only caught by the shape checks
when `S != n`. Moments are properties: closed form where the head has one, otherwise from
512 draws, cached per predictive. Conditional-model protocols stay batch first
(`model.sample(context, n) -> [n, S, d]` behind `ConditionalModelJoint`,
`log_ratio(theta [n, S, d], x)` behind `RatioPosterior`), as do the SBI metrics
(`simulation_based_calibration_ranks`, `tarp_coverage`) and WALDO (`[N, S, D]`).

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `dist.sample(S)` -> `[n, S, d]` | `dist.sample((S,))` -> `[S, n, d]`; `dist.sample()` -> `[n, d]` |
| `dist.log_prob(y [n, S, d])` -> `[n, S]`; the same for `hpd_level`, `to_latent`, `from_latent` | `dist.log_prob(y [S, n, d])` -> `[S, n]` (any leading shape `[*S, n, d]`) |
| `dist.log_prob(y=..., mask=...)` | `dist.log_prob(value=..., mask=...)` |
| `dist.mean()`, `dist.center()`, `dist.covariance()` | `dist.mean`, `dist.center`, `dist.covariance_matrix` (and `dist.variance`, `dist.stddev`) |
| `dist.mean(n_samples=k)`, `dist.covariance(n_samples=k)` | the properties (512 draws), or moments of your own draws `dist.sample((k,))` |
| `SampleJoint(draws [n, S, d])`, `SampleMarginals(draws [n, S, d])` | `SampleJoint(draws [S, n, d])`, `SampleMarginals(draws [S, n, d])` |
| `marginals.cdf(y [n, S, d])`, `icdf`, `log_prob`, `normal_scores` | the same on `[*S, n, d]`; new `marginals.sample((S,))` |
| `region.sample(S, level=l)` -> `[n, S, d]` (also `SLSRegion`) | `region.sample((S,), level=l)` -> `[S, n, d]` |
| `region.contains(y [n, S, d])` -> `[n, S]`; `SLSConformal.contains(x, y [n, S, d])`; `score.score(dist, y [n, S, d])` | candidates first: `[S, n, d]` -> `[S, n]` |
| `prerank_histograms(draws [n, S, d], y)`, `dependence_error(draws [n, S, d], y)` | draws `[S, n, d]`, as `sample` returns them |
| `Empirical(dist.sample(S), sample_dim=1, event_dims=1)` | `Empirical(dist.sample((S,)), event_dims=1)`, or pass `dist` to the metric |
| `plot_corner_plot(draws [n, S, d], row=i)` | `plot_corner_plot(draws [S, n, d], row=i)` |
| `simulation_based_calibration_ranks(post.sample(S), theta)`, `tarp_coverage(...)` | `post.sample((S,)).movedim(0, 1)` |
| `RatioPosterior.mean()`, `.covariance()` | `.mean`, `.covariance_matrix` |

### Added: intervals, stacking weights and proper flags (0.7, third part)

- `distributions.interval(dist, alpha)` returns the central `1 - alpha` prediction
  interval of any univariate predictive distribution, from its `icdf` or by bisection on
  its CDF, per component for an `Independent` one. Distributions that carry a calibrated
  prediction set register their own rule, so the same call returns it. The interval
  metrics use it.
- Quantiles found by bisection carry the gradient of the implicit function theorem, so
  `interval` and the `icdf` of mixtures, `Convolved`, `Censored` and `Truncated` are
  differentiable in the parameters (an interval score can train a mixture head).
- `ensemble.stacking_weights(members, y, score="log" | "crps")` returns the linear-pool
  weights that minimise a held-out log score (by EM) or CRPS (an exact QP, with closed
  forms for Normal members and draws otherwise). Members are a list or one distribution
  with a member axis (`dim=`), such as a `vmap` ensemble; pass `w.log()` to
  `mixture(..., logits=)`.
- Every loss class and score metric has `proper`: `True` when the true predictive
  distribution (or the targeted mean, median, quantile, expectile or interval) minimises
  its expected value, `False` when the optimum is biased (target-density weights,
  smoothed targets, the evidential regulariser), `None` when the loss targets neither
  (robust M-losses, penalties, representation and errors-in-variables objectives). An
  instance reports the value for its own arguments, e.g.
  `BinnedDensityLoss(edges, sigma=0.5).proper` is `False`.
- `Mixture.support` is the components' support when all of them are discrete.

### Changed (breaking): calibrators take and return distributions (0.7, fourth part)

Every post-hoc calibrator is fitted on held-out rows and then called on predictions:
`cal = PITCalibrator().fit(dist_cal, y_cal)`, then `cal(dist)`. Predictions are
`torch.distributions` objects and the calibrators return one, so calls chain as Python,
`pit(scaler(model(x)))`, and the result goes to any loss, metric, operator or
`interval`. Point predictions stay plain tensors. A fitted calibrator remembers its
calibration rows (a 64-bit fingerprint of each row's base prediction and target, plus
optional ids given as `rows=`), and the distributions or tensors it returns carry them,
so that a conformal step downstream can refuse rows that an upstream step was fitted on.
`tree_map` carries them (eighth part); the operators and `to_table` build new
distributions and drop what they carry. No aliases or shims: replace the old calls with
the new ones below.

- `VarianceTemperatureScaler` fits `T` (and the optional floor, power and Student t
  tails) from the mean and variance of any distribution. Called on a distribution it
  returns a `Normal` for a `Normal` input, and otherwise the input family rescaled about
  its mean (location-scale families in their own family, mixtures, `Independent`
  per component, anything else as an affine `TransformedDistribution` with a mean and
  a variance); with `tails="student_t"` a `StudentT`.
- `IsotonicMeanCalibrator` maps a tensor of point predictions to `g(pred)` and shifts a
  distribution so that its mean is `g(mean)`.
- `PITCalibrator` and `BinnedPITCalibrator` return the distribution with CDF
  `R(F(y))` (Kuleshov et al. 2018): `cdf`, `log_prob`, `icdf` (by bisection when the
  input has none), `sample`, and `mean` and `variance` by quadrature of the quantile
  function. `R` is linear between the PIT values of the calibration rows at levels
  `(i + 1/2) / n` (ties share a knot; at most 512 knots), and these distributions
  store as tables.
- `VarianceRestoringCalibrator` maps point predictions only, and raises a `TypeError`
  on a distribution: a calibrated predictive distribution already has the targets'
  marginal as its average over rows.
- `ScaleRecalibrator`, `LatentRecalibrator` and `MarginalRecalibrator` (in
  `torchregress.joint`) follow the same protocol, and `CalibratedRegressor` uses it.
- Affine calibrators refuse discrete distributions, which a rescaling would take off
  their support.
- `Empirical.cdf` and `Empirical.icdf` take values with leading sample axes.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `VarianceTemperatureScaler().fit(mean, var, y, ...)` | `VarianceTemperatureScaler().fit(Normal(mean, var.sqrt()), y, ...)`, or any distribution with a mean and a variance |
| `scaler.transform(var)` | `scaler(dist).variance` (`scaler(dist)` is the calibrated distribution) |
| `scaler.interval(mean, var, level)` | `interval(scaler(dist), alpha=1 - level)` |
| `IsotonicMeanCalibrator().fit(mean, y)`; `iso.transform(mean)` | the same `fit`; `iso(mean)`, or `iso(dist)` for a shifted distribution |
| `PITCalibrator.pit_from_gaussian(mean, std, y)` | `Normal(mean, std).cdf(y)` |
| `PITCalibrator().fit(pit)` | `PITCalibrator().fit(dist, y)` |
| `pit_cal.transform(u)` (recalibrated PIT values) | `pit_cal(dist).cdf(y)` |
| `pit_cal.inverse(probs)` (model levels of calibrated probabilities) | `pit_cal(dist).icdf(probs)`, or `interval(pit_cal(dist), alpha)` |
| `BinnedPITCalibrator().fit(pit, covariates)` | `BinnedPITCalibrator().fit(dist, y, covariates)` |
| `binned.transform(u, covariates)`; `binned.levels(probs)` (model levels per cell) | `binned(dist, covariates).cdf(y)`; `binned(dist, covariates).icdf(probs)` (quantiles per row) |
| `VarianceRestoringCalibrator().transform(pred)` | `VarianceRestoringCalibrator()(pred)` |
| `ScaleRecalibrator().fit(pred, y).transform(pred)` (and `LatentRecalibrator`, `MarginalRecalibrator`) | `ScaleRecalibrator().fit(pred, y)(pred)` |
| error "must be fitted before transform" | "must be fitted before use" |

### Changed (breaking): conformal predictors take and return distributions (0.7, fifth part)

The interval conformal predictors follow the calibrators' protocol: fit on held-out
rows, then call on predictions, `cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal)`
and `cp(pred)`. A call returns a distribution whose central `1 - alpha` interval is the
conformal set, row by row: the input distribution mapped by the increasing affine map
that sends its own central interval onto the set (location-scale families stay in their
family, vector targets are mapped per component). `interval(cp(pred))` is the set; it
uses the calibrated `alpha` by default, and at other levels carries no guarantee. This
covers `SplitConformal`, `CQR`, `UACQR`, `LocalConformal`, `LocalConformalMAD`,
`DensityConformal`, `MonteCarloConformal`, `MultiTargetConformal`, `EnsembleBatchCP`,
`PrevalenceAdjustedCP` and `DistributionalConformal`.

- Predictions are distributions with one row per batch element, or tensors. A tensor of
  point predictions stands for the point plus the calibration residuals with a random
  sign (smoothed, at most 512 knots per target component), so a point model gets a
  distribution with a density and finite moments. CQR's `[n, 2d]` quantile pairs give a
  `QuantileDistribution`, and `MonteCarloConformal`'s draws `[S, n, ...]` an `Empirical`.
- A fit raises when its calibration rows were already used to fit an object upstream: a
  calibrator or conformal step that returned the predictions, or the same `rows=` ids.
- A fit raises when its threshold would be infinite (too few rows for `alpha`, or a
  Mondrian group too small) and names the rows needed. When test weights leave some
  sets of a call unbounded, the call warns and gives those rows infinite bounds (see the
  eleventh part).
- `DistributionalConformal` returns the input distribution's central interval at the
  calibrated PIT levels `(1 - q)/2` and `(1 + q)/2`, mapped the same way. It takes
  continuous distributions with scalar targets.
- `distributions.interval(dist, alpha=None)`: `alpha` defaults to the calibrated level of
  a conformal output, and to `0.1` otherwise.
- The level-set predictors follow in the sixth part. Every predictor keeps `calibrate`
  and `predict_interval` until those are removed later in 0.7.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `cp = SplitConformal(alpha=0.1)`; `cp.calibrate(y_pred_cal, y_cal)` | `cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal)` |
| `lower, upper = cp.predict_interval(y_pred)` | `lower, upper = interval(cp(pred))` |
| `calibrate(..., weights=w)`; `predict_interval(..., test_weights=w_test)` | `fit(..., weights=w)`; `cp(pred, test_weights=w_test)` |
| `calibrate(..., groups=g)`; `predict_interval(..., groups=g_test)` | `fit(..., groups=g)`; `cp(pred, groups=g_test)` |
| `LocalConformal`: `calibrate(y_pred, y, x=x)`; `predict_interval(y_pred, x=x_test)` | `fit(pred, y, x=x)`; `cp(pred, x=x_test)` (and `mad=` for `LocalConformalMAD`) |
| `DensityConformal`: `calibrate(y_pred, y, density=p)` | `fit(pred, y, density=p)`; `cp(pred, density=p_test)` |
| `CQR`: `calibrate(torch.cat([lo, hi], -1), y)` | `fit(torch.cat([lo, hi], -1), y)`, or `fit(dist, y)` with its `alpha/2` and `1 - alpha/2` quantiles |
| `MonteCarloConformal`: `calibrate(draws, y)`; `predict_interval(draws)` | `fit(draws, y)`; `cp(draws)` (an `Empirical`), or the same with a distribution |
| `DistributionalConformal`: `calibrate(...)`; `predict_interval(...)` | `fit(dist, y)`; `interval(cp(dist))` |
| infinite intervals when the calibration rows are too few | `ValueError` from `fit`, naming the rows needed |

### Changed (breaking): level-set conformal predictors take and return distributions (0.7, sixth part)

The level-set predictors take the same protocol, `cp.fit(pred, y)` then `cp(pred)`.
Their sets are not intervals (a union of intervals, a set of bins, an ellipsoid, a joint
region), so a call returns the input distribution, with the same parameters, carrying
its calibrated set. The new `distributions.contains(dist, y, alpha=None)` tests
membership in that set, one answer per row, and `distributions.interval` returns the
smallest interval, or box, that holds it.

- `CTI` takes any distribution with `log_prob` and a batch of rows `[n]`; values outside
  the support are outside every set. For a scalar target, `interval` finds the ends of
  each set on a `grid_size` grid over the input's quantile range and bisects them, so it
  needs no `y_min` and `y_max`. For a vector target (`Independent`, multivariate) the set
  is the joint level set: `contains` works and `interval` raises.
- `R2CConformal` takes a `Histogram` with bins shared by every row, or bin probabilities
  `[n, K]` with `bin_edges`, and returns the histogram.
- `MultivariateScoreConformal` takes a `MultivariateNormal` (any distribution with a
  `covariance_matrix`) or an `Independent` distribution over `d` targets; `interval`
  gives the bounding boxes of its ellipsoids, `mu_j +- sqrt(r Sigma_jj)`.
- `joint.JointConformal` gains `fit(predictive, y)` and a call that returns the
  predictive carrying its regions: `contains` tests joint membership, and `interval`
  gives the bounding boxes of `MahalanobisScore` and `MaxResidualScore` regions.
  `cp.region(predictive)` still returns the `JointRegion`, for volumes and draws.
- `SLSConformal` takes features: `fit(x, y)`, then `cp(x)` returns an `SLSRegion`.
- On any other distribution, `contains` is membership in the closed central
  `1 - alpha` interval, per component: for an interval conformal output at its
  calibrated level, the conformal set.
- `metrics.coverage`, `interval_score` and `interval_width`, their classes and
  `interval_metrics_report` default to `alpha=None`: the calibrated level of a conformal
  output, else `0.1` as before. `coverage` of a distribution is `contains`, so it scores
  a level-set output by its set; `interval_score` and `interval_width` use the smallest
  interval that holds it.
- As for the interval predictors, a fit refuses calibration rows already used upstream
  and rows too few for `alpha`, and a call warns on unbounded sets (`SLSConformal` and
  `JointConformal` raise: their regions need finite thresholds). The message for too
  few rows now says the sets would be unbounded rather than the whole line.
- Not yet on the protocol: `ConformalizedDensity` and `ContrastiveFlowConformal`
  (`CVPlus` follows in the seventh part). Every predictor keeps its 0.6 calls until
  those are removed later in 0.7.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `cti.calibrate(log_p_cal, y_cal)`; `cti.predict_intervals_from_density(density_fn, x, y_min=a, y_max=b)` | `cti = CTI(alpha=0.1).fit(dist_cal, y_cal)`; `contains(cti(dist), y)`, `interval(cti(dist))` |
| `r2c.calibrate(probs_cal, y_cal)`; `r2c.predict_interval(probs)` | `r2c.fit(probs_cal, y_cal)`, or `fit(Histogram(edges, probs_cal), y_cal)`; `interval(r2c(probs))` |
| `msc.calibrate(mu, cov, y)`; `msc.covers(mu, cov, y_new)` | `msc.fit(MultivariateNormal(mu, cov), y)`; `contains(msc(MultivariateNormal(mu_new, cov_new)), y_new)` |
| `JointConformal(score).calibrate(pred, y).region(pred_new).contains(y_new)` | `contains(JointConformal(score).fit(pred, y)(pred_new), y_new)` |
| `sls_cp.calibrate(x_cal, y_cal)`; `sls_cp.contains(x, y)` | `sls_cp.fit(x_cal, y_cal)`; `sls_cp(x).contains(y)` |

### Added: cross-fitted conformal prediction (0.7, seventh part)

`fit(..., cv=K)` on `SplitConformal`, `CQR`, `DistributionalConformal` and
`MonteCarloConformal` cross-fits the post-hoc steps upstream of the prediction (CV+), so
a recalibrator and the conformal predictor can fit on the same rows instead of raising:
`cp = MonteCarloConformal(alpha=0.1).fit(vts(pred_cal), y_cal, cv=5)`, then
`cp(vts(pred))`.

- The fit reads the chain of fitted steps that made its input, refits each step without
  each fold, and scores every row with the copies that did not see it. A call takes the
  CV+ bounds (Barber et al. 2021, eq. 6) over the predictions of the `K` copies; the
  sets of CQR and of normalized scores are nested intervals, for which the same bounds
  hold (Gupta, Kuchibhotla and Ramdas 2022). For `K` folds of equal size coverage is at
  least `1 - 2 alpha` minus a small term (Theorem 4), and usually close to `1 - alpha`:
  with a temperature fitted on the same 300 rows, `K = 5`, it was 0.9008 to 0.9015
  over 100 seeds at `alpha = 0.1`, with the mean width of fitting the two on separate halves.
- `cv=` takes `K` or one integer fold label per row (spatial blocks, say). A step fitted
  on all these rows, alone or with other rows, is refit; a step fitted on none of them
  stays; a step fitted on some of them raises. A call raises when its input went
  through other fitted steps. `cv=` does not combine with `groups=` or `weights=`, and
  the other predictors raise `TypeError` on it.
- Calibrators and conformal predictors keep a reference to the arguments of their last
  fit (no copy), so that `cv=` can refit them. The reference is not pickled, so a saved
  object carries no calibration data, and a loaded one cannot be refit by `cv=`.
- `CVPlus` joins the protocol: `CVPlus(alpha=0.1).fit(oof_pred, y, folds=folds)`, then
  `cp(members)` with the predictions of the `K` models (model `k` held out fold `k`),
  as a list or as one prediction with `dim=`. Distribution members give their
  equal-weight mixture, point predictions their mean with the law of the out-of-fold
  residuals, mapped onto the CV+ interval. `fit` raises when the rows are too few for
  `alpha`, instead of returning infinite bounds.
- `joint.MarginalRecalibrator.fit` raises when its rows already fitted an object
  upstream, as the conformal fits do.
- `estimators.ConformalRegressor` and `CalibratedRegressor` use the new calls. With
  `conformal=True`, `CalibratedRegressor` (and `calibrated_deep_ensemble`) scores
  `|y - mu| / sigma` with the base's own `sigma`: the temperature rescales every `sigma`
  by one factor and cancels, so the split-conformal guarantee is exact. The intervals
  are the same as before; the docs called the guarantee approximate.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `cp = CVPlus(alpha=0.1)`; `cp.calibrate_ensemble(oof, y, fold_indices)` | `cp = CVPlus(alpha=0.1).fit(oof, y, folds=fold_indices)` |
| `lower, upper = cp.predict_interval(members)` with `members [K, m]` | `lower, upper = interval(cp(members, dim=0))`, or `cp([model(x) for model in models])` |
| a recalibrator and a conformal predictor on disjoint halves of the calibration rows | both on all rows: `cp.fit(recal(pred), y, cv=5)` |

### Changed: predictions keep their calibration through `tree_map`, and compile (0.7, eighth part)

`tree_map` carries what a prediction carries: the calibrated level of a conformal
output, the set of a level-set output, and the record of the post-hoc steps that made
it. Rows that are selected, moved, cast or concatenated keep their calibration:
`interval` and `contains` give those rows of the original sets, a conformal fit on
selected rows still refuses rows used upstream, and a `cv=` call takes them.

- The record's base prediction and the per-row arguments of each call (covariates,
  groups, test weights) are mapped with the rows; integer and boolean tensors keep
  their dtype.
- A level that the mapped predictions do not share is dropped. Mixing predictions that
  carry a set with ones that do not raises `TypeError`, as does a function that changes
  the batch shape of an `R2CConformal` output (its bins follow selections and moves),
  or any function of a `JointConformal` output, whose region does not follow: call the
  predictor on the selected predictive instead.
- torch's own pytree functions, the operators and `to_table` build new distributions
  and drop what their inputs carry.

Losses, the distribution operators and the calls of fitted post-hoc objects trace
under `torch.compile(fullgraph=True)`. A test compiles each one (with the `aot_eager`
backend, forward and backward) and compares it with eager mode; it passes on torch 2.14
and 2.16. Fits stay eager. A compiled call returns what an eager one does, with the
carried level, set and record.

- While `torch.compile` traces, checks on tensor values are skipped, as
  `torch.distributions` skips its argument checks (turn those off with
  `Distribution.set_default_validate_args(False)`). Run a batch eagerly first to catch
  invalid inputs.
- Where a value chooses the algorithm, compiled code takes one path: a covariance that
  is not positive definite raises, where eager code projects it
  (`MultivariateGaussianLoss`) or adds jitter (joint predictives); bisections and the
  outward search of a `CTI` interval take a fixed number of steps; Monte Carlo moments
  of joint predictives use the caller's random generators and the default number of
  draws.
- `PoissonGaussianLoss`, the multi-source Gaussian losses and `GaussianCopulaSplineHead`
  do not compile: their algorithms depend on the values of their inputs.

### Changed (breaking): test-time adapters take and return distributions (0.7, ninth part)

The test-time adapters follow the protocol of the other post-hoc objects, with one more
method for streams: `fit(dist, y)` on labelled rows, `adapter(dist)` on predictions, and
`update(dist, x=None, y=None)` as a stream goes by, where `dist` is the model's
prediction for those rows (the adapter's input) and `y`, when given, their labels. An
adapter no longer wraps a model, so it chains like any post-hoc object,
`cp(adapter(model(x)))`. The rows it learns labels from are recorded for the
calibration-row guard; `cv=` downstream cannot refit an adapter that was updated after
its fit.

- `DelayedLabelResidualAdapter` keeps moving averages of the residual and of the
  variance inflation, and returns the prediction shifted by the residual average and
  widened about its mean (location-scale families in their family, point predictions
  shifted). Until labels arrive it returns its input unchanged; an update without labels
  changes nothing.
- `PosteriorLabelShiftAdapter` reweights a `Categorical`, or a `Histogram` whose rows
  share their edges, by target over source prior. `fit(dist, y)` takes the source prior
  from label frequencies (or pass `source_prior=`); `update(dist)` estimates the target
  prior by EM, and `update(dist, y=y)` from the labels; `weights=` weights the rows.
  Until an update its call changes nothing.
- `CausalTTAHarness.evaluate(model, stream_x, stream_y, adapter=None, batch_size=1)`
  scores `adapter(model(x))` batch by batch, then calls `adapter.update(model(x), x=x)`
  and, `delay` batches later, `adapter.update(model(x), x=x, y=y)`. Any post-hoc object
  can be scored (one without `update` as it is), and `adapter=None` scores the model.
  The scores keep their names; `NLL` is the mean negative log density per row of the
  adapted prediction, and is left out when it has no density.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `DelayedLabelResidualAdapter(model, ema_beta=...)` | `DelayedLabelResidualAdapter(ema_beta=...)`, called on `model(x)` |
| `adapter.predict_distribution(x)`; `adapter.predict(x)` | `adapter(model(x))` (a distribution); `adapter(model(x)).mean` |
| `adapter.partial_fit(x, y)` | `adapter.update(model(x), y=y)` |
| `PosteriorLabelShiftAdapter(source_prior=p)` (required) | the same, or `PosteriorLabelShiftAdapter().fit(Categorical(probs=p_src), y_src)` |
| `adapter.estimate(probs, sample_weights=w)` | `adapter.update(Categorical(probs=probs), weights=w)`; the estimate is `adapter.last_estimate` |
| `adapter.transform(probs)` | `adapter(Categorical(probs=probs)).probs` |
| `adapter.transform(probs, target_prior=q)` | `apply_label_shift_correction(probs, source_prior=p, target_prior=q)` |
| `CausalTTAHarness(delay=d, predict_fn=..., update_unlabeled_fn=..., update_labeled_fn=...)` | `CausalTTAHarness(delay=d)`; adapters implement `update` |
| `harness.evaluate(adapter, stream_x, stream_y, batch_size=b)` | `harness.evaluate(model, stream_x, stream_y, adapter=adapter, batch_size=b)` |

### Removed (breaking): special cases of the operators and of torch (0.7, tenth part)

One public name per behaviour: what an operator or a torch recipe already does is gone.

- Label noise is `convolve`: `nll(convolve(pred, noise), y)` fits `pred` to the
  noise-free target for any head. It is exact for Gaussians and for MDN heads with
  Gaussian components (a `StudentTMixture` with `df = inf` stays one), uses
  Gauss-Hermite quadrature for any one-target predictive (a flow over one target, event
  `[1]`, with `Independent(Normal)` noise), and Monte Carlo otherwise (`n_samples=`).
  Grossly wrong labels are a `mixture` with a wide component.
- Censoring is `censor`: `nll(censor(pred, low=limit), y)` scores upper limits and
  `censor(pred, high=y)` right-censored rows; an interval-censored row is
  `-truncate(pred, low=a, high=b).log_mass`.
- Output constraints are torch's: `transform_to(constraints.interval(a, b))`,
  `transform_to(constraints.simplex)`, `SoftplusTransform()` (or
  `transform_to(constraints.positive)`) on the raw output, and
  `torch.nn.utils.parametrizations.spectral_norm` on each linear layer.
  `NonCrossingSort` and the projections stay.
- Mixtures of joint predictives and of per-target Gaussians are `mixture`:
  `mixture([joint_a, joint_b], logits)` returns the joint mixture, and
  `mixture([GaussianMarginals(...), ...], logits)` (logits `[K]` or `[n, d, K]`) the
  per-target mixtures. Marginals of joint predictives are `marginal(joint, dims)`. The
  classes behind them stay as the types these calls return
  (`torchregress.joint.predictive.MixtureJoint`, `ProjectedJoint`, `MaskedMarginalJoint`
  and `torchregress.joint.marginals.MixtureMarginals`) but leave `torchregress.joint`.
- `DensityEnsemble.distribution(x)` returns the ensemble mixture as a torch distribution.
- `KnownCovarianceGaussianNLL` stays: it adds a learned scatter to the known covariance
  with its own numerics. For known noise alone `convolve` gives the same likelihood.
- `torchregress.losses.noise_aware_density` is now `torchregress.losses.binned_density`
  (`BinnedDensityLoss`, `JointBinnedDensityLoss`).

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `metrics.ensemble_mixture(means, variances)` | `mixture(Normal(means, variances.sqrt()), dim=0)` |
| `NoisyTargetGaussianNLL()(y_pred, y, target_variance=v)`; `metrics.noisy_target_gaussian_nll(mean, var, y, v)` | `nll(convolve(Normal(mean, var.sqrt()), Normal(0.0, v.sqrt())), y)` |
| `NoiseAwareDensityLoss(head, sigma=s)(out, y)` | `nll(convolve(head.distribution(out), Independent(Normal(torch.zeros_like(s), s), 1)), y)` with `s` of shape `[n, 1]` |
| `NoiseAwareDensityLoss(..., contamination_fraction=e, contamination_scale=c)` | `nll(mixture([convolve(pred, noise), Independent(StudentT(3.0, torch.zeros_like(y), c), 1)], logits=torch.tensor([1 - e, e]).log()), y)` |
| `NoiseAwareDensityLoss(..., mode="mc", n_samples=k)` | `convolve(pred, noise, n_samples=k)` |
| `as_joint(noise_aware_loss, out)` | `as_joint(head, out)` |
| `CensoredGaussianNLLLoss()((mean, log_var), y, censoring=c)`, `c` = -1 left, 0 observed, 1 right | `nll(censor(Normal(mean, (0.5 * log_var).exp()), low=torch.where(c == -1, y, -inf), high=torch.where(c == 1, y, inf)), y)` |
| `CensoredGaussianNLLLoss()(..., lower_bound=a, upper_bound=b)` | `-truncate(Normal(mean, sd), low=a, high=b).log_mass` |
| `NonNegativeHead()` | `SoftplusTransform()` (or `transform_to(constraints.positive)`) on the raw output |
| `BoundedHead(low, high)` | `transform_to(constraints.interval(low, high))` on the raw output |
| `SimplexHead()` | `transform_to(constraints.simplex)` on the raw output |
| `SpectralNormWrapper(model)` | `torch.nn.utils.parametrizations.spectral_norm(layer)` for each `nn.Linear` |
| `MixtureJoint(members, weights)` | `mixture(members, logits=weights.log())` |
| `MixtureMarginals(weights, means, stds)` | `mixture([GaussianMarginals(means[..., k], stds[..., k]) for k in range(K)], logits=weights.log())` |
| `MaskedMarginalJoint(joint, dims)`, `ProjectedJoint(joint, dims)` | `marginal(joint, dims)` |
| `from torchregress.losses.noise_aware_density import BinnedDensityLoss` | `from torchregress.losses import BinnedDensityLoss` |

### Removed (breaking): the 0.6 conformal calls (0.7, eleventh part)

Every conformal predictor is fitted and called: `cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal)`,
then `interval(cp(pred))` or `contains(cp(pred), y)`. The 0.6 calls are gone.

- `calibrate` and `predict_interval` leave every predictor in `torchregress.conformal`,
  `joint.JointConformal.calibrate` leaves (its `fit` stays), and `ConformalLoss` loses
  both: `loss.predictor` is its conformal predictor, to fit and call. The scikit-learn
  shells keep their calls: `ConformalRegressor.predict_interval`,
  `CalibratedRegressor.predict_interval` and `JointRegressor.calibrate`.
- `ConformalizedDensity` and `ContrastiveFlowConformal` are `CTI`: fit it on the head's
  distribution, `CTI(alpha=0.1).fit(head.distribution(context), y)`. Distributions
  without a mean or a CDF (zuko flows) work, and so does `interval` on an event of one
  element (a flow over one target, event `[1]`): the ends come from a grid over the
  range of draws, refined by bisection, without `y_min` and `y_max`. `CTI` scores all
  calibration rows in one `log_prob` call, where `ConformalizedDensity` streamed them
  (`chunk_size=`); split a very large calibration set into fewer rows rather than chunks.
- The other 0.6 methods go too: `CVPlus.calibrate_ensemble`,
  `CTI.predict_intervals_from_density`, `DistributionalConformal.predict_intervals_from_cdf`,
  `R2CConformal`'s interval on probabilities, `SLSConformal.contains` and
  `predict_interval_from_grid`, `MultivariateScoreConformal.covers` and `region_radius`.
- `fit` takes no `mask=` (`JointConformal.fit` keeps it, for missing targets): index the
  rows instead, `cp.fit(pred[keep], y[keep])`.
- A call whose test weights (or, for `LocalConformal`, kernel weights) leave too little
  calibration mass near some rows no longer raises for the whole batch: it warns, and
  those rows' sets hold every value. `interval` gives them infinite bounds and `contains`
  is `True`; interval predictors leave their distributions as given, and the rest of the
  batch is calibrated as usual. On the covariate-shift example this gives the 0.6
  coverage numbers. `SLSConformal` and `JointConformal` still raise.
- `PrevalenceAdjustedCP`'s fit error names the level its groups actually get,
  `alpha * sqrt(share of rows)`, and the rows that needs (five equal groups need 23 rows
  each at `alpha = 0.1`, not 9). Its comparison example groups calibration and test
  rows alike, by quantiles of the predictions, with as many groups as the rows allow.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `cp.calibrate(pred_cal, y_cal)`; `cp.predict_interval(pred)` | `cp.fit(pred_cal, y_cal)`; `interval(cp(pred))` |
| `cp.calibrate(pred_cal, y_cal, mask=m)` | `cp.fit(pred_cal[m], y_cal[m])` |
| `loss = ConformalLoss(method="cqr")`; `loss.calibrate(pred_cal, y_cal)`; `loss.predict_interval(pred)` | `cp = loss.predictor.fit(pred_cal, y_cal)`; `interval(cp(pred))` |
| `ConformalizedDensity(alpha=0.1).calibrate_log_prob(log_prob_fn, ctx, y)` | `cti = CTI(alpha=0.1).fit(head.distribution(ctx), y)` |
| `ConformalizedDensity.contains(nld_fn, ctx, y)`; `predict_interval(nld_fn, ctx, y_min, y_max)` | `contains(cti(head.distribution(ctx)), y)`; `interval(cti(head.distribution(ctx)))` |
| `ContrastiveFlowConformal(loss, alpha=0.1).calibrate(ctx, y)` | `CTI(alpha=0.1).fit(loss.distribution(ctx), y)` |
| `CVPlus.calibrate_ensemble(oof, y, folds)`; `predict_interval(members)` | `CVPlus().fit(oof, y, folds=folds)`; `interval(cp(members, dim=0))` |
| `msc.covers(mu, cov, y)`; `msc.region_radius` | `contains(msc(MultivariateNormal(mu, cov)), y)`; `msc.threshold_` |
| `sls.contains(x, y)`; `sls.predict_interval_from_grid(x, grid)` | `sls(x).contains(y)`; `sls(x).bounding_box()` |
| `JointConformal(score).calibrate(pred, y)` | `JointConformal(score).fit(pred, y)` |
| `ValueError` from a weighted call with an unbounded set | a `UserWarning`, and infinite bounds for those rows |

### Removed (breaking): `predict_interval` on predictive models (0.7, twelfth part)

A model that predicts a distribution returns it, and `interval` takes its quantiles:
`interval(model.distribution(x), alpha=0.1)`.

- `MCDropoutWrapper`, `FullNetworkLaplace`, `SnapshotEnsemble` and
  `BayesianNeuralNetwork` gain `distribution(x, n_samples=None)`, their forward passes
  as `Empirical` draws, and lose `predict_interval`. The bounds are the same quantiles of
  the same draws.
- `HeteroscedasticBNN.distribution(x, n_samples=None)` is the mixture of the Gaussians
  that its weight draws predict, so its interval holds the aleatoric and epistemic spread
  exactly. Its `predict_interval` took quantiles of one noisy draw per weight draw.
- `EvidentialRegressionLoss.distribution(y_pred)` is the Student-t predictive that the
  NIG prior integrates to (`df = 2 alpha`; its `log_prob` is minus the NLL term of the
  loss). `predict_interval` and `predict_interval_gaussian` go, and `as_joint` uses it.
- `VIRRegressor.distribution(X)` is the Student-t of its plug-in NIG posterior, batch
  `(N, 1)`, and `predict_interval` goes.
- `MixtureDensityLoss.predict_interval` goes: `interval(loss.distribution(out), alpha)`
  gives the same exact marginal quantiles, now with gradients.
- `interval` of a distribution over one axis of targets (a multivariate Normal,
  `Empirical` draws with `event_dims=1`, a `StudentTMixture`, mixtures of these) is the
  interval of each target's marginal, with shape `batch + [d]`; it used to raise. Joint
  predictives still raise: their regions are in `torchregress.joint`.
- `interval` of a mixture of univariate Student-t components (`MixtureSameFamily` over
  torch's `StudentT`, which has no CDF) works, and the marginals of a `StudentTMixture`
  with Gaussian components (`df = inf`) have `Normal` components.
- `mc_forward`, `predict_with_uncertainty`, `predict_with_decomposition`,
  `predict_mean_std` and `sample_predictions` stay.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `model.predict_interval(x, confidence=0.9, n_samples=k)` (MC dropout, Laplace, snapshots, BNN) | `interval(model.distribution(x, n_samples=k), alpha=0.1)` |
| `HeteroscedasticBNN(...).predict_interval(x, confidence=0.9)` | `interval(model.distribution(x), alpha=0.1)`, exact mixture quantiles |
| `EvidentialRegressionLoss().predict_interval(out, confidence=0.9)` | `interval(loss.distribution(out), alpha=0.1)` |
| `EvidentialRegressionLoss().predict_interval_gaussian(out, confidence=0.9)` | `mean, ale, epi = loss.predict_with_uncertainty(out)`; `interval(Normal(mean, (ale + epi).sqrt()), alpha=0.1)` |
| `MixtureDensityLoss(...).predict_interval(out, confidence=0.9)` | `interval(loss.distribution(out), alpha=0.1)` |
| `VIRRegressor(...).predict_interval(X, confidence=0.9)` | `interval(regressor.distribution(X), alpha=0.1)` |
| `interval(MultivariateNormal(...))` raised `TypeError` | per-target marginal intervals |

### Removed (breaking): the duplicate weighted conformal classes (0.7, thirteenth part)

Weighted conformal prediction under covariate shift is one call: the conformal predictor
fitted with `weights=` (density ratios of the calibration rows) and called with
`test_weights=` (those of the new rows). The classes that repeated it go, and the
other fitted objects that still had `calibrate` are fitted with `fit`.

- `WeightedConformalRegressionAdapter` goes. A `DomainClassifierRatioEstimator` (or any
  classifier, with `w = p / (1 - p)`) gives the ratios, and `SplitConformal` the sets;
  for scores normalised by a predicted standard deviation pass
  `normalize_fn=lambda pred, s: s` and `x=std` to `fit` and to the call.
- `SemiConformalCalibrator` goes. Its thresholds on precomputed scores are those of the
  conformal predictor that made the scores, fitted with `weights=`: `CQR` for quantile
  pairs, `SplitConformal` for residuals (a score `s` is the residual of the point
  prediction 0, so `SplitConformal(alpha).fit(torch.zeros(n), s, weights=w)` gives its
  thresholds). Where a test weight needs more mass than the calibration rows hold, its
  threshold was silently infinite; the call now warns, and that row's bounds are
  infinite.
- `WeightedSplitConformalAdapter.calibrate`, `DriftRobustConformal.calibrate` and the
  `NeymanConfidenceSet.calibrate` constructor go: the first two are `fit`, with the same
  arguments, and a Neyman set wraps a fitted `CriticalValueRegressor`.
- The B-CONF-003 and TT-002 audit tests (0.3.0) now check the weighted thresholds and
  the covariate-shift coverage of `SplitConformal`.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `WeightedConformalRegressionAdapter(alpha, classifier).calibrate(pred_cal, y_cal, X_cal, X_tgt)`; `predict_interval(pred, X)` | `est = DomainClassifierRatioEstimator().fit(X_cal, X_tgt)`; `cp = SplitConformal(alpha).fit(pred_cal, y_cal, weights=est.weights_for(X_cal))`; `interval(cp(pred, test_weights=est.weights_for(X)))` |
| `SemiConformalCalibrator().fit(scores, w)`; `calibrate_interval(lo, hi, w_t, alpha)` (CQR scores) | `cqr = CQR(alpha).fit(q_cal, y_cal, weights=w)`; `interval(cqr(q_test, test_weights=w_t))` |
| `SemiConformalCalibrator().fit(s, w).compute_thresholds(w_t, alpha)` | `cp = SplitConformal(alpha).fit(torch.zeros(n), s, weights=w)`; `interval(cp(torch.zeros(m), test_weights=w_t))[1]` |
| `WeightedSplitConformalAdapter(alpha).calibrate(scores, w)` | `WeightedSplitConformalAdapter(alpha).fit(scores, w)` |
| `DriftRobustConformal(alpha, ...).calibrate(scores, w)` | `DriftRobustConformal(alpha, ...).fit(scores, w)` |
| `NeymanConfidenceSet.calibrate(theta, stat, alpha, x=x, **kw)` | `NeymanConfidenceSet(CriticalValueRegressor(alpha, **kw).fit(theta, stat, x))` |

### Changed (breaking): WALDO is fitted and called (0.7, fourteenth part)

`WaldoConformal` takes and returns distributions, like the conformal predictors:
`cp = WaldoConformal(alpha=0.1).fit(pred_cal, y_cal)`, then `contains(cp(pred), y)` and
`interval(cp(pred))`.

- The moments come from the prediction: a `Normal`, `Independent` or
  `MultivariateNormal` gives its own, `Empirical` draws (`[S, n, d]`, `event_dims=1`)
  their sample moments, and a distribution without moments (a flow, a mixture over
  several targets) those of `n_samples` of its draws. `WaldoPosteriorCalibrator`
  (draws) and `WaldoDensityConformal` (a sampler) are therefore `WaldoConformal`, and
  their `chunk_size` goes: a distribution cannot be cut into rows (given draws are
  still read in row chunks).
- `critical_bins=k` goes: it repeated `WaldoCriticalValueRegressor`, which gives the
  same curve as `critical_value_regressor=WaldoCriticalValueRegressor(alpha, n_bins=k,
  min_samples_per_bin=10)` (bins of fewer than 10 rows aside). The regressor and the
  predictor must share one `alpha` (a mismatch raises), and a bin with too few rows
  for `alpha` warns that its critical value is infinite.
- With a constant critical value, `interval` is the exact box of each Wald ellipsoid,
  `mean +- sqrt(q_hat * variance)`, where `predict_interval` searched a grid. With a
  target-dependent one (scalar targets), the grid search starts around each row
  without `y_min` and `y_max`, and bisection refines it; `grid_size` moves to the
  constructor. Vector targets with a target-dependent critical value have no
  interval: `contains` tests their regions, also on grids of candidates.
- `fit` raises when the rows are too few for `alpha` and the critical value is
  constant (every region would hold everything), and refuses rows that a post-hoc
  object upstream of the prediction was fitted on.
- `covariance_type` defaults to `"full"`, the full covariance where the prediction
  has one; a `Normal` or `Independent` prediction gives the diagonal as before.
- `waldo_statistic` uses a Cholesky factor for full covariances, and raises on one
  that is not positive definite, where it returned a statistic clamped at 0.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `WaldoConformal(alpha).calibrate(mean, y, var)` | `WaldoConformal(alpha).fit(Independent(Normal(mean, var.sqrt()), 1), y)` (`Normal` for one target) |
| `WaldoConformal(alpha, covariance_type="full").calibrate(mean, y, cov)` | `WaldoConformal(alpha).fit(MultivariateNormal(mean, cov), y)` |
| `cp.contains(mean, y, cov)` | `contains(cp(MultivariateNormal(mean, cov)), y)` |
| `cp.predict_interval(mean, std, y_min=a, y_max=b, grid_size=g)` | `cp = WaldoConformal(alpha, grid_size=g).fit(...)`; `interval(cp(Normal(mean, std)))` |
| `cp.predict_region(mean, grid, cov)`, `[N, G]` | `contains(cp(pred), grid[:, None].expand(-1, n, -1))`, `[G, n]` |
| `cp.score(mean, y, cov)` | `waldo_statistic(mean, y, cov)` |
| `WaldoPosteriorCalibrator(alpha).calibrate(samples, y)`, samples `[N, S, D]` | `WaldoConformal(alpha).fit(Empirical(samples, sample_dim=1, event_dims=1), y)` |
| `WaldoDensityConformal(alpha, n_samples=k).calibrate(sample_fn, ctx, y)` | `WaldoConformal(alpha, n_samples=k).fit(head.distribution(ctx), y)`, or `Empirical(sample_fn(ctx, k), sample_dim=1, event_dims=1)` |
| `WaldoConformal(alpha, critical_bins=k)` | `WaldoConformal(alpha, critical_value_regressor=WaldoCriticalValueRegressor(alpha, n_bins=k, min_samples_per_bin=10))` |

### Removed (breaking): `PredictiveBatch` (0.7, fifteenth part)

Predictions are torch distributions everywhere, so the container that carried them
between models, adapters and SAGE-Reg goes, with the `torchregress.prediction` module.

- `PredictiveBatch` goes. The `distributions` module holds what it packed: `Normal` for
  a mean and a standard deviation, `QuantileDistribution` for quantiles, `Histogram`
  for bar logits on bin edges, `Empirical` for draws; `to_table` stores any of them.
- `quantiles_to_density_grid`, `bars_to_density_grid`, `samples_to_density_grid` and
  `with_density` go: those families have exact CDFs (and densities, `Empirical`
  aside), so nothing needs a grid. The PRD-001 and PRD-002 audit tests (0.3.0) now
  check `QuantileDistribution`, and I-ENS-003 checks `Histogram`.
- `BayesianLinearHead.predictive_batch` is `distribution(features, include_noise=True)`,
  a `Normal`, and `n_observations_seen` is a property. `HeteroscedasticLaplaceRegressor`
  and `VIDSRegressor` replace `predict_distribution` with `distribution(x, n_samples=None)`,
  the equal-weight mixture of the Gaussians that the posterior draws predict; the
  container held one noisy draw per posterior draw, with the variance split in `extra`.
- `SupportsPredictiveBatch`, `AdaptationBatch` and
  `weighted_split_classification_predictive_batch` go from `test_time`.
- SAGE-Reg views (`experimental.semi_supervised`) are distributions with one scalar
  target per row, and their consensus is `mixture(views)`. `TeacherStudentTrainer`
  takes `predictive_fn`, which returns a distribution, for `predictive_batch_fn`, and
  `build_consensus_predictive_batch` goes. Quantile views are `QuantileDistribution`s,
  whose tails end where the outer segments reach 0 and 1; the grid density continued
  them flat to the edge of its grid, so their mass depended on the grid. A quantile
  student now trains on the expected pinball loss of its quantiles under the
  consensus, and a histogram student on the consensus mass of each bin (from its CDF).
- `ShiftFactoredPredictiveTransport` (`experimental.transport`) follows the test-time
  adapters: `fit(dist, y, x=None, representations=None)` on labelled source rows,
  `update(dist, x=..., representations=..., predictor=...)` on unlabelled target rows
  (EM re-estimates the label prior), and the call maps distributions. A `Normal` stays
  a `Normal` whose moments follow the prior; any other family with a CDF or a density
  comes back as a `Histogram` on the transport's grid. Point predictions raise: pass
  `Normal(point, residual_std)`. The diagnostics that `extra` carried are in
  `transport.diagnostics_`.
- The transport's own conformal step goes: `calibrate_target`, `apply_conformal`,
  `predict(apply_conformal=...)`, the config's `alpha` and
  `gaussian_conformal_uses_native_interval`, and the state's `conformal_method`. A
  conformal predictor fitted on transported calibration rows replaces it (`CQR` for
  the central interval of any family, `CTI` for density level sets), and one fitted on
  the transport's own source rows raises. The TT-005 audit tests (its order statistic)
  go with it; TT-007 checks that the call keeps float64.

| Old (0.6) | New (0.7) |
|-----------|-----------|
| `PredictiveBatch(mean=m, std=s)` | `Normal(m, s)` |
| `PredictiveBatch(quantiles=q, quantile_levels=levels)` | `QuantileDistribution(levels, q)` |
| `PredictiveBatch(bar_logits=l, bin_edges=e)` | `Histogram(e, l.softmax(-1))` |
| `PredictiveBatch(samples=s)`, `s` of shape `[n, S]` | `Empirical(s, sample_dim=1)` |
| `batch.with_density(n_support=k)`, `quantiles_to_density_grid(q, levels)` | `dist.cdf(y)`, `dist.log_prob(y)` |
| `head.predictive_batch(phi)` | `head.distribution(phi)` |
| `head.predictive_batch(phi).extra["epistemic_variance"]` | `head.distribution(phi, include_noise=False).variance` |
| `model.predict_distribution(x)` (Laplace, VIDS) | `model.distribution(x)` |
| `model.predict_distribution(x).extra["epistemic_variance"]` | `model.distribution(x).component_distribution.mean.var(-1, correction=0)` |
| `weighted_split_classification_predictive_batch(adapter, scores)` | `adapter.predict_from_test_scores(scores)` (label sets), `adapter.threshold_` |
| `TeacherStudentTrainer(predictive_batch_fn=f, ...)` | `TeacherStudentTrainer(predictive_fn=f, ...)`, with `f(model, x)` a distribution |
| `build_consensus_predictive_batch(views)` | `mixture(views)` |
| `transport.fit_source(pb, y, source_inputs=x, source_representations=r)` | `transport.fit(dist, y, x=x, representations=r)` |
| `transport.adapt_unlabeled_target(target_predictions=pb, target_inputs=x)` | `transport.update(dist, x=x)(dist, x=x)` |
| `transport.calibrate_target(pb_cal, y_cal)`; `transport.predict(target_predictions=pb)` | `cp = CQR(alpha).fit(transport(dist_cal), y_cal)`; `interval(cp(transport(dist)))` |
| `batch.extra["target_prior"]` | `transport.diagnostics_["target_prior"]` |

### Added: composition recipes (0.7, sixteenth part)

- A Guide page, [Compose predictions](docs/guide/compose.md), builds one model from
  the 0.7 pieces and runs top to bottom in the docs tests: labels with known errors
  and upper limits (`convolve`, `censor`), hard and soft constraints
  (`transform_to`, a penalty on slopes), an ensemble from `torch.func.vmap` and
  `mixture`, a recalibrated conformal chain with `cv=`, and tables in FITS
  (torchfits) and Parquet (pyarrow) through `to_table`. Neither file format is a
  dependency: those blocks run where the package is installed.
- The agent skills in `.dsh/skills` use the 0.7 calls.

### Fixed: conformal coverage (0.7, fifth part)

- `MonteCarloConformal`, and any `normalize_fn` that returns one difficulty per
  component (`[n, 1]`), divided the `[n]` scores by `[n, 1]` difficulties, which
  broadcast to `[n, n]` and inflated the threshold (coverage 0.995 at `alpha=0.1`).
  Difficulties are now averaged over components to one per row.
- `PrevalenceAdjustedCP` without `groups` assigned calibration rows to target bins by
  their targets and test rows by their predictions, which voided the group-wise
  guarantee (coverage 0.845 at `alpha=0.1`). Both are now assigned by their predictions,
  with the bin edges still taken from the calibration targets.

### Fixed (0.7, seventh part)

- The distribution that `PITCalibrator` and `BinnedPITCalibrator` return had infinite
  or NaN moments for a float32 base when a calibration PIT was within float32 rounding
  of 0 or 1: the base quantile was taken at a level that rounded to 0 or 1. It is now
  taken at the float64 level.

### Added

- `BinnedPITCalibrator(nested=True)`: bins of each covariate column are quantiles within
  each cell of the columns before it, so cells hold equal counts when covariates are
  correlated (e.g. a predictive median and width).

### Changed (breaking): losses and metrics take distributions

Losses and probabilistic metrics now take a `torch.distributions.Distribution` as the
prediction; packed head outputs stay as the low-level path of each loss
(`loss.distribution(packed)` shows what they encode). There are no aliases or deprecation
shims: replace the old names with the new ones below.

- New `torchregress.distributions`: `Empirical` (draws), `QuantileDistribution`, `Histogram`
  (binned densities), `SkewNormal`, `SkewT`, `JohnsonSU`, `SinhArcsinh`, `GEV`,
  `AsymmetricLaplace`, `ZeroInflatedPoisson`, `StudentTMixture`, closed-form CRPS
  (`distributions.crps.crps`) and the exact marginal for partially masked rows
  (`distributions.masking.observed_log_prob`).
- New losses `DistributionNLLLoss` and `CRPSLoss` score any distribution.
- Interval metrics on a distribution without `icdf` (e.g. `MixtureSameFamily`) find the
  central interval by bisection on its `cdf`.
- Every distribution loss accepts its distribution type, keeps `(pred, target)` order and
  takes `mask=` and `weights=`. A partially masked row of a joint Gaussian, mixture or
  Student-t mixture is scored by the exact marginal of its observed entries.
- Metrics follow `metric(pred, y_true, *, mask=None, weights=None, reduction="mean")` and
  return tensors (the `as_numpy=` argument is gone); only the `*_report` helpers return
  `dict[str, float]`. Weighted means are `sum(w * score) / sum(w)` over observed rows, as in
  the losses. Distributions without a closed form need `n_samples=`; there is no silent
  sampling fallback.

| Old (0.5) | New (0.6) |
|-----------|-----------|
| `losses.StudentTMixture` | `distributions.StudentTMixture` |
| `MultivariateGaussianLoss()(mean, y, covariance_matrices=cov)` | `MultivariateGaussianLoss()((mean, cov), y)` or `(MultivariateNormal(...), y)` |
| `LowRankGaussianLoss()(mean, y, cov_factor=F, cov_diag=d)` | `LowRankGaussianLoss()((mean, F, d), y)` |
| `ZeroInflatedPoissonNLLLoss()(rate, y, pi_logits=p)` | `ZeroInflatedPoissonNLLLoss()((rate, p), y)` |
| `gaussian_nll(mean, y, var)` | `nll(Normal(mean, var.sqrt()), y)` |
| `crps_gaussian(mean, y, std)` | `crps(Normal(mean, std), y)` |
| `crps_from_samples(samples, y)` | `crps(Empirical(samples), y)` |
| `continuous_ranked_probability_score(quantile_dict, y)` | `crps(QuantileDistribution(levels, values), y)` |
| `crps_from_binned_cdf(...)`, `binned_cdf(...)` | `crps(Histogram(edges, probs), y)` |
| `dss_score(mean, std, y)` | `dawid_sebastiani(Normal(mean, std), y)` |
| `energy_score(samples, y)` | `energy_score(Empirical(samples, event_dims=1), y)` |
| `variogram_score(samples, y)`, `vario_score` | `variogram_score(Empirical(samples, event_dims=1), y)` |
| `pinball_loss(tau, y_pred, y)`, `pinball_metric(quantile_dict, y)` | `pinball(QuantileDistribution(levels, values), y)` |
| `probability_integral_transform(cdf, y, ...)` | `pit(dist, y)` (histograms: `pit_cvm`, `kolmogorov_smirnov_uniform_statistic`) |
| `highest_posterior_density_level(support, density, y)`, `sample_hpd_level`, `model_hpd_level` | `hpd_level(dist, y)` (exact for `Histogram` and Gaussians, else `n_samples=`); models: `ConditionalModelJoint(model, x).hpd_level(y)` |
| `highest_posterior_density_coverage(...)`, `sample_hpd_coverage` | `hpd_coverage(dist, y, credibility=...)` |
| `conditional_density_estimation_loss(support, density, y)` | `conditional_density_estimation_loss(Histogram(edges, probs), y)` |
| `wasserstein_gaussian_p2(m1, s1, m2, s2)`, `WassersteinGaussian` | `wasserstein2(Normal(m1, s1), Normal(m2, s2))` |
| `gaussian_nll_ensemble(means, vars, y)`, `GaussianNLLEnsemble` | `nll(ensemble_mixture(means, vars), y)` (a true mixture, not moment-matched) |
| `interval_score(lower, upper, y, alpha)` | `interval_score((lower, upper), y, alpha=...)` or `interval_score(dist, y, alpha=...)` |
| `prediction_interval_coverage_probability`, `PredictionIntervalCoverageProbability` | `coverage`, `Coverage` |
| `sharpness`, `Sharpness`, `MeanPredictionIntervalWidth` | `interval_width`, `IntervalWidth` |
| `interval_metrics_report({"m": {"lower": l, "upper": u}}, y)` | `interval_metrics_report({"m": (l, u)}, y)`; keys `interval_score`, `coverage`, `interval_width` |
| `distribution_metrics_report(y_true=..., samples=..., ...)` | `distribution_metrics_report(dist, y)` |
| `PinballMetric`, `VarioScore` | `PinballScore`, `VariogramScore` |
| `DawidSebastianiScore().update(mean, var, y)`, `EnergyScore().update(samples, y)` | `.update(dist, y, mask=None, weights=None)`; new `NLLScore` |
| `NormalizedMedianAbsoluteDeviation()`, `nmad(...)` | `MedianAbsoluteDeviation(scale=1.4826)`, `median_absolute_deviation(..., scale=1.4826)` |
| `ensemble_interval_metrics(...)["picp"]`, `EnsembleIntervalMetrics` key `picp` | key `coverage` |
| `regression_metrics_report(..., as_numpy=...)["nmad"]` | `regression_metrics_report(...)["mad"]` (tensors elsewhere: drop `as_numpy`) |

### Changed (breaking): a curated top level

`import torchregress as tr` now exposes the subpackages and 11 names most workflows start
with: `GaussianNLLLoss`, `MultiQuantileLoss`, `WeightedHuberLoss`, `crps`, `coverage`,
`interval_score`, `rmse`, `SplitConformal`, `CQR`, `ConformalRegressor` and
`CalibratedRegressor`. Each is the subpackage's own object (`tr.crps is tr.metrics.crps`),
and everything is imported on first use. The five old top-level names moved:

| Old (0.5) | New (0.6) |
|-----------|-----------|
| `tr.BaseLoss`, `tr.RegressionLoss`, `tr.DistributionLoss` | `tr.losses.BaseLoss`, `tr.losses.RegressionLoss`, `tr.losses.DistributionLoss` |
| `tr.iteratively_reweighted_fit`, `tr.reweight_fixed_predictions` | `tr.algorithms.iteratively_reweighted_fit`, `tr.algorithms.reweight_fixed_predictions` |

### Changed (breaking): no training loop in the library

torchregress ships losses, heads, metrics and post-hoc tools, not a trainer. The tabular
MLP, its preprocessing and its training loop moved to the `trtabular` package of
torchregress-harness, which depends on torchregress; the deep-ensemble recipe built on them
went with them. Train with your own PyTorch loop (the Cookbook and the Examples gallery
show short ones) and hand the trained model to the wrappers below.

| Old (0.5) | New (0.6) |
|-----------|-----------|
| `torchregress.models.TabularMLP`, `PeriodicEmbedding` | `trtabular.TabularMLP`, `trtabular.PeriodicEmbedding` (torchregress-harness) |
| `torchregress.models.TabularPreprocessor` | `trtabular.TabularPreprocessor` |
| `torchregress.models.fit_tabular`, `fit_tabular_ensemble`, `TabularFit`, `TabularEnsembleFit` | `trtabular.fit_tabular`, `trtabular.fit_tabular_ensemble`, `trtabular.TabularFit`, `trtabular.TabularEnsembleFit` |
| `torchregress.estimators.calibrated_deep_ensemble` | `trtabular.calibrated_deep_ensemble` (same signature) |
| `ConformalRegressor(tabular_fit)` (prefit implied) | `ConformalRegressor(model, prefit=True)` for a trained `nn.Module` or any fitted object with `predict` |
| `CalibratedRegressor(tabular_fit)` or `CalibratedRegressor(tabular_ensemble_fit)` | `CalibratedRegressor(module)` for an `nn.Module` with `[mean, log_variance]` outputs in target units, or any object with `predict_dist(X) -> (mean, std)` (a deep ensemble's mixture moments) |

`torchregress.models` keeps `FTTransformer`, `FeatureTokenizer`, the flow and flow-matching
networks and the copula and contrastive density heads, none of which needs a trainer.
`examples/tabular_mlp_tutorial.py` and the Tabular MLP method page are gone;
`examples/calibrated_regressor_comparison.py` and the gallery pages train with plain loops.

### Added

- `VarianceTemperatureScaler.fit(inlier_prob=..., outlier_density=...)`: calibration
  targets with a per-sample probability of being right (e.g. a redshift catalogue's
  confidence) are fitted by the mixture likelihood
  `pi N(y; mu, T var + f) + (1 - pi) q` (EM for `T` alone, Adam with a floor or
  noisy targets), so wrong labels inflate neither `T` nor `f`. Docs:
  `docs/methods/calibration.md`.
- `VarianceTemperatureScaler.fit(fit_power=..., tails=...)` and
  `VarianceTemperatureScaler.interval`: a power law about the median predicted variance,
  `T v0 (var / v0)^(1 + c) + f`, for coverage that drifts with the predicted width, and
  Student t tails with fitted `df` so the 68 % and 95 % intervals can both cover.
  `max_iter` now defaults to 200, or 2000 with either option.
- `losses.AdaptiveQuantileLoss` (AdaQR, Rudenko et al. 2026, arXiv:2610.13909): pinball
  loss with a learned per-input Gaussian smoothing of the target (half the squared energy
  distance plus a scale penalty). Head width `Q + 1`; `point_prediction` and
  `smoothing_scale` helpers.
- `BinnedDensityLoss(sigma=...)` default target width and `BinnedDensityLoss.mean`
  (expected bin centre): with `sigma ≈ 0.75 × bin width` this is the HL-Gauss loss.
- Docs: a **Benchmarks** tab with the external-library comparisons (MAPIE, crepes, TorchCP,
  torch-uncertainty, Lightning-UQ-Box, sbi, TabICL, scikit-learn, statsmodels and others) on
  tabular, image and simulation-based tasks. The pages are generated from the benchmark
  harness parity report, and each one states the run's dates, torchregress version and seeds.
- Docs rework (part 1): new layout with Get started, Cookbook, Guide, Math, Examples,
  Benchmarks, API and Project tabs. A runnable Quick start on a real dataset, a "Choose a
  method" page that replaces six selection pages, "Coming from scikit-learn / MAPIE /
  torchmetrics" pages, and a Cookbook whose recipes sit side by side with the other
  library's code and run in `tests/test_docs_recipes.py`.
- Docs: a **Math** section (notation, likelihood losses, scoring rules, quantiles, robust
  estimation, uncertainty, conformal, special targets) with numbered, linkable equations.
- Docs: the API reference is generated from docstrings (mkdocstrings) by
  `scripts/gen_api_pages.py` from each package's `__all__`, replacing 19 hand-written
  pages; `tests/test_docs_api_reference.py` fails when a page is stale. Math renders with a
  local copy of KaTeX instead of MathJax from a CDN.
- Docs: an **Examples** gallery of 15 short pages, mostly on the scikit-learn diabetes
  data: the problem in one sentence, the code, its figure and what to look at.
  `tools/render_gallery.py` draws the figures and the thumbnail index;
  `tests/test_docs_gallery.py` runs every page. A **Distributions** API page for
  `torchregress.distributions`.

### Removed

- Docs pages folded into others (old → new): `guide/method-selection.md` →
  `reports/method_selection_matrix.md`; `guide/choosing-by-constraint.md`,
  `guide/practical-usage.md` and `getting-started/index.md` → `getting-started/choose.md`
  and `getting-started/quickstart.md`; `guide/math/index.md` → `math/`; `RELEASING.md` →
  `project/releasing.md`; `loss_test_coverage.md` → `project/loss_test_coverage.md`;
  hand-written `api/*.md` (including `api/latent.md`, `api/semi_supervised.md`,
  `api/losses.md`) → generated `api/` pages.
- `tools/audit_api_coverage.py`: the generated API reference covers every exported name.
- The 36 old `docs/examples/*.md` pages. Where a gallery page covers the same ground, links
  now point to it (for example `basic_usage.md` → `gaussian-head.md`,
  `conformal_regression_example.md` → `split-conformal.md`,
  `ood_selective_prediction_comparison.md` → `selective-prediction.md`); the others link to
  their script in `examples/`, which stays.

### Fixed

- Docs: display equations on 31 pages rendered as raw `$$` text, and a `|` inside table math
  split table cells. `tests/test_docs_math_delimiters.py` guards the patterns.
- Docs: links to private repositories (benchmark harness, research) are gone;
  `tests/test_docs_public_links.py` keeps them out.
- Stable docs builds keep the tip-of-main nav when a release lacks newer pages: missing pages
  drop out of the nav instead of the build falling back to the release's own config.

## [0.5.0] - 2026-12-13

### Added

- Runnable docstring examples for every conformal predictor and post-hoc calibrator,
  run by `tests/test_docstring_examples.py`; README gains a map of the stable modules.
- Multi-target documentation: runnable docstring examples for every public class and
  function of `torchregress.joint` and for the multi-target losses (`MultivariateGaussianLoss`,
  `LowRankGaussianLoss`, `KnownCovarianceGaussianNLL`, `MixtureDensityLoss`, `SLSLoss`,
  `JointBinnedDensityLoss`), metrics (`energy_score`, `variogram_score`, the sample HPD
  metrics, `MultivariateRMSE`/`MAE`, `mahalanobis_distance`), `SLSConformal`,
  `GaussianCopulaSplineHead` and the joint plots, all run by `tests/test_docstring_examples.py`.
  The [multi-target guide](docs/guide/multi-target-regression.md) now has code that runs in
  every section (each head, the three conformal routes, ensembles) and a new section on
  evaluating joint predictions. `tests/test_docs_pages_run.py` runs the multi-target and joint
  guides, `api/joint.md` and `metrics/multivariate.md` as written. The full-covariance and
  low-rank Gaussian examples check the learned covariance against the true noise model,
  calibrate a joint ellipsoid, and have docs pages.
- `torchregress.experimental.multiple_testing`: Benjamini–Hochberg (with the
  Benjamini–Yekutieli correction for arbitrary dependence) and e-BH false-discovery-rate
  control, Donoho–Jin higher criticism (HC and HC$^+$, missing tests allowed) and rank
  $p$-values against null draws (`empirical_p_values`), for scans that test many cells.
- `torchregress.experimental.semi_supervised.doubly_robust_pseudo_loss`: doubly robust
  self-training (Zhu et al. 2023) from per-row student losses on labelled rows
  (true and pseudo-labels) and unlabelled rows (pseudo-labels), with a correction
  weight, optional $a/\pi(x)$ gold weights and a pooled or unlabelled-only teacher term.
- `torchregress.experimental.ppi_selection`: PPI when gold labels are
  selected on the label (missing not at random). `selection_gold_weights` gives
  $a/\pi(x, y)$ gold weights, `latent_selection_probability` evaluates a fitted
  `torchregress.experimental.latent` selection head at the gold labels, and `ppi_selection_bounds`
  returns sharp marginal-sensitivity bounds (`gold_weight_box`, `hajek_bounds`) on every
  coordinate of a `DistributionPPI` estimate, with a block-bootstrap band.
- `TeacherStudentTrainer.fit(val_loader=..., patience=...)`: `val_loader` was accepted
  and ignored; it now evaluates the supervised loss on held-out labelled rows after every
  epoch (`history["val_loss"]`) and restores the best epoch's weights
  (`history["best_epoch"]`). `patience` stops after that many epochs without improvement.

### Changed (import paths)

0.5 splits the library into stable modules and one research-track namespace. There are
no compatibility aliases: update imports as below.

- Conformal predictors moved from `torchregress.losses` to the new `torchregress.conformal`:
  `SplitConformal`, `CQR`, `UACQR`, `CVPlus`, `CTI`, `LocalConformal`, `LocalConformalMAD`,
  `DensityConformal`, `DistributionalConformal`, `EnsembleBatchCP`, `MonteCarloConformal`,
  `MultiTargetConformal`, `MultivariateScoreConformal`, `PrevalenceAdjustedCP`,
  `R2CConformal`, `SLSConformal`, `LevelSetConformalPredictor`, `ConformalPredictor`,
  `ConformalizedDensity` and `ContrastiveFlowConformal`. Module: `losses.conformal` is
  now `conformal.predictors`. `ConformalLoss` stays in `torchregress.losses`.
- WALDO moved from `torchregress.losses` to `torchregress.inference`, beside the other
  Neyman constructions: `WaldoConformal`, `WaldoCriticalValueRegressor`,
  `WaldoDensityConformal`, `WaldoPosteriorCalibrator`, `waldo_statistic`. Module:
  `losses.waldo` is now `inference.waldo`.
- Research-track code moved under `torchregress.experimental` (tested, but names and
  defaults may change between minor releases):

  | 0.4 path | 0.5 path |
  |:--|:--|
  | `torchregress.latent` | `torchregress.experimental.latent` |
  | `torchregress.semi_supervised` | `torchregress.experimental.semi_supervised` |
  | `calibration.DriftRobustConformal`, `DriftBudget`, `DriftStatement`, `selection_weight_box`, `check_budget`, `BudgetCheck`, `BudgetMonitor`, `SubgroupBudget`, `worst_subgroup_budget`, `labels_needed`, `EnvironmentThreshold`, `environment_threshold`, `ratios_from_class_probs` | `torchregress.experimental.drift` |
  | `test_time.JointDistributionalTTA`, `JointTTAResult` | `torchregress.experimental.joint_tta` |
  | `test_time.ShiftFactoredPredictiveTransport`, `ShiftFactoredTransportConfig`, `ShiftFactoredTransportState` | `torchregress.experimental.transport` |
  | `inference.ppi_selection` (new in this release) | `torchregress.experimental.ppi_selection` |

### Removed

- `torchregress.utils.openml_relaxed`: dataset downloaders live outside the library.
  The same functions are `trdata.openml.fetch_openml_regression` and
  `fetch_openml_regression_frame_skip_checksum` in torchregress-harness.
- `torchregress.method_catalog` is no longer public (now the private
  `torchregress._method_catalog`, read by `tools/render_method_catalog.py`). Use the
  [Method Catalog](docs/reports/method_catalog_generated.md) report or
  `reports/method_catalog_latest.json` instead of `tr.method_catalog.list_methods`.
- `.github/workflows/trigger-harness.yml`: it dispatched to `astroai/torchregress-harness`
  and, without that token secret on the fork, only printed a warning; harness runs are
  local or on CANFAR.
- `losses.NonExchangeableConformalRegressor` (deprecated in 0.4). For weighted split
  conformal use `conformal.SplitConformal(alpha).calibrate(pred, y, weights=w)` and
  `predict_interval(test_pred, test_weights=w_test)`; `experimental.drift.DriftRobustConformal(alpha)`
  at zero budget gives the same thresholds plus `weight_diagnostics()`.
- `losses.LogTransformLoss`, `BoxCoxTransformLoss`, `SqrtTransformLoss` and
  `YeoJohnsonTransformLoss` (and their registry names `log_transform`, ...): thin
  subclasses of `TransformedTargetLoss`. Use `TransformedTargetLoss("log", eps=...)`,
  `("boxcox", lam=..., eps=...)`, `("sqrt", eps=...)` or `("yeojohnson", lam=...)`.
- `test_time.RepresentationShiftInflator`, a second export of
  `calibration.RepresentationShiftInflator`.
- From the `torchregress.utils` namespace: `masked_mean`, `masked_sum`, `masked_reduction`,
  `split_mean_log_variance`, `variance_from_logvar` and `validate_positive` are internal
  (still importable from `utils.tensor_ops`, `utils.gaussian_output`, `utils.validation`).
- From the `torchregress.viz` namespace: `create_grid_figure`, `create_color_palette`,
  `add_identity_line`, `add_annotations`, `enable_latex_rendering` and
  `format_metric_label` are internal (`viz.utils`); `set_style`, `save_figure` and every
  `plot_*` function stay public.

### Fixed

- `metrics.__all__` listed `frozen_readout_metrics` twice.
- API docs: `tr.latent` and `tr.semi_supervised` (now under `tr.experimental`) and `losses.conformal`
  (now `conformal`) were still named in places; `FTTransformer`, `FeatureTokenizer`, `TransformerFlow`,
  `TransformerAutoregressiveTransform` and `BudgetFamily` had no API entry (API page coverage is now 100%).
- Docs snippets that no longer ran: `docs/metrics/calibration.md` imported the calibration metrics from
  `torchregress.metrics` (they live in `torchregress.calibration`), and `docs/examples/ensemble_methods.md`
  called a nonexistent `prediction_interval_coverage` (now `prediction_interval_coverage_probability`).
  `examples/README.md` lists `drift_robust_conformal.py` and the two latent-label examples.
- The `MixtureDensityLoss.predict_interval` docstring example passed a wrongly sized output; the
  low-rank Gaussian example passed raw (possibly negative) variances to `LowRankGaussianLoss`,
  which clamps them without a gradient (it now applies a softplus, as the guide recommends).

## [0.4.0] - 2026-12-05

Import paths below are those of 0.4.0. The research-track names (drift, environment
threshold, latent labels, semi-supervised) moved to `torchregress.experimental` in 0.5.0;
see the 0.5.0 import-path table.

### Added

- `torchregress.calibration.BinnedPITCalibrator`: one `PITCalibrator` per cell of a grid
  of covariate quantile bins (group-conditional, Mondrian-style PIT calibration), for
  predictors that are too wide in one region and too narrow in another; `levels(probs)`
  gives the per-cell model CDF levels of a recalibrated interval. Fails closed on cells
  with fewer than `min_count` rows. `PITCalibrator.inverse(probs)` inverts a fitted map.
- `torchregress.calibration.environment_threshold`, `EnvironmentThreshold` and
  `ratios_from_class_probs` (research-track): a conformal threshold for a new target
  environment from labelled source environments. With probability at least `1 - delta`
  over environments the target's coverage is at least `1 - alpha`. Unweighted, the
  environments are exchangeable (Duchi et al. 2024); with `ratios` and `target_ratios`
  only `p_e(y | x)` is exchangeable, by rejection to a common reference law. The
  environments kept and the cap are chosen from the target's unlabelled rows and the
  sample sizes only (expected, not realised, accepted counts), as the proof needs.
- `TeacherStudentTrainer.fit(steps_per_epoch=...)`: `"labeled"` (default, as before),
  `"unlabeled"`, `"max"` or an integer, so the unlabelled exposure of an epoch is a
  choice instead of a side effect of the labelled loader's length; `history["unlabeled_rows"]`
  records the unlabelled rows seen per epoch for budget-matched comparisons.
- `JointDistributionalTTA(augment_fn=...)` and `adapt_and_calibrate(...,
  X_align_src=None, y_align_src=None)`: the student's view of the target rows for
  pseudo-label rounds, and a labelled source split, disjoint from calibration, for the
  feature aligner.
- `torchregress.latent` (research track): latent-label regression. `LatentLabelNLL` is the
  marginal likelihood of a latent true label seen through several label sources, each
  with a measurement head (`GaussianMeasurement`, `StudentTMeasurement`,
  `OutlierMixtureMeasurement`, `ForwardModelMeasurement`: bias, slope, extra scatter,
  catastrophic failures) and an optional selection head (`ConstantSelection`,
  `LogisticSelection`, `KnownSelection`; MAR or y-dependent), with unlabelled parent-sample
  rows entering through `∫ p(y|x)(1 − π) dy`. It refuses configurations with no anchored
  source. `posterior` gives denoised labels, EM weights and outlier probabilities.
  Predictives enter as `LatentNodes` (Gauss–Hermite, mixture, grid or sample nodes);
  `adaptive_nodes` / `focused_nodes` keep the quadrature exact for labels far more precise
  than the predictive. `OrthogonalResidualForward` wraps any differentiable cheap model with
  a learned residual projected orthogonal to its Jacobian in the noise metric;
  `parallel_fraction` reports the part of a discrepancy that is degenerate with the
  parameters. `leave_one_source_out` and `source_holdout_scores` evaluate on held-out
  sources. Sources may report distributions instead of values (`ReportedMeasurement`,
  `ReportedDistribution`, from grid PDFs, samples, quantiles or mixtures), with a Gaussian
  interim prior divided out exactly and the report's bias and missing width learned.
  Distribution measurements: `label_scores` (log score, PIT, CRPS, z of a source's
  labels), `distribution_distances` (Wasserstein-1/2, Hellinger, KL, energy, moment
  differences), `mixture_moments`, `node_moments`, `stacked_moments`,
  `gaussian_mixture_crps`. `adaptive_nodes` splits the integral by failure pattern of
  outlier-prone sources and adds a focus per mode of a reported distribution, which keeps
  two disagreeing precise labels and multimodal reports exact. Docs:
  `docs/methods/latent_label.md`; examples: `examples/latent_label_selection.py`,
  `examples/latent_label_distributional.py`.
- `metrics.block_bootstrap_indices` and `metrics.block_bootstrap_ci`: block (cluster)
  bootstrap for rows that share a sky patch, field or subject. Whole blocks are drawn
  with replacement; `block_bootstrap_ci` takes any scalar or vector statistic of the row
  indices, so paired model comparisons use the same draws.
- `torchregress.calibration.DriftRobustConformal` and `DriftBudget` (research-track):
  split or weighted conformal thresholds that keep `1 - alpha` under a declared drift of
  `p(y | x)`, which no weights of `x` can see. Budgets: averaged KL, Pearson chi-square and
  TV balls (Cauchois et al. 2024; Ai & Ren 2024), an odds tilt at every `x`, and a
  Lévy–Prokhorov ball on the score (Aolaritei et al. 2025). Weight boxes take the worst
  case over per-point weight bounds in one sort (`selection_weight_box` for labelling that
  depends on `y`, Jin, Ren & Candès 2023; confidence boxes on estimated weights, Jonkers &
  Ziegel 2026) and compose with any budget. Outputs: per-point thresholds and intervals,
  CDF bands, breakdown budgets (the largest certifiable drift, and the drift that would
  overturn a decision), budget curves, an optional calibration-conditional guarantee, and
  `statement()` listing the assumptions. A zero budget reproduces `finite_sample_quantile`
  and the weighted helper bit for bit. `DriftBudget.effective_alpha` gives the level for
  any other conformal predictor. In `examples/drift_robust_conformal.py`, a 0.6 sd residual
  shift takes split CP to 0.837 coverage; a KL budget at the true drift gives 0.984 and a
  Lévy–Prokhorov radius of 0.6 gives 0.947.
- Choosing and checking drift budgets: `worst_subgroup_budget` (backtested on labelled
  source groups), `check_budget` (exact binomial test on a few target labels; a rejection
  falsifies the budget), `labels_needed` (exact label count for a target power) and
  `BudgetMonitor` (anytime-valid betting test as labels arrive).
- `torchregress.inference.DistributionPPI`: prediction-powered population
  distributions `E_T[h(Y)]` (histogram masses, CDF values, spline coefficients, means,
  kernel integrals) on `EstimatingEquationPPI`, with design weights `a/pi` (GREG) or
  density-ratio weights (doubly robust AIPW), block resampling and score-test regions;
  `grid_expectation`, `cross_fit_density_ratio` (out-of-fold logistic ratio, fails on
  separable samples). Generic for any scalar label; replaces a domain-specific copy
  that lived downstream in torchz. Simulated
  informative sampling (20 replicates): max bin bias below 0.01 against a naive gold
  histogram's larger bias.
- `EstimatingEquationPPI(lam="auto_diag")` and vector `lam`: one PPI++ weight per score
  component, solved exactly over `[0, 1]^Q`.
- `torchregress.utils.HistogramBasis`, `CDFBasis`, `LinearSplineBasis`.
- `torchregress.constraints.project_simplex`, `project_monotone_cdf`,
  `project_simplex_euclidean`, `active_set_qp`: exact projections in any quadratic
  metric (replacing a downstream SciPy SLSQP version).
- `torchregress.inference.EstimatingEquationPPI`: prediction-powered inference for any
  estimating equation `E[psi(theta; Z)] = 0` (`Q >= P` components), with Hájek gold and
  unlabeled weights, PPI++ power tuning from block influence functions, iterated-GMM
  Gauss-Newton (`fit`, or `method="one_step"` to correct a first guess), nuisance
  profiling, and joint confidence regions by inverting a score statistic against
  `chi2` or a studentized block bootstrap computed exactly from block totals. Gold and
  unlabeled rows sharing a block label resample together. `block_folds` and
  `cross_fit_predict` build block-respecting out-of-fold predictions. Simulated 2-D
  means with a shared block effect, 300 replicates, nominal 90%: 15 blocks, coverage
  0.17 treating rows as independent, 0.84 with block covariance and `chi2`, 0.92 with
  the block bootstrap; 40 blocks, 0.11, 0.89 and 0.90.
- `JointRegressor` and the joint predictives take pandas and polars frames (and series, and
  any object NumPy can read) wherever they took arrays: `fit`, `predict`, `region`,
  `calibrate`, `log_prob`, `contains`, masks. Torch alone rejects a frame ("could not
  determine the shape of object type 'DataFrame'") and reads a series element by element. A
  read-only array is copied instead of raising torch's "not writable" warning. A
  one-dimensional `Y` is a single target (`fit`, `calibrate`). `repr(JointRegressor(...))`
  lists the arguments that differ from their defaults.
- `JointRegressor(location="mse")` (off by default): a point model first. Five networks are
  trained by squared error on the training rows, each without one fifth of them; the heads
  (whatever `method` says) then model the residuals in units of their out-of-fold spread, and
  `predict` adds the average of the five back. Training rows use the network that did not see
  them; validation, recalibration and conformal rows use the average, so stacking,
  recalibration and the coverage of `region` hold as before. It exists because the heads'
  centres can be less accurate than a squared-error network's (on the 16-target harness set
  `mt_scm20d` the Gaussian head's mean had a root mean square error of 0.63 standard
  deviations against 0.37), which is what the default's poor energy score there came from.
  Harness suite `joint_regression` on CANFAR, ten sets, three seeds (harness report, section
  4.7): on that set the energy score goes from 425 to 242 (Gaussian head), 300 to 243 (flow),
  279 to 238 (the default) and the log score from 92.4 to 89.7, 88.3 to 88.8 and 86.8 to 87.8.
  A single Gaussian head gets a better log score in every seed on nine of the ten sets, a
  single Sklar head on seven. Off by default: the stacked default without it has the better
  mean log score on all ten sets (by 0.01 to 1.5 nats), and better than every head with a
  point model, so neither turning it on nor adding point-model heads to the stack is
  supported by these runs.
- `MixtureDensityLoss(max_std=...)`: an upper bound on the spread of every component
  (`None`, the default, leaves it unbounded). Diagonal components have every standard
  deviation clamped (a tensor gives one bound per feature); a full-covariance component whose
  average variance `trace(Sigma_k) / n_features` exceeds `max_std**2` is shrunk as a whole to
  that total, in either parametrisation, without a decomposition and with gradients.
  Components within the bound are returned exactly as before.
- Cross-fitting for small data: `JointRegressor(cv=K)`. `K` fold models are fitted, each on
  the other `K - 1` folds (inner validation split for early stopping only, one copy per head
  unless `n_members` is given); the stacking weights and the scale recalibration are fitted on
  the out-of-fold predictive of every row; `predict` is the equal-weight average of the fold
  models; `region` returns a `torchregress.joint.CrossConformalRegion` (cross-conformal
  prediction, Vovk 2015) built from the out-of-fold scores of every training row, with coverage
  at least `1 - 2 alpha - min{2(1 - 1/K)/(N/K + 1), (1 - K/N)/(K + 1)}` for exchangeable data
  (Barber, Candès, Ramdas, Tibshirani 2021, Theorem 4 and Remark 1), not `1 - alpha`.
  `calibrate` keeps working (split conformal on the external rows). New attributes `folds_` and
  `fold_choices_`. On 200 synthetic data sets of 120 rows (`d = 2`, `K = 5`, `alpha = 0.2`,
  Gaussian head) the cross-conformal region covered 0.807 on average with a standard deviation
  of 0.046 across data sets, against 0.846 and 0.107 for the default single split (12 conformal
  rows); the proven bound is 0.536. On two small real data sets (193 and 410 training rows,
  four seeds, `JointRegressor()` against `JointRegressor(cv=5)`) the range of realised 90%
  coverage went from 0.75-0.97 to 0.92-0.96 and from 0.87-0.96 to 0.97-0.99 (conservative),
  and the log score did not change beyond the spread across seeds. `cv=None` (the default)
  leaves every fitted number unchanged.
- `JointRegressor.n_parameters_`: number of network parameters of the fitted model (every
  ensemble copy, and the Sklar route's engine and dependence networks).
- Dependence ladder rung 4, `torchregress.joint.MixtureDependence(n_components=3, ...)`: a
  Gaussian mixture on the normal scores whose weights, means and covariances depend on `x`
  (a mixture density network; constant without `x`), for dependence with a few regimes such
  as targets that move together between modes. Its predictive keeps exact marginals and exact
  densities under missing targets, which the flow rung does not. On the ladder test with a
  hidden-sign mixture (4,000 training, 2,000 held-out rows, 3 targets) it reaches 3.434 nats
  against 3.420 for the truth and 3.479 for the flow rung, and fits four times faster;
  on Gaussian dependence it is within 0.01 nats of the well-specified rung.
  `JointRegressor(method="sklar")` fits it between the conditional Gaussian copula and the
  flow (name `conditional_mixture`); on `examples/joint_regression_comparison.py` the Sklar
  route's gap to the oracle went from 0.56 to 0.42 nats.
- Mixture marginals for the Sklar route of `torchregress.joint`: `MixtureMarginals(weights,
  means, stds)` holds a univariate Gaussian mixture per row and target (`[n, d, K]`), with a
  closed-form CDF (float64, from the log CDF below the median and the log survival above it)
  and density, quantiles by the safeguarded Newton-bisection solver of
  `StudentTMixture.marginal_quantile` (now shared), and normal scores taken on the side of the
  median where the tail probability is small (in float32 the default path moved upper-tail
  scores by up to 3e-3). `MixtureNetworkEngine(n_components=5, ...)` is a marginal engine that
  predicts one mixture per target in the parametrisation of a one-feature `MixtureDensityLoss`
  and trains it by the sum of marginal negative log densities (missing targets left out), with
  the training scaffolding of `QuantileNetworkEngine`. `as_joint` of a one-feature
  `MixtureDensityLoss` applied per target (output `[n, d, 3K]`) gives the `SklarJoint` of its
  `MixtureMarginals` (`dependence=`, `x=`). On the problem of the joint comparison example
  (2,400 training rows) the gap to the true marginal log density is +0.09 nats against +0.32
  for the quantile engine.
- `examples/joint_regression_comparison.py` (docs page "Joint Regression Comparison"): every
  `JointRegressor` head and the stacked default against the true conditional density of a
  three-target problem, next to the oracle and to independent targets: NLL gap, energy and
  variogram scores, coverage and volume of the joint 90% region, runtime, and a summary JSON.
- Energy-score (engression) head for `torchregress.joint.JointRegressor`: `method="energy"`
  fits a generator `g(x, eps)` (Gaussian noise of dimension `noise_dim`, default `d`,
  concatenated to the features; Shen and Meinshausen 2024) by the energy score of
  `energy_draws=2` draws per row with the unbiased cross term (Gneiting and Raftery 2007),
  early-stopped on the validation energy score with the same noise every epoch. Its
  predictive is draws only (no log score, no HPD region, not in `"auto"`): regions use the
  sample-ball score, recalibration the variance objective (kept only if it lowers the
  validation energy score), and `validation_energy_score_` reports the validation score
  (`validation_log_score_` has no entry for it). Missing targets enter through the energy
  score of the observed sub-vector. One forward pass per draw block: 1,000 rows x 200 draws
  take 0.09 s at `d = 16` against 15 s for the flow head (4-core laptop CPU), 0.2 s at
  `d = 64`. `ConditionalModelJoint` now also wraps a model with `sample(context, n)` and no
  `log_prob` (a draws-only predictive, `has_density` per instance), and `as_joint` accepts
  such a generator.

- Marginal neural ratio estimation: `torchregress.inference.MarginalRatioEstimator(n_params,
  marginals, observation_dim=None, *, embedding=None, ...)` learns the posterior of chosen
  subsets of the parameters directly (the marginal estimation of TMNRE, Miller et al. 2021; no
  truncation, no rounds), one `build_ratio_classifier` head per marginal on one shared embedding
  of `x`, each trained by its own `NeuralRatioLoss` (CNRE, `gamma=1` by default) with negatives
  drawn inside the batch (`K` = half the batch). Nuisance parameters are integrated out by the
  simulator, so a head's size and step time do not depend on their number (tested for 2, 14 and
  62 nuisances). `fit` uses the early-stopping trainer of `torchregress.joint`; `univariate`,
  `pairs` and `jointly` build marginal lists. `torchregress.inference.RatioPosterior(log_ratio,
  x, prior_samples, *, prior_log_prob=None, ...)` is the `JointPredictive` of
  `p(theta) r(theta, x)` for any learned log ratio: importance resampling of prior draws with
  its effective sample size and a low-ESS warning, a Monte-Carlo-normalised `log_prob`, and
  `normalisation()` (the CNRE check `E_p[r] = 1`). `MarginalRatioEstimator.posterior(...)` and
  `torchregress.joint.as_joint(estimator, x, prior_samples=..., marginal=...)` return it, so
  joint regions, diagnostics and corner plots apply. On a linear-Gaussian simulator with exact
  answers the learned marginal posteriors match the exact means to 0.1 posterior sd and pass
  SBC and HPD expected-coverage tests. New helper `torchregress.losses.in_batch_negative_index`.
- Every multi-target tool of the library reaches `torchregress.joint` in one call:
  `torchregress.joint.as_joint(obj, inputs, **kwargs)` dispatches on the head, loss (with the
  network output it was trained on), ensemble or distribution and returns its
  `JointPredictive` (Gaussian, low-rank and known-covariance Gaussian losses, MDN and
  Student-t mixtures, input-noise MDN, evidential, every `create_flow_model` flow type,
  contrastive flows, noise-aware and joint-binned densities, multi-quantile heads and
  `Marginals` with a dependence rung, the copula spline head, MCD, flow maps, flow matching,
  density / heteroscedastic / MDN ensembles, `HeteroscedasticBNN`), or the `JointRegion` of a
  calibrated `SLSConformal`; it raises a `TypeError` naming the supported types otherwise.
  New adapters: `CopulaSplineJoint` (density and exact masked densities of
  `GaussianCopulaSplineHead`, batch-first draws, latent map) and `SLSRegion` (super-level-set
  regions as a `JointRegion`: the membership of `SLSConformal`, exact volume of a
  volume-preserving frontier and Monte Carlo volume of a union frontier, uniform draws,
  bounding box, corner plots and diagnostics). `GaussianJoint.from_known_covariance` is the
  predictive of `KnownCovarianceGaussianNLL` (total covariance, learned terms included).
  `SLSConformal.contains(x, y, *, groups=None, test_weights=None)` gives the membership of the
  set `predict_interval_from_grid` bounds. The joint guide has a table of every multi-target
  tool and its one-line call; `tests/joint/test_all_heads.py` checks each row (densities equal
  the head's own, masked densities where it has them, conformal coverage on a well-specified
  case, corner plots).
- `torchregress.viz.plot_joint_diagnostics(predictive, y, *, x=None, region=None, ...)`: a
  one-call figure of joint HPD calibration, pre-rank histograms, per-target PITs with
  simultaneous bands, correlation error, and region coverage, size and conditional coverage,
  all computed by `torchregress.joint.diagnostics`, with a plain-language reading aid on every
  panel. `plot_corner_plot` now accepts a `JointPredictive` (`row=`, `n_samples=`) and draws
  2-D highest-density contours that enclose the stated fraction of the draws (fast FFT KDE,
  10^6 draws), with the convention always stated in the legend: `levels=`,
  `level_convention="mass"` (68% / 95%) or `"sigma"` (39.3% / 86.5%). New options: smoothed or
  histogram 1-D marginals with central or HPD intervals and `median^{+}_{-}` titles;
  conformal-region overlays (`region=`); colour-blind-safe comparisons (`others=`); `dims=`
  and automatic selection of the most dependent targets above `max_dims`; quantile-based
  limits for heavy tails; `return_axes=`. `tools/render_joint_figures.py` regenerates the
  documentation images.
- `torchregress.joint` (lazy submodule, 56 exports): joint predictive distributions over
  `d` targets. `JointPredictive` gives every head one interface (`sample` -> `[n, S, d]`,
  `log_prob` on `[n, d]` or `[n, S, d]`, `marginal(dims)`, latent maps, masks) with declared
  capabilities (`has_density`, `has_latent`, `exact_marginals`); adapters `GaussianJoint`,
  `DistributionJoint`, `FlowJoint`, `SampleJoint`, `ProjectedJoint`, `AffineJoint`,
  `MixtureJoint`, and `ConditionalModelJoint` for any density head with `log_prob(context, y)`
  and `sample(context, n)` (`NormalizingFlowLoss`, `DensityEnsemble`,
  `MarginalContrastiveDensity`, `NormalizingFlowMap`). `SklarJoint` joins any `Marginals` (`GaussianMarginals`,
  `QuantileMarginals`, `BinnedMarginals`, `SampleMarginals`) with a density on normal scores,
  a valid joint density for any score model; the dependence ladder `IndependenceDependence`,
  `SchaakeShuffle`, `GaussianCopula` (Ledoit-Wolf shrinkage, optional low rank),
  `ConditionalGaussianCopula` (modified Cholesky in `x`), `FlowDependence`
  (identity-initialised spline flow) is gated by `select_dependence` (lowest rung within 2
  paired standard errors of the best, never below independence). `JointConformal` /
  `JointRegion`: split conformal regions with `P(Y in R(X)) >= 1 - alpha` under
  exchangeability (marginal over `x`, not per `x`), for density, HPD, latent-ball,
  Mahalanobis (with missing targets via the chi-square CDF), max-residual (box with a joint
  guarantee) and sample-ball scores, weighted and Mondrian variants, nested levels,
  closed-form or importance-sampled log-volumes, rejection sampling and bounding boxes.
  Recalibration: `ScaleRecalibrator`, `LatentRecalibrator` (Dheur and Ben Taieb 2025),
  `MarginalRecalibrator` (per-target conformal calibrators, finite-sample per-target
  calibration). Diagnostics: `prerank_histograms` (six pre-ranks, Holm-adjusted),
  `nees_consistency`, `hpd_calibration`, `coverage_by_mask`, `worst_slab_coverage`,
  `conditional_coverage_gap` (ERT), `dependence_error`, `latent_calibration_error`, with
  their result dataclasses (`PreRankHistograms`, `NEESConsistency`, `HPDCalibration`,
  `CoverageByMask`, `WorstSlabCoverage`, `CoverageGap`, `DependenceError`) exported.
  The package reuses the library's primitives: conformal thresholds from
  `losses.conformal.finite_sample_quantile` and its weighted helper (the same thresholds as
  `MultivariateScoreConformal` for the same scores), HPD levels from
  `metrics.sample_hpd_level`, masked Gaussian densities from
  `known_covariance_gaussian_nll`, `utils.distributions.normal_cdf`,
  `utils.quantile.pinball_residual`, and one mixture-weight EM shared with
  `DensityEnsemble.fit_weights`; `inverse_softplus` moved to `utils.distributions`.
  `JointRegressor().fit(X, Y)` (`NaN` = missing target) fits Gaussian, mixture, flow and Sklar
  heads on standardised targets, stacks them by held-out log score, recalibrates per-target
  scales and conformalises on a separate split; `region(X, alpha, interest=...)` calibrates a
  region for targets of interest; with missing targets in the conformal rows,
  `region(X).contains(y)` is calibrated on the complete conformal rows (guarantee for complete
  test rows) and `contains(y, mask=m)` on the masked score (same missingness mechanism).
  `fit` leaves the caller's torch RNG state untouched. Inputs to `log_prob`, `to_latent`,
  `from_latent`, `hpd_level` (which also takes `[n, S, d]` candidates), `JointConformal.calibrate`
  and `JointRegion.contains` may be NumPy arrays or tensors of any floating dtype and device; every
  predictive declares `dtype` and `device`. `score="auto"` uses `LatentScore` only for Gaussian
  predictives and `HPDScore` for other densities. `JointRegressor.calibrate(X, Y)` replaces the
  conformal rows; `n_train_`, `n_val_`, `n_recal_`, `n_conformal_` report the split and
  `validation_log_score_` is in data units. `viz.plot_joint_diagnostics(seed=...)` is reproducible
  without touching the global RNG, and corner plots of one or two targets keep the legend outside
  the grid. Tests (289 in `tests/joint/`) check: coverage of every score
  within 4 standard errors of 0.9 (4,000 calibration and 8,000 test rows, well-specified and
  misspecified predictives) and of `JointRegressor` regions at two levels, with missing targets
  and for targets of interest; the ladder choosing the simulated rung, with held-out NLL within
  0.01 (constant copula) and 0.03 nats (x-dependent copula) of the truth and the flow rung
  0.22 nats better than the Gaussian copula on non-Gaussian dependence (`d = 3`, 4,000
  training rows); latent recalibration taking L-ECE from above 0.15 to below 0.03 on
  mis-scaled Gaussians. New guide page "Joint Multi-Target Regression" and API page "Joint";
  the multi-target guide no longer claims a joint guarantee for `MultiTargetConformal`, and its
  worked example now runs.
- `torchregress.losses.KnownCovarianceGaussianNLL` and `known_covariance_gaussian_nll`:
  Gaussian NLL of `[B, D]` residuals under a per-row **known** covariance (dense
  `[B, D, D]` / shared `[D, D]`, or diagonal `known_variance`) plus a **model**
  covariance `diag(s^2) + U U^T`, learned by the loss (`scatter="fractional"`:
  `(a * y_pred)^2 + b^2`; `scatter="constant"`: `b^2`; `rank=k` with a fractional
  `U = y_pred * V` or constant `U = V` factor; `a`, `b` on the log scale) and/or passed
  per row (`model_scale`, `model_factor`; they add). Exact batched Cholesky of the
  Jacobi-equilibrated total covariance, masked dimensions marginalised exactly
  (principal submatrix, `NaN` at masked entries ignored), fail-closed validation in
  one host sync, opt-in relative jitter for failing rows only (reported per row).
  The functional returns `KnownCovarianceGaussianResult(nll, chi2, log_det, dof,
  whitened, jitter)` for chi2 / whitened-residual calibration diagnostics;
  `KnownCovarianceGaussianNLL.evaluate` gives the same with the learned terms. New
  guide page "Known + Model Covariance" and `tools/benchmark_known_covariance.py`.
- `torchregress.inference.likelihood`: estimator-agnostic maximum-likelihood estimates and
  profile-likelihood intervals for continuous multivariate parameters in a box, from any score
  `score(theta [M, P], x [M, ...]) -> [M]` equal to `log p(x | theta)` up to a function of `x`.
  `maximize_score` (batched over rows: scrambled Sobol candidates, topographical start selection
  over the `2P` nearest candidates, projected saddle-free Newton ascent with exact autograd
  Hessians and Armijo backtracking, optional `init` start, `at_bound` flags, deterministic given a
  generator); `profile_interval` (continuation scan of the profile to each bound with warm-started
  inner Newton maximization, outermost crossing refined by Illinois regula falsi on the signed root
  `sqrt(2 (s_max - p))`, scalar or per-row thresholds, bound flags);
  `likelihood_ratio_statistic` (per-row hypotheses or banks, clamped at 0); `wilks_threshold`
  (`chi2` quantile / 2); adapters `ratio_classifier_score` (`NeuralRatioLoss` classifiers) and
  `flow_score` (`ContrastiveFlowLoss` / conditional flows). New guide page
  "Likelihood-Ratio Inference" and `tools/benchmark_likelihood_inference.py`.
- `torchregress.inference` Neyman confidence sets with parameter-dependent critical values
  (LF2I; Dalmasso et al., arXiv:2107.03920): `{theta : lambda(theta; x) <= C_alpha(theta)}`
  for any statistic oriented so that large values reject (likelihood ratio, WALDO, ...), with
  coverage targeting every `theta` independently of the calibration population.
  `CriticalValueRegressor(alpha, method="mlp" | "knn")` learns `C_alpha(theta)` from labelled
  calibration pairs `theta [N, P]`, `statistic [N]` for one or several levels: a
  quantile-regression MLP (pinball loss from `utils.quantile`, standardised inputs, head =
  lowest quantile + softplus increments so levels never cross, initialised at the marginal
  quantiles, held-out early stopping with reduce-on-plateau, seeded and deterministic; a
  non-negative statistic is fitted on the log scale, exact by quantile equivariance) or a
  chunked k-nearest-neighbour finite-sample quantile. The k-NN estimator takes
  `statistic_fn` (with `fit(..., x=...)`): the neighbours' observations are re-scored at the
  query parameter, which keeps coverage for count data, where the exact critical value is a
  saw-tooth that a smooth or pooled estimate cannot follow (Poisson with background, 20 000
  pairs: minimum coverage 0.67 / 0.89 at 68.27% / 90% against 0.55 / 0.81 for the MLP); and
  `confidence`, the binomial upper confidence bound for the quantile in place of the
  finite-sample order statistic. `NeymanConfidenceSet` gives
  `contains(statistic, theta)` and candidate-bank masks `region(statistic_fn, theta_bank, x)`;
  `binned_conditional_coverage` (Wilson intervals, Bonferroni over bins) and
  `smooth_conditional_coverage` (ridge-penalised logistic regression with a Scheffé
  simultaneous band) estimate `P(covered | theta)` on held-out data and flag the regions
  significantly below nominal. A single-level `CriticalValueRegressor` is accepted as
  `critical_value_regressor` by `WaldoConformal`, `WaldoPosteriorCalibrator` and
  `WaldoDensityConformal` (their behaviour is otherwise unchanged).
- `torchregress.losses.StudentTMixture`: batched mixture of multivariate Student-t
  distributions (a `torch.distributions.Distribution`; `df = math.inf` components are
  Gaussian), with covariance-Cholesky (`scale_tril`), precision-Cholesky (`precision_tril`)
  or diagonal (`scale_diag`) scale matrices and `df` per row and/or component (fixed or a
  tensor with gradients). The components are folded into the batch of every linear-algebra
  call (no Python loop over components or rows): `log_prob` / `component_log_prob` of full
  or partially observed targets (exact marginals, rows with nothing observed give 0);
  `component_observation_log_prob` for noisy linear observations `z = A_k x + b_k + e` with
  per-component designs and validity masks (closed form `t(A mu, A Sigma A^T + diag(n))`,
  noise treated inside the t, exact for Gaussians; `D x D` Cholesky for `D <= P`, otherwise
  an information form whose quadratic is a sum of squares); `component_censored_log_prob`
  for upper/lower limits with the exact Student-t log-CDF; `mixture_log_prob` to mix summed
  per-component terms; `condition` on a noisy coordinate (`df + 1`, `(df + q)/(df + 1)`
  scale, reweighted components; the conditional Cholesky factor is a closed-form rank-one
  downdate built from tail sums, so a nearly exact measurement keeps full relative
  accuracy, applied in O(P²) per component without forming the P x P downdate factor);
  `marginal_cdf` and `marginal_quantile` (safeguarded Newton with a guaranteed
  Student-t tail-bound bracket and an active set, float64, chunked; no probability
  clipping; levels above 1/2 are solved on the survival function, so upper-tail quantiles
  are as accurate relative to `1 - q` as lower ones are to `q`); `sample`, `mean`, `variance`, `covariance_matrix`. The `df`-dependent
  normaliser uses a Stirling-difference series above `df = 100`, so the Gaussian limit is
  approached as `O(1/df)` with no numerical floor. `tools/benchmark_student_t_mixture.py`
  times it against a per-component loop.
- `MixtureDensityLoss(df=..., learn_df=...)`: Student-t components (fixed `df`, or one
  shared `df = df_init * exp(raw_df)` learned on the log scale: `raw_df` starts at 0, so the
  initial `df` is exact in any dtype, and an optimiser step moves `df` by a fixed fraction,
  reaching the Gaussian regime geometrically instead of stalling near `df ~ 10`), and `MixtureDensityLoss.distribution(y_pred)`
  returning the head's `StudentTMixture`. The Gaussian MDN is the `df = math.inf` case of
  the same code path.
- `torchregress.losses.structural_similarity_1d` and `StructuralSimilarity1dLoss` (`1 - SSIM`):
  structural similarity along the last dimension of `[..., N]` sequences (spectra, light
  curves, profiles), batched over leading dimensions. Masks and per-sample weights (e.g.
  inverse variances) enter every local mean, variance and covariance by normalised
  convolution; a zero weight is a masked sample; windows with less than `min_coverage`
  of their kernel mass valid are excluded; masked samples may hold `NaN`. Gaussian or uniform window, `padding="valid"`
  (default), `"same"` (sequence masked beyond its ends) or `"reflect"` (reproduces
  `torchmetrics` 2-D SSIM on `[B, 1, N, 1]` with a `(k, 1)` kernel to round-off); per-row
  `data_range` (default: the target row's valid range, independent of the batch);
  `return_map`. Documented as a similarity index without a noise model, dependent on
  `data_range`, and insensitive to local gain/offset.
- `torchregress.losses.marginalize_linear_nuisance` and `MarginalizedNuisanceGaussianNLLLoss`:
  exact Gaussian NLL of `[..., N]` rows with known per-sample precision and a linear
  nuisance `U a` (continuum, baseline, calibration polynomial) integrated out (Rybicki &
  Press 1992), via Woodbury and the matrix determinant lemma: one Jacobi-scaled `m x m`
  Cholesky per row, never an `N x N` matrix. Shared `[N, m]` or per-row bases, full prior
  covariance or diagonal prior precision with flat (improper) directions giving the
  restricted likelihood, exact masking, and the posterior nuisance coefficients, their
  covariance, the fitted nuisance and the conditional residual (`LinearNuisanceMarginal`).
  Rows whose flat directions are not constrained by the unmasked data raise instead of
  being regularised. Runs in at least float32 with autocast disabled, so AMP does not
  demote the Gram products and solves. Forward + backward at N=10,000, m=50, float64, 2 threads on a shared
  host: about 1,000 rows/s with a shared basis (`tools/benchmark_linear_nuisance.py`).
- Student-t family with known per-observation precision:
  `torchregress.losses.student_t_nll(residual, precision, nu, *, mask=None, dim=-1)` is
  the exact `t_nu(0, 1/precision)` NLL with all constants, masked and summed per row
  (`nu=math.inf` is the Gaussian; masked entries may be non-finite);
  `effective_precision(precision, model, eta)` is the variance model
  `1/precision + eta^2 model^2` (a tensor `eta` is validated with one host sync per call); `student_t_efficiency(nu, noise="gaussian")` is
  `E[psi']^2/E[psi^2]` of the t location score under Gaussian noise (closed form for nu < 3,
  200-node Gauss-Hermite above; round-off accurate for every nu > 0) or t
  noise (the Fisher factor `(nu+1)/(nu+3)`). `robust_weights` and
  `iteratively_reweighted_fit` accept `weight="student_t"` (`(nu+1)/(nu+u^2)`, the IRLS/MM
  weight psi(u)/u of the exact t NLL; its weighted normal matrix estimates the Gaussian,
  not the t Fisher, information). `StudentTLoss` accepts `nu=math.inf`.
- `torchregress.algorithms.batched_iteratively_reweighted_fit(problem, initial_theta, target,
  precision, mask=None, config=None, *, initial_weights=None)`: IRLS for many independent
  rows (`[B, N]` observations with known precisions and masks; one spectrum or source per
  row) with no per-row Python loop and one host sync per controller iteration (with a damped
  solve, plus one for the decrease test and one per damping attempt; the caller's solve is
  extra). Student-t weights by default (any `robust_weights` family), variance
  `1/precision + eta^2 m^2`, exact per-row NLL plus an optional penalty, per-row
  `IRLSRowStatus` (converged / max_iterations / stalled / failed / empty, mapped onto
  `IRLSTermination` in its docstring) with early exit of finished rows. Convergence is
  certified on the full step in standard-error units (`BatchedIRLSFitConfig.step_tol`); an
  optional Levenberg-Marquardt `damped_solve` is accepted on objective decrease and never
  counts as converged. Failed and empty rows are `NaN`, not zeros. The caller owns the
  weighted solve (`BatchedIRLSProblem`, `BatchedIRLSStep`, `BatchedIRLSFitConfig`,
  `BatchedIRLSFitResult`); a solve may report `ridge_used`, accumulated per row into
  `BatchedIRLSFitResult.ridge_used`. At N=4096, n=8 (float64, CPU, 2 threads, on a shared
  4-CPU host) it fits 260-730 rows/s for B=100..10,000, 4-12x a per-row loop over
  `iteratively_reweighted_fit` in the same run (`tools/benchmark_batched_irls.py`;
  `--max-outlier-fraction` draws per-row outlier fractions so rows converge at different
  iterations and the compaction of finished rows shows in its row-solve count). The
  controller holds about three `[B, N]` working buffers of the running rows (plus two
  transients) on top of the caller's data.
- `torchregress.algorithms.solve_normal_equations(normal, rhs, *, nonnegative=None, start=None,
  ridge=1e-8, kkt_tol=1e-10, rank_tol=0.0)`: many small least-squares problems from their
  normal equations in one call. Jacobi-scaled batched Cholesky (no host sync on an
  accelerator) with a flagged ridge fallback (by default only where the factorisation fails, so identified rows are never
  biased; opt-in `rank_tol > 0` also takes it where the smallest-to-largest eigenvalue ratio
  of the scaled final system is at most `rank_tol`, testing only the final free set of the
  non-negative solve and re-solving flagged rows as the strictly convex ridged problem;
  solution and standard errors are then regularised) and standard
  errors; with a `nonnegative` mask, batched Lawson-Hanson NNLS on
  the scaled normal equations with a warm-startable free set (each active-set step works on
  the rows still pending, about one host sync per step; the standard errors reuse each
  row's last free-block factor). Empty columns are pinned at 0 with
  infinite standard error; singular or non-finite rows return `NaN` and are flagged.
- `torchregress.models.MarginalContrastiveDensity`: Marginal Contrastive Discrimination
  (Meziani, Ndiaye & Riu 2022), `p(y|x) = p(y) r(x, y)` from an unconditional flow and a
  CNRE ratio classifier. Monte-Carlo-normalized `log_prob`, importance-resampled `sample`
  and an `effective_sample_size` diagnostic; works with `model_hpd_level` and
  `DensityEnsemble`.
- `NeuralRatioLoss(criterion="cnre", gamma=...)`: bias-free contrastive neural ratio
  estimation (Miller, Weniger & Forré 2022). An extra "independent" class fixes the
  normalisation, so the logit estimates `log p(x|theta) - log p(x)` exactly at any number
  of negatives; `neural_ratio_loss` gains `gamma`.
- `torchregress.ensemble.DensityEnsemble`: equal-weight mixture of independently trained
  conditional flows (or any head with `log_prob`/`sample`), with
  `entropy_decomposition()` returning total / aleatoric / epistemic (member mutual
  information) entropies.
- `torchregress.inference.WifiRatioEnsemble` and `MixtureFractionEstimate`: wifi
  ensembles (Benevedes & Thaler, PRD 112, 056024, 2025). Frequentist standard errors on
  learned log density ratios (convex weight fit over frozen members plus sandwich
  covariance) and on mixture fractions, with the ratio uncertainty propagated by
  Gong–Samaniego.
- `DensityEnsemble.fit_weights` / `log_prob_std`: maximum-likelihood mixture weights on
  held-out data with a sandwich covariance, giving standard errors on `log p(y|x)`.
- `torchregress.metrics.sample_hpd_level`, `sample_hpd_coverage`, `model_hpd_level`:
  multivariate highest-density-region calibration from predictive draws, testing the
  joint multi-target shape that per-dimension PIT cannot.
- `create_flow_model(flow_type="tarflow")` (`torchregress.losses.tarflow.TransformerFlow`):
  conditional transformer autoregressive flow after TarFlow (Zhai et al., ICML 2025) with
  STARFlow-style deep-shallow blocks (`n_layers=(4, 1, 1)`). A causal Transformer over a
  context token and the preceding targets parameterizes rational-quadratic splines
  (default) or affine maps. On a synthetic skewed copula its KL gap is about half of NSF's
  at 8 targets and a quarter at 16; on multimodal targets and for 2-4 targets NSF/MAF
  remain better and sample much faster (see the flow docs).
- Affine rungs of the dependence ladder: `IndependenceDependence(affine=True)` and
  `GaussianCopula(affine=True)` fit a per-target location and scale of the normal scores,
  `q(z) = N(m, D R D)` (names `affine_independence`, `affine_gaussian_copula`). The
  conditional and flow rungs can move and rescale the score marginals, so with globally
  biased or mis-scaled marginals they gained log score without modelling any dependence; a
  cheap affine rung now absorbs that miscalibration and the richer rungs are kept by
  `select_dependence` only for what they add beyond it. `JointRegressor(method="sklar")` fits
  independence, affine independence, Gaussian copula, affine Gaussian copula, conditional
  Gaussian copula and flow, and passes its batch size to the conditional and flow rungs.
- `JointPredictive.center(n_samples=512)`: a location summary that avoids sampling (the image
  of the latent origin when the predictive has a latent map, otherwise the mean, closed form
  for mixtures; wrappers combine the centers of what they wrap).
  `ScaleRecalibrator(..., about="mean" | "center")` takes its per-target scaling about either.

### Changed

- `JointDistributionalTTA`: `pseudo_label_rounds` defaults to 0, and rounds above 0
  need `augment_fn`. The rounds fitted the head to its own unperturbed predictions, which
  has zero gradient, so they changed nothing; the student now sees `augment_fn(x)` and
  the frozen model on `x` is the teacher. The SSA feature aligner no longer fits on the
  calibration labels, which were then reused for the conformal scores: it uses the
  calibration features alone, or `X_align_src` / `y_align_src` when given.
- `TeacherStudentTrainer.fit`: a loader that runs out is re-iterated (a shuffling
  `DataLoader` reshuffles) instead of `itertools.cycle` replaying the cached first pass.
- `NonExchangeableConformalRegressor.two_sided_coverage_bounds()` is removed, with the
  `weight_tv_gap_` and `max_weight_ratio_` attributes behind it. Its bound,
  `1 - alpha ∓ 2Δ` with Δ the spread of the weights around uniform, depends on the weights
  only and was wrong in both directions: (0.900, 0.910) when target coverage was 0.000
  (unchanged inputs, shifted residuals), and a mean lower bound of 0.135 under covariate
  shift with the true weights, where Tibshirani et al. (2019) guarantee at least 0.90
  (observed 0.912). `weight_diagnostics()` reports the effective sample size, the largest
  weight share and the distance from uniform, as diagnostics with no coverage claim.
  `JointDistributionalTTA` no longer reports `diagnostics["coverage_bounds"]`, and its
  docstring no longer claims Barber et al. (2023, Theorems 2–3) after adaptation. The
  module header and the `MultivariateScoreConformal` docstring now state the weighted
  guarantee that applies (Tibshirani et al. 2019; Lei & Candès 2021 for estimated weights).

- `zuko>=1.6` is a core dependency and the `flows` extra is gone. `torchregress.joint`
  reaches it through its default heads (`JointRegressor()`, `"sklar"`, `"flow"`), so a
  plain install could not fit the default estimator. The guarded imports and the
  "zuko not installed" skips are removed.
- Dependency floors lowered back to `torch>=2.13` and `numpy>=2.5`, as the 0.3.0
  notes state; the `2.14.1`/`2.5.4` floors were a same-day refresh, not an API need.
  Full suite on torch 2.13.0 matches torch 2.15.0 except three tight-tolerance
  numeric tests run with older numpy/scipy (scipy floor unchanged).
- `JointRegressor(method="auto")` mixes a heavy-tailed defensive component into its
  predictive, weight `defensive=0.001`: independent Student-t distributions with 3 degrees
  of freedom per target at the training median, scale 3 normalised MADs (training rows
  only). The log score of a row whose target is far outside what the heads learned is
  then bounded (in the harness, `joint_regression / mt_rf1` split 5 lost 15 nats per row on
  average to a few such rows), and every row costs at most `-log(1 - 0.001)`. On
  heavy-tailed targets (Student-t noise, 2 degrees of freedom, five draws) the mean test
  log score fell by 0.11 nats and the worst row from up to 600 nats to about 36; on
  Gaussian targets it rose by 0.001. `defensive=0` restores the previous predictive; a
  single named head has no defensive component unless asked. Over ten paired splits in the
  harness (`reports/joint_protocol_2026-11-29.md`, section 3.2): `mt_rf1` split 5 from 21.57
  to 6.12 nats, `joint_heavy_tail` -0.028 nats on every split, and +0.001 elsewhere.
- `viz.plot_joint_diagnostics`: the first panel draws the TARP coverage curve (Lemos et al.
  2023; references are other rows' observed targets, distances in units of each target's
  standard deviation) next to the HPD curve, under one DKW band, so predictives without a
  density (draws only, such as the energy head) get a joint coverage check too; the panel
  is titled "Joint coverage".
- `torchregress.joint` trains much faster on accelerators. On CUDA every training step
  of the heads, marginal engines and dependence rungs (loss, backward, clipping and the
  fused Adam/AdamW step) is captured once as a CUDA graph and replayed for each full
  batch; small networks were launch-bound (on an H100 MIG `1g.12gb` slice a Gaussian
  head's step took 5.4 ms, of which the GPU worked 0.4 ms). `JointRegressor(method)` on
  100,000 rows there, one copy, 40 epochs: Gaussian head 81.0 to 2.5 s, mixture head 76.7
  to 5.4 s, flow head 345 to 17 s, with the same validation and test log scores. On
  CUDA and MPS a step no longer waits for the device: each epoch's batch order is moved
  to the device once, and batches with a non-finite loss are skipped through the fused
  optimiser's `found_inf` flag instead of reading the loss on the host (MPS, Gaussian
  head on 200,000 rows: 1.87 to 0.69 ms per step at batch 256, 4.92 to 1.21 at 4,096).
  A step that cannot be captured trains eagerly (the Gaussian head with missing targets,
  whose factorisation retries with jitter). The CPU loop is unchanged. To make the steps
  capturable, `MixtureDensityLoss` builds its triangular indices on the device and
  finds the diagonal by arithmetic, caps component spreads without boolean indexing
  (same values and gradients), and keeps `max_std` on the device; `StudentTMixture`
  fills its degrees of freedom on the device; the quantile engine's levels are made on
  the device.
- The Sklar route of `JointRegressor` (`method="sklar"` and the Sklar member of `"auto"`)
  also offers a one-component marginal engine, `MixtureNetworkEngine(1)` (a
  heteroscedastic Gaussian per target, `marginal_scores_["gaussian"]`), next to the
  quantile and five-component engines; the larger held-out marginal log score still
  wins. At 32 targets the Sklar member chose mixture marginals that cost about 0.1
  nats per target (harness joint report, finding 6). On the harness designs (4,000
  training rows, seed 0, test rows) the one-component engine was 1.3 nats above the
  five-component one at 32 targets and 0.3 at 8, and lost on the skewed (by 0.08) and
  heavy-tailed (by 0.36 to the quantile engine) designs, where validation keeps the
  others. One more engine fit per Sklar fit.
- `JointRegressor(batch_size="auto")` (the default) shrinks the batch on small data: 256 is
  halved while an epoch would have fewer than 8 gradient steps, down to 16 (it already grew
  above 100,000 rows). Early stopping counts epochs, so with 300 training rows and batches of
  256 an epoch was two steps and a patience of 30 epochs was 60 steps: the heads stopped
  before their means were fitted, which showed as predicted centres twice as far off as a
  squared-error network's and as poor energy scores. On the harness's small real sets on
  CANFAR, three seeds (harness report, section 4.7): `mt_enb` (308 training rows, batch 32)
  log score 2.41 to 1.74 and energy score 1.38 to 0.81; `mt_jura` (145 rows, batch 16) 5.85 to
  5.64, second in every seed behind `cv=5`; in `density_parity` -2.81 to -3.16 (`mt_enb`),
  1.33 to 1.21 (`mt_jura`) and -2.75 to -3.10 (`energy_efficiency`), the best of 15 rows in
  every seed on all three. Fits take three to four times as long there (49 s against 19 s on
  `mt_enb`). Fitted models with fewer than about 2,000 training rows change; larger ones do
  not.
- `JointRegressor.predict` and `region` raise a `ValueError` for rows with `NaN` or infinite
  features, as `fit` does, naming how many rows; such a row used to get a `NaN` predictive
  without a word. Before `fit` they raise `RuntimeError("Call fit() first.")` (`predict` used
  to say "X must be [n, None]"). Shape errors print the shapes received, and a single row
  passed as a vector gets the hint to pass `X[None]`. `region(interest=...)` validates the
  indices (a `ValueError`, where an out-of-range index was a bare `IndexError`).
- `MixtureJoint.mean`, `center` and `covariance` (the moments of the stacked predictive of
  `JointRegressor()`) ask a member without closed forms for about `n_samples` times its
  weight draws (at least 32), not for `n_samples` each. With three flow copies and a Sklar
  member in the stack, every moment used to cost four times the draws of one sample of the
  mixture. The estimate from these stratified draws is still more precise than one from
  `n_samples` draws of the mixture (its variance leaves out the spread of the member means),
  and members with closed forms stay exact. Measured on a laptop for the default stack on
  4 targets and 300 rows: 3.5 s to 0.7 s for mean and covariance; error of the mean 0.035
  standard deviations, against 0.044 for 512 draws of the mixture and 0.015 for the previous
  512 draws per member. Seeded results that use these moments change within Monte Carlo
  error.
- Sampling is faster at many targets. The maps and distributions are the same (flow draws
  and mixture quantiles agree with the previous code to floating-point rounding). Monte
  Carlo moments are now drawn once per predictive instead of at every call, so a seeded
  result that uses them (a Mahalanobis or residual score of a predictive without closed-form
  moments, `ScaleRecalibrator` about the mean) can differ from earlier versions within Monte
  Carlo error. Three pieces, found by profiling the harness's `joint_regression`
  suite, where 98% of the evaluation time of `JointRegressor()` at 8 targets was the inverse
  of the autoregressive flow:
  - Flows built by `create_flow_model` (`"nsf"`, `"maf"`, `"bpf"`) invert each autoregressive
    layer with every conditioner unit and every target's univariate transform evaluated once,
    instead of zuko's `d` sweeps that each run the whole conditioner and rebuild all `d`
    transforms. Same map, parameters, masks and state-dict keys (one difference: a `nan` or
    `inf` input coordinate reaches only the coordinates that depend on it, where zuko's
    sweeps return the whole row as `nan`); conditioners that are not a plain masked MLP
    (residual blocks, a custom adjacency) keep zuko's inverse. One spline
    layer on 4,096 rows (context 128, hidden 128-128, CPU): 2.6 times faster at 8 targets,
    4.4 at 16, 6.8 at 32 (Bernstein flows 3.5, 6.5, 10.6; affine MAF 1.4, 1.6, 1.8).
  - `JointPredictive.mean` and `covariance` without a closed form are computed once per
    predictive object and sample size and reused (the same object returns the same moments,
    unless its draws carry gradients);
    asking for the covariance draws once for both. They were redrawn on every call, three
    times for one Mahalanobis score of a mixture. The draws still come from the caller's
    generators, so calibration and test predictives keep independent Monte Carlo noise and
    conformal guarantees are unchanged. Returned tensors are copies; draws that carry
    gradients are never kept; replacing or editing `SampleJoint.samples` drops its kept
    moments. `ScaleRecalibrator` keeps its fixed-seed moments apart from these, so its fit
    and transform do not depend on earlier calls. `ProjectedJoint` takes its moments from
    the predictive it projects.
  - `MixtureMarginals.icdf` / `from_normal_scores` (and `StudentTMixture.marginal_quantile`
    when every `df` is infinite) solve Gaussian mixtures with the range of the components'
    own quantiles as bracket and closed-form Gaussian CDF and density, instead of the
    Student-t bounds and incomplete-beta evaluation: 3.4 times faster on 200 rows x 256 draws
    x 32 targets x 5 components, identical output.

  Measured on a laptop CPU (4 threads) with the harness's evaluation of one row on 100 test
  and 1,000 calibration rows (six scores, volumes, interest regions): `JointRegressor()` at 8
  targets 532 s before, 58 s after; `JointRegressor("sklar")` with mixture marginals at 32
  targets 129 s with the first two changes, 39 s with all three.
- `JointRegressor(method="auto")` trains its flow head up to 32 targets (it stopped at 16,
  because of the cost of sampling, which the change above removes). On the harness design
  `joint_nuisance_d32` (32 targets, 4,000 rows, seed 0) the default goes from 10.6 to 3.3 nats
  from the oracle and from an energy score of 2.701 to 2.578 (oracle 2.561); the stack puts
  0.997 of its weight on the flow copies. It fits in 155 s instead of 51 s. Fitted models
  with 17 to 32 targets change; `method="flow"` never had a limit. Beyond 32 targets the flow
  head is still left out of `"auto"` (not measured).
- `JointRegressor(method="auto")` now trains three independently initialised copies of each
  network head (Gaussian, mixture, flow) and averages them with equal weights before
  stacking across head types: a deep ensemble (`n_members=None`: 3 for `"auto"`, 1 for a
  single named head; set `n_members=1` for the old behaviour). The first full-size harness
  run had the library's own 3-flow `DensityEnsemble` ahead of the stacked default on every
  dataset. Measured on three harness designs with known densities (4,000 rows, one seed):
  test log-score gap to the oracle 0.26, 0.37, 0.41 nats with one copy and 0.21, 0.30, 0.33
  with three (flow head alone 0.38, 0.45, 0.58 against 0.25, 0.34, 0.42; mixture head 0.37,
  0.49, 0.78 against 0.31, 0.41, 0.52), for two to three times the fit time (13 to 19 s
  against 27 to 41 s on a laptop CPU).
- `JointRegressor` holds out less by default: `val_fraction=0.1`, `recal_fraction=0.05`,
  `conformal_fraction=0.1` (were 0.15, 0.10, 0.15), so 75% of the rows train the heads instead
  of 60%. Measured on three harness designs with known densities (4,000 rows, two seeds), the
  test log-score gap to the oracle fell by 0.02 to 0.12 nats for the Gaussian and mixture
  heads on every design, and region coverage was unchanged within its sampling noise. The
  first full-size harness run had shown a hand-written Gaussian MLP trained on 85% of the rows
  ahead of the library's Gaussian head (0.33 against 0.41 nats).
- `JointRegressor(method="sklar")` and the Sklar member of `method="auto"` with
  `marginals=None` now fit both built-in marginal engines (`QuantileNetworkEngine`,
  `MixtureNetworkEngine` with `n_components` components) once on the training rows and keep
  the one with the larger mean held-out sum of marginal log densities on the complete
  validation rows (`marginal_scores_`, `marginal_engine_`); only that engine is cross-fitted
  for the normal scores. Fitted numbers move: on the joint comparison example the mixture
  engine is chosen, the Sklar test NLL gap to the oracle goes from 0.569 to 0.560 nats and the
  stacked default's from 0.146 to 0.143. A user-supplied `marginals=` engine is used as before.
- The diagnostics of `torchregress.joint` (`prerank_histograms`, `nees_consistency`,
  `hpd_calibration`, `coverage_by_mask`, `worst_slab_coverage`, `conditional_coverage_gap`,
  `dependence_error`) accept NumPy arrays and lists as well as tensors, like the rest of the
  joint API.
- `JointRegressor` recalibrates its per-target scale about `center()` instead of the
  Monte Carlo mean, so `predict(X).log_prob(Y)` on a flow or stacked predictive no longer
  draws samples. Measured on one laptop CPU run (4 threads, d = 4, 2,000 test rows, flow
  head): scoring 5.9 s to 0.03 s, `region(...).contains(...)` 17.7 s to 5.9 s, fit of a
  5-epoch flow 5.7 s to 0.9 s.
- `JointRegressor(batch_size="auto", max_holdout=20_000)` (new defaults; attribute
  `batch_size_`): each held-out split is capped at `max_holdout` rows, so with a million
  rows 94% train the heads instead of 60%, and the batch size grows from 256 up to 4096 so
  that an epoch stays under about 400 steps. Behaviour is unchanged below about 100,000
  training rows.
- `plot_corner_plot` draws the 68% and 95% mass contours by default (it drew the 39.3% and
  86.5% "sigma" levels before; pass `level_convention="sigma"` for those). Default colours
  and target names changed; every existing argument keeps its meaning.

- `MixtureDensityLoss` evaluates its log density, moments and samples through
  `StudentTMixture`. The diagonal and full log densities no longer add `eps` to the
  (already `min_std`-floored) scales, so Gaussian NLLs change by `O(eps / min_std)`; the
  private `_log_prob_diagonal`, `_log_prob_full` and `_component_marginal_std` are removed.
  `NoiseAwareDensityLoss` uses its analytic diagonal-MDN shortcuts only for Gaussian
  components.
- `MixtureDensityLoss.forward(mask=...)` with a per-feature mask uses the exact marginal
  NLL of each row's observed features (rows with none are dropped) instead of dropping
  every partially labelled row; masked target entries may be NaN. Per-feature `weights`
  are averaged over each row's observed features.
- `MixtureDensityLoss.predict_interval` returns exact marginal quantiles
  (`StudentTMixture.marginal_quantile`) instead of Monte Carlo estimates from 10,000 draws;
  `n_samples` is accepted and ignored.
- `solve_normal_equations` does less work per call, with bit-identical results (6,144
  randomized cases, both dtypes, all flags): the non-negative solve's standard errors reuse
  each row's last free-block Cholesky factor instead of factorising every final free block
  again; the ridged factorisation runs only for the rows whose plain one failed (on the CPU;
  on an accelerator both are still computed, without a host sync); active-set steps on every
  row skip the gathers, and the empty-column and non-finite-row handling are skipped on the
  CPU when no row needs them. Per call, 2 threads, `n` 6-20 with 4-16 constrained: 0.55-0.70x
  the previous time at `B = 1`, 0.6-0.95x at `B = 8-512`; the unconstrained solve 0.5-0.6x.
  uspm's S1 refine (one object per call) takes 0.88x the time it took with the previous version.
  `tools/benchmark_normal_equations.py` measures it (`--uspm-reference` also times uspm's
  former `nnls_normal`); `scripts/check_uspm_irls_parity.py` now compares against uspm's
  pre-adoption implementation frozen in `scripts/uspm_b461f8f_reference.py`.
- `NormalizingFlowLoss.sample` draws large requests in blocks of at most 8192 draws
  (contexts x samples) and frees each block's inverse-transform garbage before the next.
  Results follow the same distribution; requests up to 8192 draws are unchanged
  bit for bit. 51,200 NSF draws at 16 targets went from 84 s to 33 s.

### Deprecated

- `NonExchangeableConformalRegressor` warns with `DeprecationWarning` and is removed in
  0.5. `calibration.DriftRobustConformal(alpha)` at zero budget gives the same weighted
  thresholds bit for bit (tested).

### Fixed

- Pre-release review of the unreleased code (no released behaviour changes):
  `ReportedMeasurement` with an interim prior narrower than the placeholder width of rows
  without a report no longer sends NaN gradients through the masked rows;
  `label_scores` includes a `rate_net`'s context-dependent failure rate in PIT, CRPS and
  `z`; `ratios_from_class_probs` clips probabilities to `[1e-12, 1]` so exact zeros give
  positive, finite ratios; `TeacherStudentTrainer.fit` accepts loaders without `len()` in
  its default mode again; `JointDistributionalTTA` with `X_align_src` maps the calibration
  features into the same aligned frame as the target (weight ESS 8.6 → 200 of 400 on a
  no-shift check) and checks `y_align_src` rows; `OutlierMixtureMeasurement` refuses a
  half-given uniform range; latent float floors use the dtype's smallest normal number
  (`1e-300` was 0 in float32), and `mixture_moments` returns `nan` skewness and kurtosis
  for zero-variance rows; `source_holdout_scores` broadcasts a per-row predictive over
  `[N, D]` labels; `ReportedDistribution.to(device)` moves its mask.
- Training in `torchregress.joint` raises when the validation loss is not finite in any
  epoch, instead of silently restoring the untrained weights.
- The joint recalibrators (`MarginalRecalibrator`, `LatentRecalibrator`,
  `latent_calibration_error`), the diagnostics, `plot_joint_diagnostics`,
  `RatioPosterior.sample` and conformal region draws run on MPS: their float64 work is
  done on the CPU. Each float64 copy moves first, then casts, because a single
  `.to(device="cpu", dtype=torch.float64)` of a strided MPS view returns wrong values on
  torch 2.14 (zeros for a `diagonal()`); `VIR` and `GroupDRO` had the same copy.
- `MarginalRatioEstimator.posterior` reads `[M, P]` draws in parameter order for a
  marginal over all parameters in another order, such as `(1, 0)`.
- `EstimatingEquationPPI.fit(method="one_step")` reports `converged` from the tolerance
  (a second step would not move) rather than always `True`.
- `LatentRecalibrator.transform` no longer draws a sample (and moves the global RNG) to
  learn the dtype and device.
- `torchregress.joint` copies column-major inputs (a polars frame) to row-major, so a
  frame and the same array give the same fit to the last bit on every BLAS.
- The Sklar route scores its marginal engines in chunks of 65,536 rows: a fold of a
  10^7-row fit ran a 12 GB GPU out of memory in one `normal_scores` call.
- Removed the class-level defaults kept for pickles from before `max_std` and the
  mixture mean range existed.

- `MahalanobisScore` with missing targets scores the observed quadratic form on the
  $\chi^2_{|O|}$ log survival function, $-\log(1 - F_{\chi^2_{|O|}})$, instead of the CDF
  itself. The CDF rounded to exactly 1 for distant rows in float32, so an over-confident
  head tied its calibration scores and its masked region was the whole space (harness
  image report, finding 8: the energy head on Galaxy Zoo, threshold exactly 1.0 with 11 to
  23% of calibration scores tied). The new scale orders rows the same way, is computed in
  double precision with an asymptotic tail (relative error below 4e-8 against 400-digit
  arithmetic up to $q = 10^5$, $k \le 128$), and keeps distinct values far out. Thresholds of
  regions calibrated with a mask change scale (no longer in $[0, 1]$); coverage and regions
  of rows that did not saturate do not change.
- `JointRegressor(max_epochs=..., patience=...)` now also bounds the network dependence rungs
  of the Sklar route (conditional Gaussian copula, mixture and flow dependence), which kept
  their own 200 to 300 epochs whatever the estimator's budget: with `max_epochs=12` on
  200,000 rows they ran 104 and 135 epochs and took three quarters of the fit. Each rung keeps
  its own budget when the estimator's is larger, so default fits do not change.
- `JointConformal` regions calibrated with missing targets (`calibrate(..., mask=)`) by
  `DensityScore` or `MaxResidualScore` were used as they were for complete rows. Those scores
  grow with the number of observed targets (a negative log density gains about 1.4 nats per
  standard-normal target; a maximum over more targets is larger), so the threshold was too
  small: with a correct five-target Gaussian predictive and half the calibration targets
  missing, the 90% region covered 33% (density) and 84% (max residual) of complete test rows,
  and `log_volume`, `sample` and `bounding_box` described that set. Such a region now answers
  `contains(y, mask=...)` only and raises for the complete-row uses
  (`JointRegion.covers_complete_rows` is `False`; scores declare `mask_comparable`).
  `MahalanobisScore` puts every pattern on the chi-square scale and is unchanged (0.913).
  `JointRegressor.region` was not affected: it calibrates complete rows separately.
- `JointRegressor.fit`: a target with fewer than two observed values among the training rows
  was standardised with mean 0 and spread 1e-6, a point mass at 0 in data units wherever
  the data were (validation log score -5e12 in one example). It is now a `ValueError` that
  names the target and its count.
- `JointRegressor` with inputs or a model on an accelerator: `fit` crashed on tensors that
  live on CUDA or MPS (the split indexed them with CPU indices), and a model fitted that way
  could not predict from CPU arrays. The split, the statistics and the kept rows now live on
  the CPU. On MPS, `method="auto"` and `"sklar"` could not fit at all (float64 casts on the
  device; `ndtri` and `log_ndtr` are not implemented there): the casts happen on the CPU and
  the two functions fall back to the CPU for MPS tensors
  (`utils.distributions.normal_icdf`, `normal_log_cdf`). Every method now fits, samples,
  scores and builds regions on MPS, also with `location="mse"` and `cv`.
- `JointRegressor.calibrate` and `fit(cv=...)` kept the caller's `X` array itself; the
  conformal scores are computed at the first `region()` call, so changing the array in
  between changed the calibration. They keep a copy.
- Refitting a `JointRegressor` left the dependence model, marginal engine and their scores
  of the previous fit when the new fit has no Sklar head (`dependence_`, `n_parameters_`).
- `MahalanobisScore` with a mask raised "total covariance must have a positive finite
  diagonal" for a row whose covariance is singular (a target that is constant in the draws,
  fewer draws than targets), where the unmasked path adds jitter. Both paths now use the
  same jittered matrix.
- `MaxResidualScore`: a target with zero predicted spread and zero residual gave 0/0, counted
  as `+inf`, so every calibration score was infinite and the region was the whole space. It
  now contributes 0 (and `+inf` when the residual is not zero).
- `JointConformal.region` accepted a predictive with another number of targets than the
  calibration and returned a region with a meaningless threshold; it raises. An infinite
  test weight gives a `+inf` threshold (the limit of large finite weights) instead of an
  error from the quantile helper.
- `JointRegressor`: absurd draws from mixture components of small weight. The mixture head
  and the mixture marginal engine put no upper limit on a component's spread or on how far
  its mean could sit from the data, and the likelihood hardly penalises a low-weight
  component for either. On the harness job `density_parity / mt_rf1` (8 targets, three seeds)
  the default had the best log score of 16 rows in every seed but an energy score of 6.63 in
  seed 2, against 0.09 in the other two: one stacked mixture copy gave draws 17,000 standard
  deviations out on a test row. Both now bound each component by the range of the training
  targets: no mean further than 1.25 times the largest standardised target (between 5 and 25
  standard deviations, as for the flow's spline domain) and no average variance beyond that
  squared (`MixtureDensityLoss(max_std=...)`); the engine uses each target's own range. On
  that job the energy scores become 0.091, 0.090 and 0.086, the share of rows with a draw
  beyond 1,000 standard deviations goes from 0.1-0.2% to zero, and the log scores from
  -17.75, -17.31, -18.03 to -17.54, -17.51, -17.69 (still the best row in every seed); the
  fits took 330 to 470 s against 290 to 350 s. Fitted mixture heads change wherever a
  component was beyond the bounds, which
  includes ordinary data: the guide's posterior example moves from a KL of 0.069 to 0.067
  (± 0.008), the comparison example's stacked row by 0.0005 nats.
- Seeded blocks inside `torchregress.joint` (`JointRegressor.fit`, `ScaleRecalibrator.fit`
  and `transform`) restore the MPS generator as well as the CPU and CUDA ones. On a Mac with
  MPS they left it reset to the block's seed, so the caller's next MPS draws repeated.
- `JointRegressor` clamps every feature to the range of its training rows before it enters
  the networks (`clip_features=True`, the default; `False` restores the old behaviour). On the
  river-flow set `mt_rf1` one test row has a feature 178 standard deviations out, and its log
  density was -1.4e11 under the Gaussian head, which made the mean log score meaningless for
  every head. With the clamp (seed 0, 1,000 test rows): Gaussian 11.1 nats, mixture 9.7 (was
  30.4), flow 8.9 (13.1), Sklar 7.0 (54.0), against 10.1 for the harness's 3-flow ensemble;
  regions cover 0.91 to 0.93. Rows inside the training range are untouched, and the clamp is
  applied to calibration and test rows alike.
- `GaussianJoint.from_covariance`, `from_low_rank`, `marginal`, `condition` and
  `MahalanobisScore` factorise through the jittered Cholesky of the package, so a covariance
  that is positive definite only up to float32 rounding (condition numbers of 1e7 and beyond
  on `mt_rf1`) no longer raises `linalg.cholesky: not positive-definite`. `JointRegressor()`
  and its Gaussian head failed that way in the full-size harness run.
- `SampleMarginals` no longer uses every draw as a quantile knot: a density built from single
  spacings is too low by `1 - gamma` = 0.42 nats per target on average, whatever the number
  of draws (measured -0.40 to -0.44 for 50, 200 and 1,000 Gaussian draws). The default keeps
  `round(2 sqrt(S))` evenly spaced order statistics (`n_knots="auto"`; measured -0.16, -0.08
  and -0.04); `n_knots="all"` restores the old grid, whose CDF and draws were never affected.
  Found in the harness, where the sample-marginals row sat 1.3 nats above the quantile grid it
  was drawn from on three targets.
- `QuantileMarginals`, `SampleMarginals` and `BinnedMarginals`: the exponential tail scales
  are floored at `tail_floor` (default 0.5) times the scale of a Gaussian tail matched to the
  interquartile range. Outer knots that almost coincide (noisy extreme quantiles, two close
  order statistics, a narrow outermost bin) gave a tail scale near zero, hence log densities
  of -100 and below just outside the grid. Found in the first full-size harness run, where
  the quantile-grid ladder rows had a log-score gap of 1.3 to 1.7 nats with a standard error
  of 0.38 on one design; with the floor the mean marginal log density on that design goes
  from -1.57 +/- 0.09 to -1.40 +/- 0.04 and the worst row from -129 to -16. `tail_floor=0`
  restores the old tails.
- `metrics.energy_score`: the distance to the observation is `torch.linalg.vector_norm`, whose
  gradient is zero where a draw equals the observation; the square root of a sum of squares
  gave a NaN gradient there, which a float32 generator trained by the score hits within a few
  hundred steps. Values are unchanged.
- `maximize_score` / `profile_interval`: the projected-Newton step diagonalised every active
  row-start's Hessian in one `torch.linalg.eigh` call; on CUDA the batched solver's workspace
  grows with the batch (6M row-starts asked for 253 GiB). Batches are now split into chunks of
  8192 matrices (results unchanged).
- `NormalizingFlowLoss` spline-range warning identified spline flows by searching the class
  name for "nsf", which also matched "TransformerFlow"; it now checks for zuko's NSF or a
  `tail_bound` attribute.
- `test_large_df_tends_to_gaussian` failed for about 4% of global RNG states: at
  `df = 1e12` the test's own subtraction of two log densities has an absolute error of
  `df * eps * |log p|` (about 2e-3); its tolerance now includes that bound.
- `test_recommended_tail_bound_is_data_range_with_margin_clipped` used an unseeded
  `torch.randn(500)` and failed for about 1.6% of global RNG states; the input is now seeded.
- Docs: corrected author lists for Miller, Weniger & Forré (CNRE) and Elsharkawy & Kahn;
  added a survey of contrastive/ratio flow methods to `docs/losses/flow_research.md`.

## [0.3.0] - 2026-11-04

Bug fixes, performance of existing code, docs, and harness parity on top of the
0.3.0b1 API cut. Three method families landed after the beta and ship in 0.3.0
(see *Added*).

### Added

- Multi-source regression: `MarginalizedMultiSourceGaussianNLLLoss` and
  `PackedObservations` (joint NLL over all noisy measurements of one shared
  Gaussian latent, linearized observation maps, full measurement covariance,
  masked missing dimensions), `RobustMultiSourceGaussianNLLLoss`, and
  `GaussianLatentForwardObservationNLLLoss` (quadrature through a nonlinear
  forward map). Calibration heads `CommonScaleSplineHead`,
  `RelativeSurveySplineHead`, `ConditionBiasHead` and
  `bspline_basis_with_derivative`. Docs: `docs/losses/multisource.md`.
- `torchregress.models.GaussianCopulaSplineHead`: a conditional joint spline
  flow (full-covariance Gaussian followed by per-coordinate monotone
  rational-quadratic splines) with exact marginalization of missing
  coordinates. Requires the `flows` extra.
- `PoissonGaussianLoss` (registry key `"poisson_gaussian"`): NLL of Poisson shot
  noise convolved with Gaussian read noise, `y = g K + b + eps`, with fixed or
  learnable gain, offset and read-noise variance. Finite support with
  `tail_sigma` and renormalisation, an observation-conditioned window for
  outliers, chunked evaluation and analytic gradients (ported from torchsky).
  Docs: `docs/losses/poisson_gaussian.md`.

### Changed

- Performance: `GaussianCopulaSplineHead.intrinsic_log_prob` and `observed_log_prob`
  no longer loop in Python over distinct missingness patterns. The exact observed-subvector
  Gaussian marginal is computed for the whole batch with one batched Cholesky of
  `diag(m) L Lᵀ diag(m) + diag(1 - m)`; fully observed batches use the predicted Cholesky
  factor `L` directly (no `L Lᵀ` re-factorisation). Input checks are read back in one
  device-to-host copy. Results and gradients match the per-pattern implementation to
  float64 round-off. CPU, batch 2048, forward+backward: D=12 with random missingness
  (≈1090 patterns) 1.43 → 0.07 s/step; D=6 0.09 → 0.04 s/step.

- Performance: `MarginalizedMultiSourceGaussianNLLLoss` and
  `RobustMultiSourceGaussianNLLLoss` now score all objects as one padded batch.
  They use batched Cholesky and triangular solves, so there is no per-object
  Python loop and no per-object host synchronization. Unobserved slots are
  decoupled unit-variance coordinates with zero residual and zero Jacobian, so
  they contribute nothing. The robust mixture scores each inlier/outlier
  assignment for the whole batch and takes a batched `logsumexp`. Values and
  gradients match the previous object-by-object code (float64: values within
  2e-15 relative, gradients within 1e-11 relative). On CPU with float64,
  50k objects, 12 slots and D=3, forward plus backward runs at about 1.6e5
  objects/s, up from 1.0e3 (`auto`). The robust variant runs at 1.7e4
  objects/s, up from 70. Inputs are validated once per batch. If a batch has
  several different errors, the first failing check type is reported. Checks
  are no longer reported per object. `last_diagnostics` is now a read-only
  mapping that is copied to Python lists only when it is read. Timing script:
  `python -m tools.benchmark_multisource`.

- Performance: `SkewTLoss` / `skew_t_nll` no longer synchronise with the host
  on accelerators. The Student-t CDF in the skew-t density evaluated its
  incomplete-beta continued fraction with an early-exit Lentz loop that read a
  convergence flag back to the host every term (on CUDA ~1,500 kernel launches
  and ~17 device-to-host reads per training step, and no CUDA-graph capture).
  Off the CPU the same continued fraction is now evaluated at a fixed depth
  (63 Lentz iterations; the early-exit loop never needs more than ~70 for
  dof ≤ 1e10) as a binary-tree product of its 2×2 recurrence matrices, with no
  value-dependent control flow, so training steps can be captured and
  replayed as CUDA graphs. The CPU keeps the early-exit loop (faster there,
  unchanged numerics). Values and gradients match the early-exit evaluation
  to float64 round-off (≤1e-12 relative for dof ≤ 1e3) and scipy's
  `t.logcdf` to 1e-10 relative over dof 1+1e-6 … 1e3. H100 MIG 1g.12gb, MLP +
  `SkewTLoss` Adam step, batch 4096: 42.8 ms eager → 31.4 ms eager, 2.2 ms
  as a CUDA graph (batch 1024: 34.4 → 28.8 / 1.4 ms). Timing script:
  `python tools/benchmark_skew_t.py --device cuda`.
- Renamed `PoissonGaussianMixtureLoss` to `PoissonGaussianContaminationMixtureLoss`
  (registry key `"poisson_gaussian_contamination_mixture"`) and
  `EnhancedPoissonGaussianMixtureLoss` to
  `EnhancedPoissonGaussianContaminationMixtureLoss`
  (`"enhanced_poisson_gaussian_contamination_mixture"`), with matching config
  dataclasses (`PoissonGaussianContaminationMixtureConfig`,
  `EnhancedPoissonGaussianContaminationMixtureConfig`). They compute
  `w*Pois + (1-w)*N` with a shared rate, not the detector convolution
  (`PoissonGaussianLoss`). Behaviour is unchanged. The example is now
  `examples/poisson_gaussian_contamination_mixture_demo.py`.
  `PoissonGaussianLikelihoodRatioLoss` is unchanged: it is not a mixture.
- Examples: each synthetic / real-data pair is one script with
  `--dataset {synthetic,diabetes}` (causal, censored, EIV, multimodal,
  noisy-label, OOD selective prediction, ordinal, uncertain ground truth); the
  `*_realdata_comparison.py` files are gone. Overlapping demos are one script per
  topic: `loss_comparison.py --suite`, `conformal_regression_example.py --mode`,
  `contrastive_flow_parameter_estimation.py --mode`, `count_regression_demo.py
  --family` (replaces the Poisson and Tweedie demos),
  `test_time_bayesian_linear_head_demo.py --mode`,
  `gaussian_wasserstein_bound_demo.py --mode`. Summary JSON values are unchanged.
- The `external_comparison_*` examples (MAPIE, crepes, torchcp, BoTorch,
  scikit-learn) moved to torchregress-harness suites, and
  `examples/benchmarks/self_agreement_higgs_ood.py` to torchregress-research.
- Density-conformal calibration and prediction stream over rows, so peak memory
  no longer grows with the split size (1M+ rows on CPU or GPU):
  - `ConformalizedDensity` / `ContrastiveFlowConformal` evaluate the density in
    chunks of at most `chunk_size` (new keyword-only argument, default 131072)
    `(context, y)` pairs in `calibrate`, `calibrate_log_prob` and `contains`.
    Scalar `predict_interval` evaluates `chunk_size // grid_size` contexts per
    density call instead of one Python iteration per row (about 8x faster on
    2000 rows with a small NSF on CPU). Results are identical for row-wise
    densities.
  - `WaldoDensityConformal` calls `sample_fn` on row chunks (new keyword-only
    `chunk_size`, default `2**20 // n_samples` rows) and computes moments and
    Wald scores per chunk. A split that fits in one chunk gives bit-identical
    results for a fixed seed; with several chunks a sampler that draws one
    `[S, N, D]` noise block consumes the generator in a different order, so
    thresholds differ by Monte Carlo error only (same score distribution).
  - `WaldoPosteriorCalibrator` computes sample moments and scores per row chunk
    (new keyword-only `chunk_size`), without a second `[N, S, D]` temporary.
    Results are unchanged.
  - `WaldoConformal.predict_interval` is vectorised over rows (shared grid and
    critical values, no per-row Python loop or host sync; about 100x faster on
    20000 rows) and `WaldoConformal.predict_region` processes rows in bounded
    chunks. Outputs are unchanged.
  - The grid level-set search shared by `CTI`, `SLSConformal` and
    `ConformalizedDensity` no longer synchronises with the device.
  - `tools/benchmark_conformal_streaming.py` times these paths at realistic
    sizes (`--device cuda` for GPU).
- Performance: `crps_from_binned_cdf` is computed in closed form for all rows
  and bins at once (target clipped to each bin, float64, row chunks of bounded
  memory) instead of a Python loop over rows and bins, on the device of the
  first tensor argument. Return types are unchanged (float for `mean`/`sum`,
  NumPy array for `none`). Agrees with the loop to 2e-15; 1e5 rows x 64 bins on
  CPU: 119 s -> 0.11 s (1e6 rows: 1.2 s).
- Memory: `neighbour_target_gap`, `target_ordering`, `frozen_readout_metrics`
  and `representation_geometry_report` no longer build N x N (or N_test x
  N_train) distance matrices: k-NN and pair distances are computed in row
  chunks (O(chunk * N) memory) on the input's device, and tensors with
  `requires_grad` are accepted. `target_ordering` keeps its rule (all pairs
  when N(N-1)/2 <= `max_pairs`, else `max_pairs` seeded random pairs) and gives
  bit-identical values. N = 1e5, D = 16 now runs on CPU in about 25 s; before,
  the gap alone needed an 80 GB distance matrix.
- `FTTransformer` (and `AutoregressiveTimeLayer`) build their `norm_first`
  encoders with `enable_nested_tensor=False`, which silences the PyTorch
  warning on every construction. Behaviour is unchanged.

### Fixed

- `VIRRegressor` training is stable again across seeds, platforms and torch
  versions. The `kl_weight` latent regulariser averaged
  `KL(q(z|x) || N(0, I))` over the latent dimensions instead of summing them,
  so it was `latent_dim` times weaker than documented. Without a scale anchor,
  the label-smoothing recolouring let the encoder expand the latent scale every
  epoch (latent and gradient norms grew roughly 100x). Late epochs then became
  chaotic and tail error regressed on some seeds, for example in the pip/torch
  2.15 CI job. The KL is now summed over latent dimensions and averaged over
  the batch; the default weight is unchanged.
- `create_flow_model(flow_type="maf")` and the affine-coupling types
  (`"realnvp"`/`"cinn"`/`"nice"`) no longer produce exploding samples. A far-tail
  base draw could give an out-of-range coordinate; the ReLU conditioner then
  extrapolated to a huge shift and a saturated tiny scale (zuko's affine layer
  allows `|log s| < 6.9`, a 1000x stretch per layer), and the inverse pass
  cascaded geometrically over coordinates and layers. On
  `synthetic_multitarget_big` (density_parity, seed 1, GPU) the MAF had a sound
  NLL (0.957) but finite samples up to 2.4e12 and CRPS 1.3e4; all three seeds
  showed the same tail on larger draws, and so does zuko's MAF used through sbi.
  The affine flows keep zuko's layout and state-dict keys but bound each layer's
  log-scale softly by 3 (`slope=exp(-3)`, overridable with `slope=`) and feed the
  conditioners `x / sqrt(1 + (x / B)^2)` with `B = 10` (standardized units;
  `bound=` sets `B`). Both directions use the same conditioner, so the flows
  remain exact bijections with exact `log_prob`. **Outputs change**: newly
  trained MAF/RealNVP/cINN flows differ, and existing checkpoints load unchanged
  but evaluate under the new layers (pass `slope=1e-3` and a very large `bound`
  to reproduce the old map). `bound` is now accepted for `"maf"` and the
  affine-coupling types as the conditioner clip half-width.
- Sampling a normalizing flow (`NormalizingFlowLoss.sample` and everything built on it:
  `ContrastiveFlowLoss`, `quantile`/`cdf`, WALDO sample functions) and the spline
  inverse of `GaussianCopulaSplineHead.intrinsic_log_prob` / `observed_log_prob` no
  longer strand tensors in reference cycles. torch's `Transform.inv` caches its
  inverse with a strong reference, so every zuko inverse pass left a
  `transform <-> inverse` cycle holding its spline parameters (about 11 KiB per
  6-D NSF draw) until Python's object-count-driven GC ran; on CUDA chunked
  sampling of a few hundred thousand draws ran an 11 GiB device out of memory.
  The young generation is now collected after each call; results are unchanged.
- Medians follow the textbook (NumPy/SciPy) convention, averaging the two
  middle values for even counts, instead of `torch.median`'s lower middle value:
  `neighbour_target_gap`, the `*_NMAD` entries of `frozen_readout_metrics`,
  `calculate_mad` (and so `reweight_fixed_predictions(variance_type="robust")`),
  the masked `scale="mad"` estimate of `iteratively_reweighted_fit`, the
  `VarianceTemperatureScaler` `clip` centre/MAD and variance median,
  `BalancedMSEBMC`'s robust scale and fitted median, `RepresentationShiftInflator`'s
  reference scale, the median-heuristic bandwidths of `random_fourier_features`
  and the test-time Bayesian head, and the MC-sample centre in `conformal.py`.
  Results move slightly for even-sized inputs.
  `neighbour_target_gap`'s docstring now says what it computes: the median over
  points of the mean absolute target difference to the k nearest neighbours.
- MAD-to-sigma consistency constant is `1 / Phi^-1(0.75) = 1.482602218505602`
  instead of the rounded `1.4826` everywhere (`MedianAbsoluteDeviation`,
  `median_absolute_deviation`, `NormalizedMedianAbsoluteDeviation`, representation
  `nmad` and readout NMAD, IRLS robust scales, `BalancedMSEBMC` robust scale,
  `VarianceTemperatureScaler` `clip`).
- `PoissonGaussianMixtureLoss` and `EnhancedPoissonGaussianMixtureLoss` docs
  and docstrings described the shot-plus-read-noise convolution and cited
  Seifert et al. (2023), which uses it. They compute a two-component mixture;
  the docs now say so, report its low-count bias, and point to
  `PoissonGaussianLoss`. Behaviour is unchanged.
- Examples whose real-data track never seeded the global RNG (censored, uncertain
  ground truth) now do, so their Diabetes results are reproducible.
- `WaldoConformal` (and `WaldoPosteriorCalibrator` / `WaldoDensityConformal`,
  which use it) set the Wald threshold with an interpolated `torch.quantile`
  instead of the finite-sample order statistic `ceil((n+1)(1-alpha))`, so
  regions under-covered (0.882 vs 0.90 nominal at n=50 over 2000 repeats; now
  0.9075). Global, per-bin and `WaldoCriticalValueRegressor` thresholds all use
  `finite_sample_quantile`. A bin with too few points for `alpha` has an
  infinite threshold, and the interpolated critical value next to it is `+inf`
  instead of `nan`. Found by the torchregress-harness multivariate rows.
- `probability_integral_transform(return_histogram=True)` raised on CUDA tensors
  (`torch.histogram` has no CUDA kernel); it now bins with bucketize/bincount
  under the same convention.
- `ConformalLoss` no longer swallows unknown keyword arguments (including the
  removed `debias`). Docs and tests that still advertised the no-op are gone.
- Removed the thin `PredictiveBatch.from_density` / `from_samples` constructors
  (use the dataclass fields directly).
- Removed the identity factory `create_mdn_loss` (use `MixtureDensityLoss`).
- `WaldoDensityConformal` and `WaldoPosteriorCalibrator` with
  `covariance_type="diagonal"` raised a shape error for multi-target samples
  (they passed the full sample covariance). They now use the per-target sample
  variances.
- `GaussianLatentForwardObservationNLLLoss` placed its Gauss–Hermite nodes on
  the latent prior, so it was badly wrong when the observation noise is narrow
  relative to the latent spread pushed through the map, even for a linear map
  (harness repro: -0.30, +0.47, -0.10 nats at Q=64, 128, 256; up to hundreds of
  nats on synthetic SNR 7-50 fluxes at Q=32). It now uses adaptive
  Gauss–Hermite quadrature: a fixed number of derivative-free bracketing and
  parabolic passes on `[N,Q]` node grids centre and scale the rule on the
  integrand's peak. The centre and scale are a stop-gradient change of
  variables, there are no host syncs, and it runs under `torch.inference_mode`.
  The rule is exact for linear maps at any order of 3 or more, and the
  synthetic flux grid's maximum error at Q=32 drops to 2e-7 nats. The map is
  now called several times per forward (once per pass without autograd), so it
  must be deterministic and side-effect free. Forward cost at equal order is
  about 2.5-5x on CPU, but Q=16 now beats the old Q=256. The quadrature
  constants are no longer float64 buffers: they are converted to the input
  device and dtype at use, so `.to("mps")` works. They no longer appear in
  `state_dict()`.

## [0.3.0b1] - 2026-10-26

API cut. One public name per behavior.

### Removed

- Compatibility aliases: `MDNLoss` (use `MixtureDensityLoss`), `ExpectileCrossover`, `QuantileCrossover`, `AsymmetricLeastSquaresLoss`, `CORALLoss` (use `CumulativeLinkLoss`; `CORALHead` is unchanged), `JackknifePlus` (use `CVPlus`; leave-one-out is `K = n`), `SelfAgreementTrainer` (use `TeacherStudentTrainer`), `iteratively_reweighted_least_squares` (use `reweight_fixed_predictions` or `iteratively_reweighted_fit`), `RepresentationShiftCalibrator`, `SignificantSubspaceAligner`, `prediction_interval_coverage`, `MeanIntervalWidth`.
- Torchmetrics re-exports and the calibration-metric re-exports from `torchregress.metrics`. Calibration metrics are `torchregress.calibration` only.
- The ignored `debias` argument on `CQR`, `UACQR`, and `ConformalLoss`.
- `utils.quantile.quantile_loss` is `pinball_residual`. `fetch_openml_regression_with_sklearn_fallback` is `fetch_openml_regression`.
- Registry keys `"als"` and `"coral"`.

### Added
- True noise-adaptive Balanced MSE (`BalancedMSEBMC`, `balanced_mse_bmc_loss`;
  Ren et al., CVPR 2022) with fitted label prior and target-noise scale; this is
  distinct from the historical inverse-bin-frequency `BalancedMSELoss`.
- RankSim ranking-similarity regularizer (`RankSimLoss`, `rank_sim_regularizer`;
  Gong et al., ICML 2022) for representation-level imbalanced regression, with
  a blackbox-interpolation gradient and composition with task losses.
- Variational Imbalanced Regression (`VIRLoss`, `VIRRegressor`) for long-tailed
  regression with evidential (Normal-Inverse-Gamma) uncertainty: label-similarity
  latent smoothing, smoothed label-density reweighting, evidential regularisation,
  and `predict(return_std=True)`. Docs: `docs/methods/algorithms/vir.md`.
- Corrected the historical `BalancedMSELoss` documentation: it implements inverse
  bin-frequency weighting, not Ren et al.'s noise-adaptive Balanced MSE (BMC);
  the misleading citation was removed and the distinction is documented.
- Contrastive likelihood-ratio / neural-ratio-estimation tooling (2026-10-17):
  - `losses.NeuralRatioLoss` (+ `build_ratio_classifier`, `neural_ratio_logits`,
    `neural_ratio_loss`): classifier-based neural ratio estimation with balanced binary
    (NRE-A) and multiclass (NRE-B/InfoNCE-style) criteria, paired or mismatched negatives,
    and flow-loss-style shape/ambiguity validation. The logit estimates
    `log p(x|theta) - log p(x)`, so grid-argmax is the MLE and the training prior cancels
    under a prior-sampled reference. Docs: `docs/losses/nre.md`.
  - `inference.posterior_log_weights`, `effective_sample_size`, `grid_log_posterior`,
    `maximum_likelihood_estimate`: finite-bank likelihood-ratio/posterior reweighting,
    Kish ESS diagnostics, and MLE/MAP point estimates with documented prior/proposal
    corrections. Docs: `docs/api/inference.md`, `docs/methods/inference.md`.
  - `metrics.simulation_based_calibration_ranks`, `sbc_rank_histogram`,
    `sbc_uniformity_pvalue`, `tarp_coverage`: simulation-based calibration and TARP
    posterior-coverage diagnostics. Docs: `docs/metrics/calibration.md`,
    `docs/api/metrics.md`.
  - `ContrastiveFlowLoss`: documented `temperature=1, margin=0` likelihood-ratio regime with
    a `likelihood_ratio_mode` property, chunked negative evaluation, and target-shape
    validation; the flow guide now frames it correctly as InfoNCE/multiclass NRE and
    distinguishes it from the Elsharkawy-Kahn contrastive-normalizing-flow method.
  - The contrastive-flow comparison example now also trains classifier NRE and an NPE-style
    posterior flow, and reports SBC/TARP diagnostics next to point accuracy and runtime.
- **Post-freeze method additions (user-requested audit, 2026-10-17; targeted at 0.4.0):**
  - `algorithms.ForwardInversionRegressor` (+ `build_decoder_mlp`): generative `y -> x`
    surrogate (statistical inverse regression / auto-decoder construction) trained with
    known per-observable errors and inverted per object by maximum likelihood (damped
    Gauss–Newton or L-BFGS) with Fisher covariance `(J^T Sigma_x^{-1} J)^{-1}`; removes
    input attenuation and inverse-regression prior bias. Training supports the full
    heteroscedastic Gaussian likelihood (default), a robust Student-t likelihood
    (`likelihood="student_t"`) and fixed-weight heteroskedastic least squares
    (`likelihood="wls"`). `predict(..., return_info=True)` returns per-object stationarity
    and Fisher-condition diagnostics for the local, non-convex test-time inversion, and the
    guide documents when a discriminative model is the better choice. Docs:
    `docs/methods/algorithms/forward_inversion.md`.
  - `losses.SplitMeasurementLoss` / `split_measurement_loss` and
    `losses.CorrectedScoreEIVLoss` / `corrected_score_eiv_loss`: paired-exposure
    cross-product loss (no noise model required) and the Stefanski–Nakamura corrected
    score (subtracts the measurement-error curvature instead of adding a TLS gradient
    penalty). Docs: `docs/losses/split_eiv.md`.
  - `losses.PrimeLoss` and `losses.ConR` (+ `conr_loss`, `uniform_proxy_targets`):
    representation-level imbalanced-regression losses (PRIME proxies with uniformly
    spaced targets; ConR contrastive collapse penalty). Feature Distribution Smoothing
    already existed (`losses.FeatureDistributionSmoother`) and is cross-linked, not
    duplicated. Docs: `docs/losses/prime_conr.md`.
  - `algorithms.ContinuousGroupDRO` and `algorithms.GroupDROTrainer`: exponentiated-gradient
    worst-target-regime training over continuous target bins (equalizes per-regime mean
    loss, unlike CVaR's worst individual samples). Docs: `docs/methods/algorithms/group_dro.md`.
  - `calibration.VarianceRestoringCalibrator`: marginal de-shrinkage by moment matching or
    1-D optimal transport, with `describe()` diagnostics; documented as marginal (not
    conditional) calibration. Docs: `docs/methods/calibration.md`.
  - `method_catalog` metadata, `docs/api/*`, loss-guide indexes and site navigation updated
    for all of the above.
- `MixtureDensityLoss.sample` supports `covariance_type="full"` (draws `mu + L eps` from the selected component's covariance Cholesky factor); previously only diagonal mixtures could be sampled.
- `inference.random_fourier_features` and `inference.median_heuristic_bandwidth`: random Fourier feature nuisance basis for `orthogonal_partially_linear` with a median-heuristic bandwidth (median pairwise distance of the standardised `z` on a seeded subsample), per-covariate polynomial terms (`polynomial_degree`, default 3: across five confounding designs it keeps 95% coverage within 0.90-0.95, where degree 1 drops to 0.78 on cubic confounding) and a seeded draw. `orthogonal_partially_linear(ridge="gcv" | "loo")` picks the nuisance ridge penalty per nuisance and training fold by generalized cross-validation or exact leave-one-out error (closed form from one SVD, unpenalised intercept); a float `ridge` (default `1e-6`) behaves exactly as before. Over 200 replications at n = 500 the old harness recipe (unit-bandwidth RFF, `ridge=1e-2`, no linear part) gave Coverage95 0.785 / bias +0.008 on CCDDHNR-2018 and 0.820 / +0.060 on the cubic design; the new defaults give 0.955 / +0.004 and 0.900 / +0.016, and `polynomial_degree=3` gives 0.945 / -0.002 on the cubic design (plan item B5).
- `losses.create_flow_model(bound=...)` sets the NSF spline tail bound (zuko fixes it at 5), and `losses.recommended_tail_bound(y_standardised)` derives it from the training target (data range with 25% head-room, clipped to [5, 25]). `NormalizingFlowLoss`'s out-of-range warning reports the actual bound. New "Training recipe for NLL and calibration" section in `docs/losses/nflows.md` (validation early stopping, derived bound, 16 bins): test NLL 1.272 -> 1.201 (skewed), 1.935 -> 1.852 (Student-t 3 df), 6.144 -> 5.417 (`load_diabetes`) with equal or better 90% interval scores, versus the fixed 60-epoch recipe of the harness `pzflow_parity` row (plan item B4). Library defaults (`bins=8`, bound 5) are unchanged.
- `test_time.select_high_confidence(scores=...)`: optional per-row ranking score (default: maximum probability).
- `torchregress.models`: `TabularMLP` (periodic numeric embeddings, SiLU blocks, dropout), `TabularPreprocessor` (median/IQR scaling, smooth clipping, NaN imputation with missing indicators), `fit_tabular` / `fit_tabular_ensemble` (AdamW, one-cycle schedule, early stopping with restore-best-weights, target standardisation) and `TabularFit`. Works with any loss, including `GaussianNLLLoss` (`2 * D` outputs) and `MultiQuantileLoss`. Docs: `docs/methods/tabular_mlp.md`, `docs/api/models.md`. `models` is a new lazy top-level submodule (plan item B2).
- `torchregress.estimators` (experimental, may change in 0.4): model-agnostic UQ wrappers. `ConformalRegressor(base, method="split" | "normalized" | "cqr" | "cv+" | "jackknife+", alpha, n_folds, prefit)` with `fit` / `predict` / `predict_interval(X, alpha, test_weights)` puts `SplitConformal`, `CQR` or `CVPlus` intervals on any scikit-learn or LightGBM model, a quantile pair/triple, a torch module with a training callable, or a fitted `TabularFit`; NumPy in gives NumPy out and tensors give tensors. `CalibratedRegressor(base, method="vts" | "isotonic+vts")` fits `VarianceTemperatureScaler` (and `IsotonicMeanCalibrator`) on a held-out split of any Gaussian-output base and offers `predict_dist` / `predict_interval`, optionally with conformal widths. Tests check parity with direct use of the conformal classes and with MAPIE `SplitConformalRegressor` / `ConformalizedQuantileRegressor` (prefit) to 1e-6. Docs: `docs/methods/estimators.md`, `docs/api/estimators.md`. `estimators` is a new lazy top-level submodule (plan item B1).
- `estimators.calibrated_deep_ensemble(X, y, n_members, val_fraction, loss, alpha, conformal, seed, **fit_kwargs)`: Gaussian `TabularMLP` ensemble via `fit_tabular_ensemble` with mixture moments (mean member variance plus variance of member means), a variance temperature fitted on a held-out carve and optional normalized split-conformal intervals; returns a `CalibratedRegressor` (plan item B3). Experimental, may change in 0.4.

- Examples for the 0.3.0 APIs: `tabular_mlp_tutorial.py` (`TabularMLP`, `fit_tabular`, `TabularPreprocessor` with NaNs), `calibrated_regressor_comparison.py` (`CalibratedRegressor`, `calibrated_deep_ensemble`, `ConformalRegressor`), `nsf_tail_bound_comparison.py` (`recommended_tail_bound` vs the fixed NSF bound on Student-t noise) and `orthogonal_inference_rff_demo.py` (random Fourier nuisances, median bandwidth, `ridge="gcv"`), each under 15 s on 2 CPU cores and smoke-tested.

### Changed

- Declared public (added to `__all__`; they were already importable):
  `CQR`, `CTI`, `MultivariateScoreConformal`,
  `NonExchangeableConformalRegressor` and `BaseEIVLoss` in
  `torchregress.losses`, and `SelfAgreementTrainer` (alias of
  `TeacherStudentTrainer`) in `torchregress.semi_supervised`. Listed in
  `docs/api/losses.md`, `docs/api/conformal.md` and
  `docs/api/semi_supervised.md`.
- `MixtureDensityLoss(covariance_type="full")` now reads its lower-triangular
  factor as the Cholesky factor of the **precision** (`full_parameterization="precision"`,
  new default, as in sbi's MDN): the log-density is linear in the factor, with no
  triangular solve. The covariance form (`full_parameterization="covariance"`, the
  previous behaviour) did not fit multi-target data: on the 16-target scm20d
  benchmark, train / test NLL 0.42 / 3.32 vs -3.45 / 0.31 with the precision form
  (sbi's MDN: 0.04). The output layout is unchanged. `predict_mean_std` and
  `predict_interval` now support full covariance (per-dimension marginals).
  The precision form is not better everywhere: in harness run #6
  (`density_parity`, test NLL) it improves mt_scm20d 3.11 → 0.33 and mt_jura
  2.53 → 1.95 but is worse on the 2-target energy_efficiency (-1.32 → -0.76)
  and mt_enb (-1.18 → -0.85). `docs/losses/mdn.md` now explains both
  parameterisations, recommends comparing `full_parameterization="covariance"`
  on validation NLL for low-dimensional targets, and warns that the extracted
  precision factor `T` is not a covariance square root (use `.sample()`).

- `quantiles_to_density_grid` (and `PredictiveBatch.with_density` for quantile
  batches) keeps the tail mass: `tau_0` below the first quantile and
  `1 - tau_K` above the last are spread uniformly over the grid margins
  instead of being dropped and renormalised. The grid CDF now equals `tau_k`
  at every knot; for levels 0.05/0.95 a 90% interval read off the grid covers
  0.900 of Gaussian draws instead of 0.854 (PRD-001; supersedes TR-COR-02).
- `docs/losses/sls.md`: new section measuring the width of SLS bounding-box intervals against `GaussianNLL` / `MultivariateGaussian` on the three harness multivariate designs (plan item B7). The 1.2-1.3x width gap at nominal level shrinks to 1.04-1.11x at equal joint coverage; raw `SLSLoss` thresholds cover only 0.45-0.56 of held-out targets (0.91 in-sample), so the coverage guarantee needs `SLSConformal`. No library default changed: warmup, window, flow size and boundary-sample count do not reduce width at equal coverage on all designs.
- 28 plumbing helpers are no longer re-exported from `torchregress.utils` (and
  dropped from its `__all__`); they remain importable from their submodules, for
  example `from torchregress.utils.tensor_ops import convert_to_tensor`.
  `distributions`: `normal_cdf`. `gaussian_output`: `parse_heteroscedastic_output`,
  `low_rank_output_dim`, `split_low_rank_gaussian_output`. `numpy_stats`:
  `subsample_rows`, `winsorize`. `ordinal`: `labels_to_levels`,
  `normalize_class_probs`, `class_probs_to_levels`. `pytorch_compat`: `get_device`.
  `quantile`: `quantile_loss`, `multi_quantile_loss`. `tensor_ops`: `apply_mask`,
  `convert_to_tensor`, `ensure_batch_dim`, `prepare_cross_covariance`,
  `prepare_model_input_for_gradients`, `compute_model_gradients`,
  `calculate_gaussian_nll`, `calculate_propagated_variance`. `validation`:
  `validate_reduction`, `validate_range`, `validate_quantile`, `validate_weights`,
  `validate_metric_inputs`, `validate_sample_weight`, `check_tensor`. `security`:
  `validate_url`. `parse_heteroscedastic_output`, `low_rank_output_dim` and
  `split_low_rank_gaussian_output` stay public in `torchregress.ensemble` /
  `torchregress.losses`.
- Dependency floors raised to the newest releases resolvable from conda-forge:
  `torch>=2.13`, `numpy>=2.5`, `scipy>=1.18`, `torchmetrics>=1.9`; extras
  `matplotlib>=3.11`, `zuko>=1.6`, `scikit-learn>=1.9`, `pandas>=3.0`,
  `polars>=1.43`, `pyarrow>=25.0`, `pytest>=9.1`. Pre-commit hooks: ruff
  v0.16.10, pre-commit-hooks v6.0.0. Tested on torch 2.14.1 / numpy 2.5.3 /
  scipy 1.18.1 (PyPI) and the pixi lock (conda-forge torch 2.13.0).

### Removed
- The `torchregress.metrics.calibration` shim module. Its 7 names
  (`ExpectedCalibrationError`, `MarginalCalibrationError`, `bias`,
  `calibration_metrics_report`, `calibration_score`,
  `expected_calibration_error`, `marginal_calibration_error`) stay exported
  from both `torchregress.metrics` and `torchregress.calibration`: replace
  `from torchregress.metrics.calibration import X` with
  `from torchregress.metrics import X` or `from torchregress.calibration import X`
  (the implementation lives in `torchregress.calibration.metrics`).

### Fixed
- `InverseGaussianLoss` and `GammaLoss` (and `TweedieLoss` with `p >= 2`) now
  raise `ValueError` ("... requires strictly positive targets") when any
  unmasked target is `<= 0`. Both distributions have support `y > 0` and their
  deviances are undefined at `y = 0`; the `eps` guards silently turned a zero
  target into a large finite penalty (about 5e7 per entry for the Inverse
  Gaussian, about 17 for the Gamma at `mu = 1`) that dominated training.
  Masked-out entries are not checked. Targets are not shifted or clipped.
- `LocalConformal`, `LocalConformalMAD` and `DensityConformal` built dense
  (n_test x n_cal) kernel matrices with several temporaries alive at once, so
  memory grew with the product of the two sizes: at ~2x10^4 x 1.5x10^4 rows the
  harness `conformal/zurich_delays` job was killed by a 32 GB limit. Kernel
  weights and the weighted-quantile search now run in test-row blocks
  (O(n_cal) memory per block); results are identical.
- `CVPlus` / `JackknifePlus` materialised and fully sorted two
  (n_train x n_test) candidate tensors (CV+ uses every training row); the
  order statistics now come from `torch.kthvalue` over test-row blocks, with
  identical endpoints.
- `metrics.ood` kernel density scores and `NeighborhoodCovariancePseudoLabeler`
  (which built an (n_query, n_ref, D) difference tensor) now work in query-row
  blocks; results are identical.
- `algorithms.WarmupMCTrainer` iterated a `DataLoader` over a `TensorDataset`
  (one Python `__getitem__` per row per epoch); it now shuffles and slices on
  the device, as `LatentNN` does.
- `algorithms.LatentNN` scaled quadratically with the number of rows: the per-row
  latent inputs were one dense `nn.Parameter` under `torch.optim.Adam`, so every
  mini-batch step updated all N x D values and moments (O(N^2 D / B) per epoch;
  8x the rows took 36x longer, and the harness `folktables_eiv` job with 1.2M rows
  ran for 2.5 days without finishing). Latents now use a lazy, row-sparse Adam
  (only the batch rows' values and moments move, per-row bias correction), batches
  are drawn on the device instead of through a `DataLoader`, and Monte Carlo
  `predict(sigma_x=...)` runs in row chunks. Training is linear in N; full-batch
  training is unchanged (identical to dense Adam). Mini-batch results change:
  rows outside the batch no longer drift on stale momentum.
- `fit_tabular` / `TabularFit.predict`: `GaussianNLLLoss(log_variance=False)` heads are mapped back to the original scale with a new `"variance"` layout (`var * sigma^2`) instead of being treated as a location output; `standardize_target=False` keeps the Gaussian layout, so `calibrated_deep_ensemble(..., standardize_target=False)` works (audit C2-003, C2-006).
- `ConformalRegressor`, `CalibratedRegressor` and `calibrated_deep_ensemble` raise `ValueError` for NaN or infinite targets instead of returning NaN intervals or a temperature fitted on a subset (audit C2-004).
- `TabularPreprocessor`: the smooth clip no longer overflows for huge values (mapped to 0 above 1e154) or turns infinite inputs into NaN (audit C2-002).
- `inference.median_heuristic_bandwidth` is exact for data far from the origin and rejects non-finite input; `test_time.select_high_confidence(scores=)` ranks NaN scores lowest (audit C2-001, C2-005).
- `test_time.ShiftFactoredPredictiveTransport`: the confident-row selection (`top_fraction`, default 0.5) now ranks rows on the unrenormalised in-grid peak probability (maximum bin probability times the predictive mass inside the support grid) instead of the renormalised maximum. Renormalisation inflated the peak of predictives cut by the grid edge, so on fine grids the selection favoured them and the EM prior mean overshot a label shift by up to 0.32 |shift| at 256 bins (0.14 at 64); it is now below 0.07 |shift| at 16, 64 and 256 bins for shifts of +/-0.8. Selected rows, and therefore `target_prior` and the adapted predictive, change for a given input (plan item B6).
- `test_time.ShiftFactoredPredictiveTransport` with a Gaussian predictive: the prior correction is applied to the native mean / std as a moment change (transported minus untransported binned moments, weighted by the row's in-grid predictive mass) instead of returning the moments of the transported grid. Those added the discretisation and the truncation at the grid edge whenever `transport_applied` was true, so a near-identity prior moved the predictive (up to 3.7 sigma for edge rows) and target predictives beyond the source label range collapsed onto the edge bin: on a 2.5 SD label shift the target NLL went from 0.19 (untransported) to 7-4300 depending on `n_support`, now 0.24-0.26 (0.19-0.24 without uncertainty inflation); on a 0.8 SD shift without inflation 0.029 -> 0.046 before, 0.019 now (16 bins). New metadata `prior_mass_outside_source_range` and a `UserWarning` when the raw EM prior puts more than 0.2 of its mass on the support bins outside the source label range (label-shift support violation or unreliable EM). The docs page now warns that the stabilised prior's shrink weight scales as 1/`n_support` (2% of the EM correction at the default 256 bins on a calibrated Gaussian predictive) and that uncertainty inflation widens the predictive under label shift (harness finding 8 follow-up).
- `inference.orthogonal_partially_linear`: both nuisance regressions (`E[x|z]`, `E[y|z]`) now share one cross-fitting split. Independent splits biased `theta` (-0.026, about 7.7 standard errors, over 200 replications of the DoubleML CCDDHNR-2018 design at n = 500); found by the harness `orthogonal_inference` suite against DoubleML on the same nuisance basis. Point estimates for a given `seed` change.
- **0.3.0 release audit: 61 defects fixed**, each with a regression test in
  `tests/audit/` (full list with severities: `docs/reports/audit_0.3.0.md`).
  Results that change for existing code:
  - *Conformal prediction.* Thresholds are `+inf` (infinite intervals) when
    `ceil((n+1)(1-alpha)) > n`, per Mondrian group, or when the weighted mass
    cannot reach `1-alpha`; they used to fall back to the largest score and
    under-cover at small `n`. Weighted conformal follows Tibshirani et al.
    (2019): only relative weights matter, the test point defaults to the mean
    calibration weight, and a new `test_weights=` argument gives per-point
    thresholds. CV+/Jackknife+ use the lower rank `floor(alpha (n+1))`.
    `DensityConformal` scores use the density at `y_pred` in both phases.
    Negative Mondrian group ids work; R2C, CTI, DCP and `SLSConformal` honour
    `groups=`. `SemiConformalCalibrator` computes in float64.
  - *Losses.* `EvidentialRegressionLoss` uses the NIG predictive
    (`Omega = 2 beta (1 + nu)`, Amini et al. 2020, Eq. 8). Skew-t NLL values
    change (incomplete-beta bug). Skew-normal, censored/AFT, zero-inflated
    Poisson and GEV are exact in the tails instead of saturating.
    `BetaNLLLoss` and `CVaRLoss` handle 1-D `[B]` inputs. Weighted `'mean'`
    is normalised by the sum of weights in the flow, multi-expectile and
    imbalanced losses (FocalR, BalancedMSE, BinReweightedMSE,
    DensityWeighted, LDS, PropensityWeighted), and `BaseLoss` accepts `[B, D]`
    masks with `[B]` weights. `ExpectileCrossoverLoss` raises on
    non-ascending levels. EIV losses propagate gradients through the
    Jacobian; latent-marginalisation and input-noise losses now marginalise;
    `SLSLoss.forward` no longer mutates state (new `evaluate_frontier`).
  - *Metrics.* `distribution_metrics_report["crps"]` is exact (was 3-4% low).
    Quantile PIT randomises out-of-range targets (seedable `generator=`).
    MedAE/MAD/NMAD use the true median and per-output averaging (sklearn);
    trimmed MSE matches `scipy.stats.trim_mean`. `VarioScore.higher_is_better`
    is `True`. Absolute variance floors and covariance jitter became
    `min_variance=` / relative `jitter=` arguments.
  - *Calibration.* `VarianceTemperatureScaler` has no hidden `[0.05, 20]`
    clamp (`temperature_bounds=` restores it) and returns the closed-form MLE
    by default. `IsotonicMeanCalibrator` is true isotonic regression.
  - *Inference and causal.* `ppi_quantile_ci` inverts the rectified CDF
    (Angelopoulos et al. 2023); the old estimator was inconsistent. PPI and
    DR estimators keep float64; the PPI bootstrap no longer allocates an
    `[n_boot, N]` matrix. DR `fold_bootstrap` standard errors are correct
    (were 0.56x at two folds); trimming every unit raises.
  - *Ensembles.* Predicted variances use the `GaussianNLLLoss` training range
    `[1e-6, e^30]` (was `[e^-8, e^6]`); `predict` runs in eval mode and
    restores the previous modes; `base_seed` leaves the global RNG alone.
    `bars_to_density_grid` puts no mass outside the bin edges.
  - *Semi-supervised.* The documented trust-weight options (`tau`,
    `weight_power`, `hard_weight_threshold`, `batch_relative_mode`,
    `batch_trust_top_k`) take effect; `TeacherStudentTrainer(tau=)` defaults
    to 0.2, the value the code always used. Unknown options raise.
- `test_time.ShiftFactoredPredictiveTransport.ppi_target_ci` keeps float64 inputs.
- **Audit batches 4–5** (`algorithms`, `test_time`, `utils`, `prediction`,
  `comparison`, `viz`): 37 more defects fixed (one documented, decision
  pending), tests in `tests/audit/test_audit_batch4.py`
  and `test_audit_batch5.py`.
  - *IRLS* weights are `w(r/sigma)` times the initial precision; they used to
    compound over iterations (`w^n_iter`). `variance_type="robust"` takes the
    MAD over samples (it was zero for `(N, 1)` targets). Concatenated
    `[mean, log_sigma]` outputs work with the default config.
  - *SIMEX* accepts float64, is scale-equivariant (no absolute jitter), and
    `predict` averages independent remeasurements. *Regression calibration*
    honours `posterior(sigma_u=)` and uses relative eigenvalue floors.
  - *Weighted / OT conformal and transport conformal* return infinite
    intervals when the finite-sample guarantee needs them, and the transport
    threshold is the exact order statistic (it was one too high).
  - `DomainClassifierRatioEstimator` corrects for unequal pool sizes;
    `DelayedLabelResidualAdapter` no longer deflates the first batch;
    `IVON.state_dict()` stores the step count; `HeteroscedasticLaplaceRegressor`
    accepts a plain linear head and `n_samples=1`; `BayesianLinearHead`
    honours `generator=`; transport, label-shift and pseudo-label helpers keep
    float64.
  - `comparison.compute_point_metrics` no longer broadcasts `[N, 1]` against
    `[N]` (N×N errors) and averages R² per output (scikit-learn).
  - `masked_mean`/`masked_sum` ignore NaN at masked positions; Box-Cox and
    Yeo-Johnson are accurate for small lambda; `normal_cdf` is accurate in the
    lower tail; validators reject NaN; `quantiles_to_density_grid` sorts
    crossing quantiles (its truncation to `[q_0, q_K]` is now documented);
    numeric-coded nominal OpenML columns load.
  - Viz: residual histogram and QQ plot handle `[N, 1]` predictions, the PIT
    histogram spans [0, 1], the Qini area is finite, RMSCE ignores empty bins,
    `plot_performance_comparison` knows more lower-is-better metrics, and
    plots that create their own figure close it.
- Found by the harness after the audit (tests in
  `tests/audit/test_audit_postharness.py`):
  - `SkewTLoss` / `skew_t_nll`: the gradient with respect to the skewness was
    exactly zero at `alpha = 0`, so heads initialised there never learned
    skew. The Student-t CDF term is now smooth at 0 and log-space in the
    tails; values are unchanged (match scipy).
  - `ShiftFactoredPredictiveTransport`: the source prior is the mean source
    predictive distribution on the support grid (it was an eps-clamped label
    histogram), and support-grid EM stops on a log-likelihood plateau. EM no
    longer collapses onto empty margin bins (prior TV ~1 with no shift) and
    prior transport is applied under label shift. `estimate_target_prior_em`
    gives classes with no source mass a target prior of 0; new
    `LabelShiftEMConfig.loglik_tol` (default off).
  - Docs: EM label-shift estimation needs calibrated source posteriors (BBSE
    does not).
- Metrics return float64 for float64 inputs (18 metrics used to return
  float32), and functional metric wrappers move their internal torchmetrics
  state to the input device. Calibration-error histograms no longer use
  `torch.histogram`, which has no CUDA kernel.
- `import torchregress.test_time` works without scikit-learn (only the default
  classifier of `WeightedConformalRegressionAdapter` needs it).
- Examples: every script runs against the current API; external comparisons
  use MAPIE 1.x, torchcp 1.2 and scikit-learn's `TweedieRegressor`; the
  Tweedie examples no longer apply `exp` twice.
- `CORALLoss` no longer overwrites the `CumulativeLinkLoss` docstring: it is
  now a thin subclass of `CumulativeLinkLoss` with its own docstring (same
  computation, same `"coral"` registry key).
- `torchregress.method_catalog` declares an explicit `__all__` (its 4
  dataclasses, `CapabilityValue` and 5 functions), so `import *` no longer
  re-exports `Any`, `Dict`, `dataclass` and the other typing imports.
- Docs: removed names that do not exist (`PackedEnsembleRegressor`,
  `MCDropoutModel`, `BayesianModelAveraging`, `mse`, `mean_absolute_percentage_error`,
  `conformal_loss`, `create_eiv_loss`, ...) and corrected calls the functions
  do not accept (`mask=`/`weights=` on point metrics, which take `sample_weight`;
  `AsymmetricLeastSquaresLoss(tau=)`, `create_grid_figure(n_cols=)`,
  `plot_pit_histogram(bins=)`, `prediction_interval_coverage(confidence=)`).
  `plot_target_density_error_overlap` is now shown as `(y_true, y_pred)`.
- `highest_posterior_density_coverage`: the docstring and the metrics guide now
  state that `alpha` is the nominal HPD mass, not the miscoverage (no
  behaviour change).

### Packaging and CI
- SPDX licence metadata (`setuptools>=77`), project URLs, typed classifier;
  the sdist ships the test suite and CHANGELOG.
- CI `package` job and release `install-smoke` matrix (Linux/macOS, Python
  3.12–3.14): build, check contents (`scripts/release/check_dist.py`),
  `twine check --strict`, install with core dependencies only and import every
  submodule (`scripts/release/smoke_install.py`).
- `docs.yml` publishes the documentation to GitHub Pages.
- Local CUDA testing: `cuda` marker, CPU-vs-device parity suite for 77 losses
  and 94 metrics (`tests/test_device_parity.py`), `pixi run test-cuda`
  writing `reports/cuda/<date>_<sha>.txt`.

### Tests
- `tests/metrics/test_reference_parity.py` checks all 97 `metrics` exports
  against scoringrules, properscoring, scipy, scikit-learn or closed forms
  (14 have no reference and say why); `tests/metrics/test_scoring_properties.py`
  adds Hypothesis invariants (CRPS non-negativity and equivariance,
  propriety, pinball monotonicity). `scoringrules`, `properscoring` and
  `hypothesis` join the `test` extra.

### Added
- `losses.FaithfulGaussianLoss`: `mean_weight` accepts a per-output vector (length `D`, validated finite and non-negative), and a new `mean_loss="huber"` option (with `huber_delta`) bounds the pull of outlying targets on the mean. Defaults unchanged. `mean_weight` is now a registered buffer.
- `utils.BSplineDensityBasis`: unit-integral (M-spline) B-spline basis for simplex-parameterised 1D densities — exact bin integrals, cumulative moments and `E|U - x|` via piecewise Gauss–Legendre.
- `losses.DiscreteWasserstein1Loss` / `discrete_wasserstein1`: 1-Wasserstein between mass vectors on a shared 1D grid (mass or point targets).
- `losses.RankNContrastLoss` / `rank_n_contrast_loss`: Rank-N-Contrast (Zha et al. 2023) with tie-aware rank denominators, mask/weights support.

## [0.2.0] - 2026-08-27

### Fixed
- `BetaNLLLoss` preserves `[B,D]` elementwise before `_reduce` so partial masks `[[True,False]]` no longer discard whole rows (NEW-HIGH-02)
- `PoissonLikelihoodRatioLoss` clamps `exp(y_pred.clamp(max=30))` to avoid `inf` for `y_pred~100` (NEW-HIGH-04)
- `GEV` `gev_nll_elementwise` masks `1/xi` and `pow(-1/xi)` via `use_gev` so `xi→0` does not overflow before `where` (NEW-HIGH-03)
- `Tweedie p=1` Poisson term uses `ratio.clamp(min=eps)` not `log(+eps)` bias (NEW-MED-03)
- `prediction.quantiles_to_density_grid` forces `float32` levels for int quantiles, `n_support>=2` and `isfinite` guards (NEW-LOW-01/05)
- `losses/families.py` adds `unconstrained_inputs` flag (default `True`) to avoid `softplus(softplus(x))` (NEW-MED-01, pattern shown for SkewNormal/SkewT)
- `losses/conformal.py` unifies `_weighted_conformal_threshold` → `_weighted_quantile` augmented `+w_{n+1}=1` (NEW-HIGH-01) and CV+/Jackknife+ docs correct `>=1-2alpha` (NEW-HIGH-05)
- `ensemble/swag.py` skips BatchNorm `running_*` buffers in posterior (NEW-HIGH-06)
- `algorithms/simex.py` validates `sigma_u` PSD via cholesky, warns if `|w|>5` (NEW-HIGH-07)
- `algorithms/tictac.py` clamps `log_k` to `[-6,6]` and warns if Hessian `>50M` elems (~200MB) (NEW-HIGH-08)
- `algorithms/adaptive_prior_vi.py` `VIDSRegressor` KL and NLL both `mean()` so KL not dominated by `P` (NEW-HIGH-09)
- `losses/__init__.py` adds explicit `__all__` (139 symbols) for `audit_api_coverage.py` soundness (TR-API-01 latent)

### Changed
- `BetaNLLLoss` numerics: previously `sum(dim=-1)` then `mean` over `B`; now `mean` over `B*D` elementwise (breaking for `D>1`, semver MINOR, documented)
- `README` badge `python 3.12 | 3.13 | 3.14 | 3.15` now matches `pyproject.toml:14 requires-python <3.16` (NEW-LOW-09)

### Added
- `CHANGELOG.md` (Keep a Changelog) and release-script `prepare_release.sh` now enforces bump

## [0.1.0] - 2026-08-26

- Initial PyPI release candidate (unreleased). Pre-1.0 blockers TR-COR-01…09 (all fixed in `6ce4b9e`).
- Features: 19 loss families, `PredictiveBatch`, `torchmetrics` metrics, conformal (split/CQR/CTI/weighted/Mondrian/CV+), `SemiConformalCalibrator`, ensembles (DeepEnsemble/BatchEnsemble/SWAG/Laplace/BNN/MC-Dropout), algorithms (IRLS/SIMEX/RC/LatentNN/TICTAC/VIDS), causal `dr_*`, PPI, test-time (BLR/OT/COSA/subspace/transport).

[Unreleased]: https://github.com/astroai/torchregress/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/astroai/torchregress/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/astroai/torchregress/compare/v0.3.0b1...v0.3.0
[0.3.0b1]: https://github.com/astroai/torchregress/compare/v0.2.0...v0.3.0b1
[0.2.0]: https://github.com/astroai/torchregress/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/astroai/torchregress/releases/tag/v0.1.0
