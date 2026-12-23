---
icon: lucide/flask-conical
---

# Experimental {#torchregress.experimental}

Research-track methods: useful, tested, but their API and defaults may change.

## drift {#torchregress.experimental.drift}

::: torchregress.experimental.drift
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`BudgetCheck`][torchregress.experimental.drift.BudgetCheck] | Exact one-sided binomial test of ``H0: target miss rate <= alpha``. |
| [`BudgetMonitor`][torchregress.experimental.drift.BudgetMonitor] | Anytime-valid check of ``H0: target miss rate <= alpha`` as labels arrive. |
| [`DriftBudget`][torchregress.experimental.drift.DriftBudget] | A declared family of targets around the source, and its size. |
| [`DriftRobustConformal`][torchregress.experimental.drift.DriftRobustConformal] | Split or weighted conformal threshold that keeps ``1 - alpha`` under a drift budget. |
| [`DriftStatement`][torchregress.experimental.drift.DriftStatement] | What a calibrated [`DriftRobustConformal`][torchregress.experimental.drift.DriftRobustConformal] guarantees, and under which assumptions. |
| [`EnvironmentThreshold`][torchregress.experimental.drift.EnvironmentThreshold] | Result of [`environment_threshold`][torchregress.experimental.drift.environment_threshold]. |
| [`SubgroupBudget`][torchregress.experimental.drift.SubgroupBudget] | Per-group budgets backtested on labelled source subgroups. |
| [`check_budget`][torchregress.experimental.drift.check_budget] | Test whether a few labelled target rows miss more often than the budget allows. |
| [`environment_threshold`][torchregress.experimental.drift.environment_threshold] | Threshold calibrated across labelled environments for a new target environment. |
| [`labels_needed`][torchregress.experimental.drift.labels_needed] | Fewest target labels for [`check_budget`][torchregress.experimental.drift.check_budget] to detect ``miss_rate`` with ``power``. |
| [`ratios_from_class_probs`][torchregress.experimental.drift.ratios_from_class_probs] | Density ratios ``p_T(x) / p_k(x)`` from a ``K + 1``-class environment classifier. |
| [`selection_weight_box`][torchregress.experimental.drift.selection_weight_box] | Weight box for labelling that may depend on ``y``, under the marginal sensitivity model. |
| [`worst_subgroup_budget`][torchregress.experimental.drift.worst_subgroup_budget] | Smallest budget at which the pooled threshold reaches every subgroup's own. |

::: torchregress.experimental.drift.BudgetCheck
    options:
      heading_level: 3

::: torchregress.experimental.drift.BudgetMonitor
    options:
      heading_level: 3

::: torchregress.experimental.drift.DriftBudget
    options:
      heading_level: 3

::: torchregress.experimental.drift.DriftRobustConformal
    options:
      heading_level: 3

::: torchregress.experimental.drift.DriftStatement
    options:
      heading_level: 3

::: torchregress.experimental.drift.EnvironmentThreshold
    options:
      heading_level: 3

::: torchregress.experimental.drift.SubgroupBudget
    options:
      heading_level: 3

::: torchregress.experimental.drift.check_budget
    options:
      heading_level: 3

::: torchregress.experimental.drift.environment_threshold
    options:
      heading_level: 3

::: torchregress.experimental.drift.labels_needed
    options:
      heading_level: 3

::: torchregress.experimental.drift.ratios_from_class_probs
    options:
      heading_level: 3

::: torchregress.experimental.drift.selection_weight_box
    options:
      heading_level: 3

::: torchregress.experimental.drift.worst_subgroup_budget
    options:
      heading_level: 3

## imbalanced {#torchregress.experimental.imbalanced}

::: torchregress.experimental.imbalanced
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`ConRLoss`][torchregress.experimental.imbalanced.ConRLoss] | ConR: push apart the features of rows that the model confuses. |

::: torchregress.experimental.imbalanced.ConRLoss
    options:
      heading_level: 3

## latent {#torchregress.experimental.latent}

::: torchregress.experimental.latent
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`LatentLabelNLL`][torchregress.experimental.latent.LatentLabelNLL] | Negative log marginal likelihood of a latent label under measurement and selection heads. |
| [`LatentPosterior`][torchregress.experimental.latent.LatentPosterior] | Posterior of the latent label given all sources of a row. |
| [`LatentNodes`][torchregress.experimental.latent.LatentNodes] | Weighted latent nodes: ``values`` is ``[B, Q, D]``, ``log_weights`` is ``[B, Q]``. |
| [`gaussian_nodes`][torchregress.experimental.latent.gaussian_nodes] | Gauss–Hermite nodes of ``N(mean, diag(std**2))``. |
| [`mixture_nodes`][torchregress.experimental.latent.mixture_nodes] | Gauss–Hermite nodes of a diagonal Gaussian mixture (an MDN head). |
| [`grid_nodes`][torchregress.experimental.latent.grid_nodes] | Nodes of a binned (categorical) predictive. |
| [`sample_nodes`][torchregress.experimental.latent.sample_nodes] | Equal-weight Monte Carlo nodes from ``[B, S]`` or ``[B, S, D]`` samples. |
| [`focused_nodes`][torchregress.experimental.latent.focused_nodes] | Gauss–Hermite rules glued by a partition of unity, for very precise labels. |
| [`concat_nodes`][torchregress.experimental.latent.concat_nodes] | Concatenate node sets along the node axis, optionally tagging each part. |
| [`gaussian_log_prob`][torchregress.experimental.latent.gaussian_log_prob] | Log-density callable ``values [B, Q, D] -> [B, Q]`` of ``N(mean, diag(std**2))``. |
| [`MeasurementHead`][torchregress.experimental.latent.MeasurementHead] | Base class. Subclasses implement `log_prob`. |
| [`GaussianMeasurement`][torchregress.experimental.latent.GaussianMeasurement] | ``y_obs = a * y + b (+ b(context)) + e``, ``e ~ N(0, noise_std**2 + tau**2)``. |
| [`StudentTMeasurement`][torchregress.experimental.latent.StudentTMeasurement] | Heavy-tailed version of [`GaussianMeasurement`][torchregress.experimental.latent.GaussianMeasurement] with ``df`` degrees of freedom. |
| [`OutlierMixtureMeasurement`][torchregress.experimental.latent.OutlierMixtureMeasurement] | Catastrophic-failure mixture around a base head. |
| [`ForwardModelMeasurement`][torchregress.experimental.latent.ForwardModelMeasurement] | Treat a high-dimensional observation (a spectrum, an image) as a source. |
| [`ReportedMeasurement`][torchregress.experimental.latent.ReportedMeasurement] | Measurement head for a source that reports a distribution for one latent component. |
| [`ReportedDistribution`][torchregress.experimental.latent.ReportedDistribution] | Per-row Gaussian mixtures: ``weights``, ``means``, ``stds`` ``[B, K]``; ``observed`` ``[B]``. |
| [`report_from_gaussian`][torchregress.experimental.latent.report_from_gaussian] | One Gaussian per row (``nan`` mean = no report). |
| [`report_from_mixture`][torchregress.experimental.latent.report_from_mixture] | Gaussian mixtures given as ``[B, K]`` weights, means and standard deviations. |
| [`report_from_samples`][torchregress.experimental.latent.report_from_samples] | Gaussian kernel density of ``[B, S]`` samples (``nan`` samples are dropped). |
| [`report_from_grid`][torchregress.experimental.latent.report_from_grid] | A density tabulated on bin ``centres [G]`` (``density [B, G]``, any normalisation). |
| [`report_from_quantiles`][torchregress.experimental.latent.report_from_quantiles] | Quantile reports: ``values [B, L]`` at increasing ``levels [L]`` in ``(0, 1)``. |
| [`divide_gaussian_prior`][torchregress.experimental.latent.divide_gaussian_prior] | Exact ``report / N(mean, std**2)`` per component (needs every ``stds < std``). |
| [`SelectionHead`][torchregress.experimental.latent.SelectionHead] | Base class: `logit` returns ``[B, Q]`` selection logits. |
| [`ConstantSelection`][torchregress.experimental.latent.ConstantSelection] | Missing completely at random: one learned labelling rate. |
| [`LogisticSelection`][torchregress.experimental.latent.LogisticSelection] | ``logit pi = c + a^T y + net(context)`` (linear in ``y``), or an MLP of ``[y, context]``. |
| [`KnownSelection`][torchregress.experimental.latent.KnownSelection] | A fixed, externally known selection function ``(latent [B,Q,D], context) -> logit [B,Q]``. |
| [`OrthogonalResidualForward`][torchregress.experimental.latent.OrthogonalResidualForward] | Physics-anchored forward model: a cheap model plus a learned residual. |
| [`ForwardComponents`][torchregress.experimental.latent.ForwardComponents] | ``prediction = physics + residual``; ``residual_parallel`` is what was projected out. |
| [`jacobian_rows`][torchregress.experimental.latent.jacobian_rows] | Row-wise Jacobian ``[N, P, D]`` of ``physics(theta [N, D], context) -> [N, P]``. |
| [`source_holdout_scores`][torchregress.experimental.latent.source_holdout_scores] | Scores of a Gaussian predictive against one source's labels. |
| [`leave_one_source_out`][torchregress.experimental.latent.leave_one_source_out] | Refit once per source with that source held out, and score on it. |
| [`LeaveOneSourceOutResult`][torchregress.experimental.latent.LeaveOneSourceOutResult] | Scores per held-out source, and their unweighted mean over sources. |
| [`label_scores`][torchregress.experimental.latent.label_scores] | Proper scores of one source's labels under the predictive pushed through its head. |
| [`node_moments`][torchregress.experimental.latent.node_moments] | Per-row moments ``[B, D]`` of a predictive or posterior given as nodes. |
| [`mixture_moments`][torchregress.experimental.latent.mixture_moments] | Mean, variance, skewness and excess kurtosis of Gaussian mixtures over the last axis. |
| [`stacked_moments`][torchregress.experimental.latent.stacked_moments] | Moments of the population mixture ``(1/B) sum_i p_i`` (an ``n(y)``), per latent dimension. |
| [`gaussian_mixture_crps`][torchregress.experimental.latent.gaussian_mixture_crps] | Closed-form CRPS of ``[B, K]`` Gaussian mixtures at ``y [B]`` (Grimit et al. 2006). |
| [`distribution_distances`][torchregress.experimental.latent.distribution_distances] | Per-row descriptive distances between two sets of 1-D Gaussian mixtures. |

::: torchregress.experimental.latent.LatentLabelNLL
    options:
      heading_level: 3

::: torchregress.experimental.latent.LatentPosterior
    options:
      heading_level: 3

::: torchregress.experimental.latent.LatentNodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.gaussian_nodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.mixture_nodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.grid_nodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.sample_nodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.focused_nodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.concat_nodes
    options:
      heading_level: 3

::: torchregress.experimental.latent.gaussian_log_prob
    options:
      heading_level: 3

::: torchregress.experimental.latent.MeasurementHead
    options:
      heading_level: 3

::: torchregress.experimental.latent.GaussianMeasurement
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [location_and_scatter, scatter]

::: torchregress.experimental.latent.StudentTMeasurement
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [location_and_scatter, scatter]

::: torchregress.experimental.latent.OutlierMixtureMeasurement
    options:
      heading_level: 3

::: torchregress.experimental.latent.ForwardModelMeasurement
    options:
      heading_level: 3

::: torchregress.experimental.latent.ReportedMeasurement
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [location_and_scatter, scatter]

::: torchregress.experimental.latent.ReportedDistribution
    options:
      heading_level: 3

::: torchregress.experimental.latent.report_from_gaussian
    options:
      heading_level: 3

::: torchregress.experimental.latent.report_from_mixture
    options:
      heading_level: 3

::: torchregress.experimental.latent.report_from_samples
    options:
      heading_level: 3

::: torchregress.experimental.latent.report_from_grid
    options:
      heading_level: 3

::: torchregress.experimental.latent.report_from_quantiles
    options:
      heading_level: 3

::: torchregress.experimental.latent.divide_gaussian_prior
    options:
      heading_level: 3

::: torchregress.experimental.latent.SelectionHead
    options:
      heading_level: 3

::: torchregress.experimental.latent.ConstantSelection
    options:
      heading_level: 3

::: torchregress.experimental.latent.LogisticSelection
    options:
      heading_level: 3

::: torchregress.experimental.latent.KnownSelection
    options:
      heading_level: 3

::: torchregress.experimental.latent.OrthogonalResidualForward
    options:
      heading_level: 3

::: torchregress.experimental.latent.ForwardComponents
    options:
      heading_level: 3

::: torchregress.experimental.latent.jacobian_rows
    options:
      heading_level: 3

::: torchregress.experimental.latent.source_holdout_scores
    options:
      heading_level: 3

::: torchregress.experimental.latent.leave_one_source_out
    options:
      heading_level: 3

::: torchregress.experimental.latent.LeaveOneSourceOutResult
    options:
      heading_level: 3

::: torchregress.experimental.latent.label_scores
    options:
      heading_level: 3

::: torchregress.experimental.latent.node_moments
    options:
      heading_level: 3

::: torchregress.experimental.latent.mixture_moments
    options:
      heading_level: 3

::: torchregress.experimental.latent.stacked_moments
    options:
      heading_level: 3

::: torchregress.experimental.latent.gaussian_mixture_crps
    options:
      heading_level: 3

::: torchregress.experimental.latent.distribution_distances
    options:
      heading_level: 3

## multiple_testing {#torchregress.experimental.multiple_testing}

::: torchregress.experimental.multiple_testing
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`benjamini_hochberg`][torchregress.experimental.multiple_testing.benjamini_hochberg] | Benjamini-Hochberg step-up rejections over the last dimension. |
| [`e_benjamini_hochberg`][torchregress.experimental.multiple_testing.e_benjamini_hochberg] | e-BH rejections over the last dimension. |
| [`empirical_p_values`][torchregress.experimental.multiple_testing.empirical_p_values] | p-values of ``statistics`` by their rank among ``null_statistics``. |
| [`higher_criticism`][torchregress.experimental.multiple_testing.higher_criticism] | Donoho-Jin higher criticism over the last dimension. |

::: torchregress.experimental.multiple_testing.benjamini_hochberg
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.e_benjamini_hochberg
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.empirical_p_values
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.higher_criticism
    options:
      heading_level: 3

## multisource {#torchregress.experimental.multisource}

::: torchregress.experimental.multisource
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`CommonScaleSplineHead`][torchregress.experimental.multisource.CommonScaleSplineHead] | Unconstrained common correction: only fit with independent anchors. |
| [`ConditionBiasHead`][torchregress.experimental.multisource.ConditionBiasHead] | Quality-conditioned source biases exactly zero at source reference q. |
| [`RelativeSurveySplineHead`][torchregress.experimental.multisource.RelativeSurveySplineHead] | Additive per-source corrections with exact per-target zero-sum gauge. |
| [`bspline_basis_with_derivative`][torchregress.experimental.multisource.bspline_basis_with_derivative] | B-spline values, analytic derivatives, and a flag for the inputs outside of the domain. |

::: torchregress.experimental.multisource.CommonScaleSplineHead
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [regularization, support_diagnostics]

::: torchregress.experimental.multisource.ConditionBiasHead
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [regularization, support_diagnostics]

::: torchregress.experimental.multisource.RelativeSurveySplineHead
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [regularization, support_diagnostics]

::: torchregress.experimental.multisource.bspline_basis_with_derivative
    options:
      heading_level: 3

## ppi_selection {#torchregress.experimental.ppi_selection}

::: torchregress.experimental.ppi_selection
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`SelectionSensitivity`][torchregress.experimental.ppi_selection.SelectionSensitivity] | Range of a PPI estimate over a box of gold weights, with a confidence band. |
| [`gold_weight_box`][torchregress.experimental.ppi_selection.gold_weight_box] | Box of gold weights under the marginal sensitivity model. |
| [`hajek_bounds`][torchregress.experimental.ppi_selection.hajek_bounds] | Sharp range of ``sum w r / sum w`` over ``lower <= w <= upper``. |
| [`latent_selection_probability`][torchregress.experimental.ppi_selection.latent_selection_probability] | Evaluate a `torchregress.experimental.latent` selection head at the gold labels. |
| [`ppi_selection_bounds`][torchregress.experimental.ppi_selection.ppi_selection_bounds] | Sensitivity of a `DistributionPPI` estimate to the gold weights. |
| [`selection_gold_weights`][torchregress.experimental.ppi_selection.selection_gold_weights] | Gold weights ``b = a / pi(x, y)`` for labels selected on the label. |

::: torchregress.experimental.ppi_selection.SelectionSensitivity
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.gold_weight_box
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.hajek_bounds
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.latent_selection_probability
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.ppi_selection_bounds
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.selection_gold_weights
    options:
      heading_level: 3

## semi_supervised {#torchregress.experimental.semi_supervised}

::: torchregress.experimental.semi_supervised
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`SAGERegAgreement`][torchregress.experimental.semi_supervised.SAGERegAgreement] | Distributional agreement statistics for one unlabeled batch. |
| [`SAGERegLoss`][torchregress.experimental.semi_supervised.SAGERegLoss] | Composite supervised + weighted distributional pseudo-supervision loss. |
| [`SAGERegOutput`][torchregress.experimental.semi_supervised.SAGERegOutput] | Composite supervised + self-agreement objective. |
| [`TeacherStudentTrainer`][torchregress.experimental.semi_supervised.TeacherStudentTrainer] | Modular Teacher-Student consistency trainer for semi-supervised regression. |
| [`disagreement_to_weight`][torchregress.experimental.semi_supervised.disagreement_to_weight] | Convert disagreement scores into trust weights. |
| [`uncertainty_to_weight`][torchregress.experimental.semi_supervised.uncertainty_to_weight] | Convert a teacher's predictive standard deviation into trust weights. |
| [`conformal_width_to_weight`][torchregress.experimental.semi_supervised.conformal_width_to_weight] | Pseudo-label weights ``[N]`` from the width of a prediction interval. |
| [`distributional_pseudo_loss`][torchregress.experimental.semi_supervised.distributional_pseudo_loss] | Cross-entropy of the student's predictive under the consensus, per row. |
| [`doubly_robust_pseudo_loss`][torchregress.experimental.semi_supervised.doubly_robust_pseudo_loss] | Doubly robust self-training loss (Zhu et al. 2023, NeurIPS, arXiv:2306.00265). |
| [`predictive_agreement_score`][torchregress.experimental.semi_supervised.predictive_agreement_score] | Average pairwise symmetric KL divergence between predictive views, per row. |

::: torchregress.experimental.semi_supervised.SAGERegAgreement
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.SAGERegLoss
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.SAGERegOutput
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.TeacherStudentTrainer
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.disagreement_to_weight
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.uncertainty_to_weight
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.conformal_width_to_weight
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.distributional_pseudo_loss
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.doubly_robust_pseudo_loss
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.predictive_agreement_score
    options:
      heading_level: 3

## wifi {#torchregress.experimental.wifi}

::: torchregress.experimental.wifi
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`MixtureFractionEstimate`][torchregress.experimental.wifi.MixtureFractionEstimate] | Pseudo-MLE of a mixture fraction with its frequentist uncertainty. |
| [`WifiRatioEnsemble`][torchregress.experimental.wifi.WifiRatioEnsemble] | wifi ensemble: weighted log-ratio ensemble with frequentist error bars. |

::: torchregress.experimental.wifi.MixtureFractionEstimate
    options:
      heading_level: 3

::: torchregress.experimental.wifi.WifiRatioEnsemble
    options:
      heading_level: 3
