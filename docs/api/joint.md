---
icon: lucide/chart-scatter
---

# Several targets {#torchregress.joint}

::: torchregress.joint
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`ConditionalGaussianCopula`][torchregress.joint.ConditionalGaussianCopula] | Rung 3: Gaussian score density whose covariance depends on ``x``. |
| [`ConformalScore`][torchregress.joint.ConformalScore] | Conformity score \(s(x, y)\): small means typical under the predictive. |
| [`CrossConformalRegion`][torchregress.joint.CrossConformalRegion] | Cross-conformal regions (Vovk 2015) from ``K`` fold models. |
| [`DensityScore`][torchregress.joint.DensityScore] | Negative log density, \(s(x, y) = -\log \hat p(y \mid x)\) (DR-CP). |
| [`Dependence`][torchregress.joint.Dependence] | A model of the score density \(q(z \mid x)\), fitted on training normal scores. |
| [`FlowDependence`][torchregress.joint.FlowDependence] | Rung 5: conditional neural spline flow on the normal scores. |
| [`GaussianCopula`][torchregress.joint.GaussianCopula] | Rung 2: constant Gaussian copula, \(q(z \mid x) = \mathcal N(0, R)\). |
| [`HPDScore`][torchregress.joint.HPDScore] | Highest-predictive-density level (HPD-split, C-HDR). |
| [`IndependenceDependence`][torchregress.joint.IndependenceDependence] | Rung 0: \(q(z \mid x) = \mathcal N(0, I)\). |
| [`JointConformal`][torchregress.joint.JointConformal] | Conformal regions of several targets, from one score of the whole vector. |
| [`JointPredictive`][torchregress.joint.JointPredictive] | A batch of ``n`` joint predictive distributions over ``d`` targets. |
| [`JointRegion`][torchregress.joint.JointRegion] | Calibrated joint regions \(R_\alpha(x_i) = \{y : s(x_i, y) \le t_i\}\). |
| [`JointRegressor`][torchregress.joint.JointRegressor] | Joint predictive distributions \(p(y \mid x)\) for \(y \in \mathbb R^d\). |
| [`LatentRecalibrator`][torchregress.joint.LatentRecalibrator] | Recalibrates the norm of the latent residuals (Dheur and Ben Taieb 2025). |
| [`LatentScore`][torchregress.joint.LatentScore] | Latent norm, \(s(x, y) = \lVert T^{-1}(y; x) \rVert_2\) (L-CP). |
| [`MahalanobisScore`][torchregress.joint.MahalanobisScore] | Standardized residual (ellipsoid), from the predictive mean and covariance. |
| [`MarginalEngine`][torchregress.joint.MarginalEngine] | Anything that predicts per-target distributions. |
| [`MaxResidualScore`][torchregress.joint.MaxResidualScore] | Largest standardized absolute residual (a box with a joint guarantee). |
| [`MixtureDependence`][torchregress.joint.MixtureDependence] | Rung 4: Gaussian mixture on the normal scores with parameters that depend on ``x``. |
| [`MixtureNetworkEngine`][torchregress.joint.MixtureNetworkEngine] | Built-in marginal engine: one network predicting a Gaussian mixture per target. |
| [`QuantileNetworkEngine`][torchregress.joint.QuantileNetworkEngine] | Built-in marginal engine: one network predicting a grid of quantiles per target. |
| [`SLSConformal`][torchregress.joint.SLSConformal] | Conformal regions of a trained `SLSLoss`. |
| [`SampleBallScore`][torchregress.joint.SampleBallScore] | Distance to the nearest predictive draw (PCP; Wang et al. 2023). |
| [`ScaleRecalibrator`][torchregress.joint.ScaleRecalibrator] | One scale factor per target about the centre of the prediction. |
| [`SchaakeShuffle`][torchregress.joint.SchaakeShuffle] | Rung 1: the empirical copula of the training scores (Schaake shuffle). |
| [`SklarJoint`][torchregress.joint.SklarJoint] | Joint predictive from per-target marginals and a distribution of their normal scores. |
| [`as_joint`][torchregress.joint.as_joint] | The operations of a [`JointPredictive`][torchregress.joint.JointPredictive] on any distribution over ``d`` targets. |
| [`latent_calibration_error`][torchregress.joint.latent_calibration_error] | Latent calibration error of a predictive with a latent map (Dheur and Ben Taieb 2025). |
| [`select_dependence`][torchregress.joint.select_dependence] | Choose the lowest rung that held-out scores support. |

::: torchregress.joint.ConditionalGaussianCopula
    options:
      heading_level: 2
      show_bases: false

::: torchregress.joint.ConformalScore
    options:
      heading_level: 2

::: torchregress.joint.CrossConformalRegion
    options:
      heading_level: 2

::: torchregress.joint.DensityScore
    options:
      heading_level: 2

::: torchregress.joint.Dependence
    options:
      heading_level: 2

::: torchregress.joint.FlowDependence
    options:
      heading_level: 2
      show_bases: false

::: torchregress.joint.GaussianCopula
    options:
      heading_level: 2

::: torchregress.joint.HPDScore
    options:
      heading_level: 2

::: torchregress.joint.IndependenceDependence
    options:
      heading_level: 2

::: torchregress.joint.JointConformal
    options:
      heading_level: 2

::: torchregress.joint.JointPredictive
    options:
      heading_level: 2

::: torchregress.joint.JointRegion
    options:
      heading_level: 2

::: torchregress.joint.JointRegressor
    options:
      heading_level: 2

::: torchregress.joint.LatentRecalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.joint.LatentScore
    options:
      heading_level: 2

::: torchregress.joint.MahalanobisScore
    options:
      heading_level: 2

::: torchregress.joint.MarginalEngine
    options:
      heading_level: 2

::: torchregress.joint.MaxResidualScore
    options:
      heading_level: 2

::: torchregress.joint.MixtureDependence
    options:
      heading_level: 2
      show_bases: false

::: torchregress.joint.MixtureNetworkEngine
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [fit]

::: torchregress.joint.QuantileNetworkEngine
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [fit]

::: torchregress.joint.SLSConformal
    options:
      heading_level: 2

::: torchregress.joint.SampleBallScore
    options:
      heading_level: 2

::: torchregress.joint.ScaleRecalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.joint.SchaakeShuffle
    options:
      heading_level: 2

::: torchregress.joint.SklarJoint
    options:
      heading_level: 2

::: torchregress.joint.as_joint
    options:
      heading_level: 2

::: torchregress.joint.latent_calibration_error
    options:
      heading_level: 2

::: torchregress.joint.select_dependence
    options:
      heading_level: 2
