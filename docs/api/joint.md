---
icon: lucide/scatter-chart
---

# Joint (several targets)

Joint predictive distributions over several targets, regions and diagnostics.

```python
import torchregress.joint
```

<!-- generated below: scripts/gen_api_pages.py -->

## Predictive

<small>`torchregress.joint.predictive`</small>

::: torchregress.joint.AffineJoint
    options:
      heading_level: 3

::: torchregress.joint.ConditionalModelJoint
    options:
      heading_level: 3

::: torchregress.joint.DistributionJoint
    options:
      heading_level: 3

::: torchregress.joint.FlowJoint
    options:
      heading_level: 3

::: torchregress.joint.GaussianJoint
    options:
      heading_level: 3

::: torchregress.joint.JointPredictive
    options:
      heading_level: 3

::: torchregress.joint.MaskedMarginalJoint
    options:
      heading_level: 3

::: torchregress.joint.MixtureJoint
    options:
      heading_level: 3

::: torchregress.joint.ProjectedJoint
    options:
      heading_level: 3

::: torchregress.joint.SampleJoint
    options:
      heading_level: 3

## Marginals

<small>`torchregress.joint.marginals`</small>

::: torchregress.joint.BinnedMarginals
    options:
      heading_level: 3

::: torchregress.joint.GaussianMarginals
    options:
      heading_level: 3

::: torchregress.joint.Marginals
    options:
      heading_level: 3

::: torchregress.joint.MixtureMarginals
    options:
      heading_level: 3

::: torchregress.joint.QuantileMarginals
    options:
      heading_level: 3

::: torchregress.joint.SampleMarginals
    options:
      heading_level: 3

## Dependence

<small>`torchregress.joint.dependence`</small>

::: torchregress.joint.ConditionalGaussianCopula
    options:
      heading_level: 3

::: torchregress.joint.Dependence
    options:
      heading_level: 3

::: torchregress.joint.FlowDependence
    options:
      heading_level: 3

::: torchregress.joint.GaussianCopula
    options:
      heading_level: 3

::: torchregress.joint.IndependenceDependence
    options:
      heading_level: 3

::: torchregress.joint.MixtureDependence
    options:
      heading_level: 3

::: torchregress.joint.SchaakeShuffle
    options:
      heading_level: 3

::: torchregress.joint.SklarJoint
    options:
      heading_level: 3

::: torchregress.joint.TemplateJoint
    options:
      heading_level: 3

::: torchregress.joint.select_dependence
    options:
      heading_level: 3

## Regions

<small>`torchregress.joint.regions`</small>

::: torchregress.joint.ConformalScore
    options:
      heading_level: 3

::: torchregress.joint.CrossConformalRegion
    options:
      heading_level: 3

::: torchregress.joint.DensityScore
    options:
      heading_level: 3

::: torchregress.joint.HPDScore
    options:
      heading_level: 3

::: torchregress.joint.JointConformal
    options:
      heading_level: 3

::: torchregress.joint.JointRegion
    options:
      heading_level: 3

::: torchregress.joint.LatentScore
    options:
      heading_level: 3

::: torchregress.joint.MahalanobisScore
    options:
      heading_level: 3

::: torchregress.joint.MaxResidualScore
    options:
      heading_level: 3

::: torchregress.joint.SampleBallScore
    options:
      heading_level: 3

## Adapters from the library's heads

<small>`torchregress.joint.adapters`</small>

::: torchregress.joint.CopulaSplineJoint
    options:
      heading_level: 3

::: torchregress.joint.SLSRegion
    options:
      heading_level: 3

::: torchregress.joint.as_joint
    options:
      heading_level: 3

## Calibration diagnostics for joint predictive distributions

<small>`torchregress.joint.diagnostics`</small>

::: torchregress.joint.CoverageByMask
    options:
      heading_level: 3

::: torchregress.joint.CoverageGap
    options:
      heading_level: 3

::: torchregress.joint.DependenceError
    options:
      heading_level: 3

::: torchregress.joint.HPDCalibration
    options:
      heading_level: 3

::: torchregress.joint.NEESConsistency
    options:
      heading_level: 3

::: torchregress.joint.PreRankHistograms
    options:
      heading_level: 3

::: torchregress.joint.WorstSlabCoverage
    options:
      heading_level: 3

::: torchregress.joint.conditional_coverage_gap
    options:
      heading_level: 3

::: torchregress.joint.coverage_by_mask
    options:
      heading_level: 3

::: torchregress.joint.dependence_error
    options:
      heading_level: 3

::: torchregress.joint.hpd_calibration
    options:
      heading_level: 3

::: torchregress.joint.nees_consistency
    options:
      heading_level: 3

::: torchregress.joint.prerank_histograms
    options:
      heading_level: 3

::: torchregress.joint.worst_slab_coverage
    options:
      heading_level: 3

## Estimator

<small>`torchregress.joint.estimator`</small>

::: torchregress.joint.JointRegressor
    options:
      heading_level: 3

::: torchregress.joint.MarginalEngine
    options:
      heading_level: 3

::: torchregress.joint.MixtureNetworkEngine
    options:
      heading_level: 3

::: torchregress.joint.QuantileNetworkEngine
    options:
      heading_level: 3

## Post-hoc recalibration of joint predictive distributions

<small>`torchregress.joint.calibration`</small>

::: torchregress.joint.LatentRecalibratedJoint
    options:
      heading_level: 3

::: torchregress.joint.LatentRecalibrator
    options:
      heading_level: 3

::: torchregress.joint.MarginalRecalibratedJoint
    options:
      heading_level: 3

::: torchregress.joint.MarginalRecalibrator
    options:
      heading_level: 3

::: torchregress.joint.ScaleRecalibrator
    options:
      heading_level: 3

::: torchregress.joint.latent_calibration_error
    options:
      heading_level: 3
