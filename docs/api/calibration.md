---
icon: lucide/gauge
---

# Calibration

Post-hoc recalibration and shift calibration.

```python
import torchregress.calibration
```

<!-- generated below: scripts/gen_api_pages.py -->

## Multisource

<small>`torchregress.calibration.multisource`</small>

::: torchregress.calibration.CommonScaleSplineHead
    options:
      heading_level: 3

::: torchregress.calibration.ConditionBiasHead
    options:
      heading_level: 3

::: torchregress.calibration.RelativeSurveySplineHead
    options:
      heading_level: 3

::: torchregress.calibration.bspline_basis_with_derivative
    options:
      heading_level: 3

## Post-hoc calibration transforms for regression outputs

<small>`torchregress.calibration.posthoc`</small>

::: torchregress.calibration.VarianceTemperatureScaler
    options:
      heading_level: 3

::: torchregress.calibration.IsotonicMeanCalibrator
    options:
      heading_level: 3

::: torchregress.calibration.PITCalibrator
    options:
      heading_level: 3

::: torchregress.calibration.BinnedPITCalibrator
    options:
      heading_level: 3

::: torchregress.calibration.VarianceRestoringCalibrator
    options:
      heading_level: 3

## Semicp

<small>`torchregress.calibration.semicp`</small>

::: torchregress.calibration.SemiConformalCalibrator
    options:
      heading_level: 3

## Metrics

<small>`torchregress.calibration.metrics`</small>

::: torchregress.calibration.ExpectedCalibrationError
    options:
      heading_level: 3

::: torchregress.calibration.MarginalCalibrationError
    options:
      heading_level: 3

::: torchregress.calibration.bias
    options:
      heading_level: 3

::: torchregress.calibration.calibration_metrics_report
    options:
      heading_level: 3

::: torchregress.calibration.calibration_score
    options:
      heading_level: 3

::: torchregress.calibration.expected_calibration_error
    options:
      heading_level: 3

::: torchregress.calibration.marginal_calibration_error
    options:
      heading_level: 3

## Shift

<small>`torchregress.calibration.shift`</small>

::: torchregress.calibration.RepresentationShiftInflator
    options:
      heading_level: 3

::: torchregress.calibration.BinnedLabelShiftEstimator
    options:
      heading_level: 3
