---
icon: lucide/gauge
---

# Calibration {#torchregress.calibration}

::: torchregress.calibration
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`BinnedPITCalibrator`][torchregress.calibration.BinnedPITCalibrator] | Recalibrates through PIT values separately in bins of covariates. |
| [`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator] | Corrects predictive means that are ordered well but biased. |
| [`PITCalibrator`][torchregress.calibration.PITCalibrator] | Recalibrates each target of a prediction through its PIT values (Kuleshov et al. 2018). |
| [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler] | Rescales the predictive variance to the errors of held-out rows. |

::: torchregress.calibration.BinnedPITCalibrator
    options:
      heading_level: 2

::: torchregress.calibration.IsotonicMeanCalibrator
    options:
      heading_level: 2

::: torchregress.calibration.PITCalibrator
    options:
      heading_level: 2

::: torchregress.calibration.VarianceTemperatureScaler
    options:
      heading_level: 2
