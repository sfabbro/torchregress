"""Unified calibration surface for torchregress.

- **posthoc** — calibrators fitted on held-out rows, ``cal.fit(dist, y)``, then
  called on predictions, ``cal(dist)``, which return calibrated distributions
- **shift** — representation-shift temperature scaling at test time

Calibration scores are in :mod:`torchregress.metrics`.

EIV measurement-error calibration lives in ``torchregress.algorithms.rc.RegressionCalibration``.
"""

from .multisource import (
    CommonScaleSplineHead,
    ConditionBiasHead,
    RelativeSurveySplineHead,
    bspline_basis_with_derivative,
)
from .posthoc import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceRestoringCalibrator,
    VarianceTemperatureScaler,
)
from .shift import BinnedLabelShiftEstimator, RepresentationShiftInflator

__all__ = [
    "CommonScaleSplineHead",
    "ConditionBiasHead",
    "RelativeSurveySplineHead",
    "bspline_basis_with_derivative",
    # posthoc calibrators
    "VarianceTemperatureScaler",
    "IsotonicMeanCalibrator",
    "PITCalibrator",
    "BinnedPITCalibrator",
    "VarianceRestoringCalibrator",
    # shift-aware test-time calibration
    "RepresentationShiftInflator",
    "BinnedLabelShiftEstimator",
]
