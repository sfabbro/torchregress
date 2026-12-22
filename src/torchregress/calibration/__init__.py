"""Post-hoc calibration: objects fitted on the predictions of held-out rows, ``cal.fit(pred, y)``,
and then called on others, ``cal(pred)``, which returns calibrated distributions.

Calls chain as ordinary Python, ``pit(scaler(model(x)))``. Each prediction remembers the rows
its calibrators were fitted on, so that a conformal predictor downstream refuses to reuse them.
"""

from .isotonic import IsotonicMeanCalibrator
from .pit import BinnedPITCalibrator, PITCalibrator
from .scaling import VarianceTemperatureScaler

__all__ = [
    "BinnedPITCalibrator",
    "IsotonicMeanCalibrator",
    "PITCalibrator",
    "VarianceTemperatureScaler",
]
