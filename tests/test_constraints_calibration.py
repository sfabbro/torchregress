from __future__ import annotations

import torch
from torch.distributions import Normal

from torchregress.calibration import (
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.constraints import NonCrossingSort


def test_non_crossing_sort() -> None:
    q = torch.tensor([[0.5, 0.2, 0.7], [1.2, 0.8, 0.9]])
    sorted_q = NonCrossingSort(dim=-1)(q)
    diffs = sorted_q[:, 1:] - sorted_q[:, :-1]
    assert torch.all(diffs >= 0)


def test_variance_temperature_scaler_fit_call() -> None:
    torch.manual_seed(0)
    mean = torch.randn(128)
    target = mean + 0.2 * torch.randn(128)
    pred = Normal(mean, torch.full_like(mean, 0.1))

    scaler = VarianceTemperatureScaler().fit(pred, target, max_iter=50)
    calibrated = scaler(pred)
    assert isinstance(calibrated, Normal)
    assert torch.all(calibrated.variance > 0)


def test_isotonic_and_pit_calibrators() -> None:
    torch.manual_seed(0)
    pred = torch.linspace(-2, 2, 128)
    target = pred + 0.3 * torch.randn(128)

    iso = IsotonicMeanCalibrator().fit(pred, target)
    pred_iso = iso(pred)
    assert pred_iso.shape == pred.shape

    dist = Normal(pred, torch.full_like(pred, 0.5))
    pit_cal = PITCalibrator().fit(dist, target)
    pit_adj = pit_cal(dist).cdf(target)
    assert torch.all(pit_adj > 0.0)
    assert torch.all(pit_adj < 1.0)
