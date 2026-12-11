"""Conformal prediction for regression.

Standalone predictors: fit a model however you like, then ``calibrate`` on a
held-out split and call ``predict_interval`` (or ``predict_set``) on new
points. Split, CQR and CTI-style methods give finite-sample marginal coverage
``>= 1 - alpha`` under exchangeability; CV+ gives ``>= 1 - 2 alpha``; weighted
calibration with the true density ratio keeps ``>= 1 - alpha`` under covariate
shift. See each class for its exact guarantee.

Example:
    >>> import torch
    >>> from torchregress.conformal import SplitConformal
    >>> cp = SplitConformal(alpha=0.1)
    >>> cp.calibrate(torch.randn(200, 1), torch.randn(200, 1))
    >>> lower, upper = cp.predict_interval(torch.zeros(5, 1))

To train and calibrate through one object, use
:class:`torchregress.losses.ConformalLoss`.
"""

from .predictors import (
    CQR,
    CTI,
    UACQR,
    ConformalizedDensity,
    ConformalPredictor,
    ContrastiveFlowConformal,
    CVPlus,
    DensityConformal,
    DistributionalConformal,
    EnsembleBatchCP,
    LevelSetConformalPredictor,
    LocalConformal,
    LocalConformalMAD,
    MonteCarloConformal,
    MultiTargetConformal,
    MultivariateScoreConformal,
    PrevalenceAdjustedCP,
    R2CConformal,
    SLSConformal,
    SplitConformal,
    finite_sample_quantile,
)
from .waldo import (
    WaldoConformal,
    WaldoCriticalValueRegressor,
    WaldoDensityConformal,
    WaldoPosteriorCalibrator,
    waldo_statistic,
)

__all__ = [
    "CQR",
    "CTI",
    "CVPlus",
    "ConformalPredictor",
    "ConformalizedDensity",
    "ContrastiveFlowConformal",
    "DensityConformal",
    "DistributionalConformal",
    "EnsembleBatchCP",
    "LevelSetConformalPredictor",
    "LocalConformal",
    "LocalConformalMAD",
    "MonteCarloConformal",
    "MultiTargetConformal",
    "MultivariateScoreConformal",
    "PrevalenceAdjustedCP",
    "R2CConformal",
    "SLSConformal",
    "SplitConformal",
    "UACQR",
    "WaldoConformal",
    "WaldoCriticalValueRegressor",
    "WaldoDensityConformal",
    "WaldoPosteriorCalibrator",
    "finite_sample_quantile",
    "waldo_statistic",
]
