"""Conformal prediction for regression.

Standalone predictors: fit a model however you like, then fit the predictor on
held-out rows and call it on new predictions::

    cp = SplitConformal(alpha=0.1).fit(model(x_cal), y_cal)
    lower, upper = interval(cp(model(x_test)))

Predictions are ``torch.distributions`` objects or tensors of point predictions,
and the call returns a distribution whose central ``1 - alpha`` interval is the
conformal set. Fitting refuses calibration rows that an upstream post-hoc step
was fitted on. Split, CQR and CTI-style methods give finite-sample marginal
coverage ``>= 1 - alpha`` under exchangeability; CV+ gives ``>= 1 - 2 alpha``;
weighted calibration with the true density ratio keeps ``>= 1 - alpha`` under
covariate shift. See each class for its exact guarantee. The level-set predictors
(:class:`CTI`, :class:`R2CConformal`, :class:`MultivariateScoreConformal`) return
the input carrying its set, which :func:`~torchregress.distributions.contains`
tests; :class:`SLSConformal` takes features and returns regions. For a normalizing
flow or any density head, fit :class:`CTI` on ``head.distribution(context)``.

Example:
    >>> import torch
    >>> from torchregress.conformal import SplitConformal
    >>> from torchregress.distributions import interval
    >>> cp = SplitConformal(alpha=0.1).fit(torch.randn(200), torch.randn(200))
    >>> lower, upper = interval(cp(torch.zeros(5)))

To train and calibrate through one object, use
:class:`torchregress.losses.ConformalLoss`. WALDO confidence regions for
parameters live in :mod:`torchregress.inference`.
"""

from .predictors import (
    CQR,
    CTI,
    UACQR,
    ConformalPredictor,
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

__all__ = [
    "CQR",
    "CTI",
    "CVPlus",
    "ConformalPredictor",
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
    "finite_sample_quantile",
]
