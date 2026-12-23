"""Isotonic regression of the targets on point predictions."""

from __future__ import annotations

from typing import Optional, TypeVar, cast

import numpy as np
import torch
from scipy.optimize import isotonic_regression
from torch import Tensor
from torch.distributions import Distribution

from .._predictions import center, continuous, target_like
from .._rows import mark, not_fitted, records_fit, row_keys
from ..distributions._affine import shift
from ..utils.numerics import interp, to_f64

__all__ = ["IsotonicMeanCalibrator"]

_P = TypeVar("_P", Distribution, Tensor)


class IsotonicMeanCalibrator:
    r"""Corrects predictive means that are ordered well but biased.

    ``fit(pred, y)`` finds the non-decreasing map :math:`g` with the smallest squared error,

    .. math::
        \min_{g \,\uparrow} \sum_i \bigl(y_i - g(\mu_i)\bigr)^2 ,

    a step function of the predictions (tensors, or the means of distributions). Between its
    steps :math:`g` is interpolated linearly, and beyond the calibration rows it is constant,
    as in ``sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")``. Calling the object
    returns :math:`g(\mu)`, or the distribution shifted to that mean.

    Example:
        >>> import torch
        >>> from torchregress.calibration import IsotonicMeanCalibrator
        >>> _ = torch.manual_seed(0)
        >>> pred = torch.rand(3000)
        >>> y = pred**2 + 0.05 * torch.randn(3000)
        >>> cal = IsotonicMeanCalibrator().fit(pred, y)
        >>> cal(torch.tensor([0.1, 0.5, 0.9]))  # the truth: 0.01, 0.25, 0.81
        tensor([0.0077, 0.2476, 0.7948])

    References:
        Barlow, Bartholomew, Bremner & Brunk (1972). *Statistical Inference under Order
        Restrictions*. Wiley.

        Zadrozny & Elkan (2002). Transforming classifier scores into accurate multiclass
        probability estimates. *KDD*. https://doi.org/10.1145/775047.775151
    """

    def __init__(self) -> None:
        self._x: Optional[Tensor] = None  # both ends of every step
        self._y: Optional[Tensor] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @records_fit
    def fit(self, pred: _P, y: Tensor, *, rows: Optional[Tensor] = None) -> IsotonicMeanCalibrator:
        """Fit :math:`g` on held-out rows; ``rows`` are optional integer ids, for the check that
        conformal predictors make."""
        who = "IsotonicMeanCalibrator.fit"
        point = center(pred, who)
        y = target_like(y, point.shape, point.device, who)
        x, inverse, counts = np.unique(_numpy(point), return_inverse=True, return_counts=True)
        mean = np.bincount(inverse, weights=_numpy(y)) / counts  # equal predictions share a step
        step = isotonic_regression(mean, weights=counts)
        ends = np.stack([step.blocks[:-1], step.blocks[1:] - 1], 1).reshape(-1)
        self._x, self._y = torch.from_numpy(x[ends]), torch.from_numpy(step.x[ends])
        self._rows = row_keys(pred, y, rows)
        return self

    def __call__(self, pred: _P) -> _P:
        """``g(pred)`` for a tensor, or the distribution with mean ``g(pred.mean)``."""
        if self._x is None or self._y is None:
            raise not_fitted(self)
        point = center(pred, "IsotonicMeanCalibrator")
        x = to_f64(point)
        new = interp(x, self._x.to(x.device), self._y.to(x.device)).to(point)
        if isinstance(pred, Distribution):
            continuous(pred, "IsotonicMeanCalibrator")
            return cast(_P, mark(shift(pred, new - point), pred, self))
        return cast(_P, mark(new, point, self))


def _numpy(t: Tensor) -> np.ndarray:
    return t.detach().cpu().double().reshape(-1).numpy()
