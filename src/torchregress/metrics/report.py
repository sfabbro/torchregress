"""Every score that applies to a prediction, in one call."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import torch
from torch import Tensor
from torch.distributions import Distribution

from .calibration import calibration_error, hpd_level, pit, pit_ks
from .distribution import crps, energy_score, nll
from .interval import coverage, interval_score, interval_width
from .point import bias, mae, nmad, r2, rmse

__all__ = ["report"]


def report(
    pred: Any,
    y_true: Any,
    *,
    alpha: Optional[float] = None,
    n_samples: Optional[int] = None,
    weights: Any = None,
) -> dict[str, float]:
    r"""Scores of one prediction as floats, under the names of the functions behind them.

    - A tensor of point predictions gives ``rmse``, ``mae``, ``r2``, ``bias`` and ``nmad``.
    - A ``(lower, upper)`` tuple gives ``coverage``, ``interval_width`` and
      ``interval_score``.
    - A distribution gives the point scores of its mean, ``nll``, and for one target
      ``crps``, ``calibration_error``, ``pit_ks`` and the interval scores of its central
      ``1 - alpha`` interval. A vector of targets is scored jointly instead:
      ``energy_score`` and ``hpd_ks``, the :func:`~torchregress.metrics.pit_ks` of its
      highest-density levels.

    A score that the distribution cannot give is left out: draws have no ``nll``, and
    some families need ``n_samples`` draws for the CRPS, energy score or density levels.

    Args:
        pred: Point predictions, an interval or a distribution.
        y_true: Targets.
        alpha: Miscoverage rate of the interval. Default: the calibrated level of a
            conformal output, else ``0.1``.
        n_samples: Number of draws for the scores without an exact form.
        weights: Row weights, for every score except ``nmad`` and the ``*_ks`` distances.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import report
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(500)
        >>> scores = report(Normal(torch.zeros(500), torch.ones(500)), y)
        >>> round(scores["crps"], 2), round(scores["coverage"], 2)
        (0.57, 0.91)
        >>> sorted(report((y - 1.0, y + 1.0), y))
        ['coverage', 'interval_score', 'interval_width']
    """
    row = {"weights": weights}
    scores: dict[str, Callable[[], Tensor]] = {}
    point: Any = None if isinstance(pred, (tuple, list)) else pred
    if isinstance(pred, Distribution):
        try:
            point = pred.mean
        except NotImplementedError:
            point = None
        scores["nll"] = lambda: nll(pred, y_true, **row)
        if pred.event_shape:
            scores["energy_score"] = lambda: energy_score(pred, y_true, n_samples=n_samples, **row)
            scores["hpd_ks"] = lambda: pit_ks(hpd_level(pred, y_true, n_samples=n_samples))
        else:
            scores["crps"] = lambda: crps(pred, y_true, n_samples=n_samples, **row)
            scores["calibration_error"] = lambda: calibration_error(pred, y_true, **row)
            scores["pit_ks"] = lambda: pit_ks(pit(pred, y_true))
    if point is not None and bool(torch.isfinite(torch.as_tensor(point)).all()):
        scores["rmse"] = lambda: rmse(point, y_true, **row)
        scores["mae"] = lambda: mae(point, y_true, **row)
        scores["r2"] = lambda: r2(point, y_true, **row)
        scores["bias"] = lambda: bias(point, y_true, **row)
        scores["nmad"] = lambda: nmad(point, y_true)
    if point is None or (isinstance(pred, Distribution) and not pred.event_shape):
        scores["coverage"] = lambda: coverage(pred, y_true, alpha=alpha, **row)
        scores["interval_width"] = lambda: interval_width(pred, alpha=alpha, **row)
        scores["interval_score"] = lambda: interval_score(pred, y_true, alpha=alpha, **row)
    out: dict[str, float] = {}
    with torch.no_grad():
        for name, score in scores.items():
            try:
                out[name] = float(score())
            except NotImplementedError:  # a score this distribution cannot give
                continue
    return out
