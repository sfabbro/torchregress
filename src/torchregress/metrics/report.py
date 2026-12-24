"""Every score that applies to a prediction, in one call."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import torch
from torch import Tensor
from torch.distributions import Distribution

from ..distributions import tree_map
from ..distributions.masking import match_target
from ..distributions.pytree import _LEVEL, _SET
from ..utils.reduction import effective_weights
from ._common import point_of
from .calibration import calibration_error, hpd_level, pit, pit_ks
from .distribution import crps, energy_score, nll
from .interval import coverage, interval_score, interval_width
from .point import bias, mae, nmad, r2, rmse

__all__ = ["report"]


def _level_of(pred: Any) -> float:
    """The level that a conformal output carries, else 0.1."""
    levels = getattr(getattr(pred, _SET, None), "alphas", (getattr(pred, _LEVEL, 0.1),))
    if len(levels) > 1:
        raise ValueError(f"this prediction carries sets at alpha={list(levels)}: pass one of them")
    return float(levels[0])


def report(
    pred: Any,
    y_true: Any,
    /,
    *,
    alpha: Optional[float] = None,
    n_samples: int = 256,
    mask: Any = None,
    weights: Any = None,
) -> dict[str, float]:
    r"""Scores of one prediction as floats, under the names of the functions behind them.

    - A tensor of point predictions gives ``rmse``, ``mae``, ``r2``, ``bias`` and ``nmad``.
    - A ``(lower, upper)`` tuple gives ``coverage``, ``interval_width`` and ``interval_score``,
      and the level ``alpha`` of the latter.
    - A distribution gives the point scores (``mae`` and ``nmad`` of its median, the others of its
      mean), ``nll``, ``crps``, ``calibration_error`` and the interval scores of its central
      ``1 - alpha`` interval, with the ``alpha`` they are for. One target adds ``pit_ks``. Several
      are also scored together: ``energy_score`` and ``hpd_ks``, the
      :func:`~torchregress.metrics.pit_ks` of their highest-density levels; the scores of one
      target are then averages over the targets.

    A score that the distribution cannot give is left out: draws have no ``nll``, and a Cauchy has
    no mean. The output of a conformal predictor promises its ``coverage``, not the other scores
    of its distribution: compare models by the scores of their own predictions.

    Args:
        pred: Point predictions, an interval or a distribution.
        y_true: Targets.
        alpha: Miscoverage rate of the interval. Default: the calibrated level of a
            conformal output, else ``0.1``.
        n_samples: Number of draws for the CRPS, energy score and density levels of a
            distribution without an exact form.
        mask: True where a target was observed, ``[N]`` or in the shape of ``y_true``; the other
            values may be NaN. ``hpd_ks`` uses the rows with every target.
        weights: Row weights, for every score except ``nmad`` and the ``*_ks`` distances.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import report
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(500)
        >>> scores = report(Normal(torch.zeros(500), torch.ones(500)), y)
        >>> round(scores["crps"], 2), round(scores["coverage"], 2), scores["alpha"]
        (0.57, 0.91, 0.1)
        >>> sorted(report((y - 1.0, y + 1.0), y))
        ['alpha', 'coverage', 'interval_score', 'interval_width']
    """
    row = {"mask": mask, "weights": weights}

    def levels() -> Tensor:
        """Probability levels of the observed targets, uniform for a calibrated prediction."""
        if not pred.event_shape:
            level = pit(pred, y_true)
            return level if mask is None else level[effective_weights(level, mask) > 0]
        if mask is None:
            return hpd_level(pred, y_true, n_samples=n_samples)
        y = match_target(pred, y_true)
        rows = (effective_weights(y, mask) > 0).all(-1)
        return hpd_level(tree_map(lambda t: t[rows], pred), y[rows], n_samples=n_samples)

    def point(middle: bool) -> Optional[Tensor]:
        """The mean or the median, if there is one: a Cauchy has no mean."""
        try:
            value = point_of(pred, middle)
        except NotImplementedError:
            return None
        lost = ~value.isfinite() & (effective_weights(value, mask) > 0)
        return None if isinstance(pred, Distribution) and bool(lost.any()) else value

    scores: dict[str, Callable[[], Tensor]] = {}
    interval = isinstance(pred, (tuple, list))
    if isinstance(pred, Distribution):
        scores["nll"] = lambda: nll(pred, y_true, **row)
        scores["crps"] = lambda: crps(pred, y_true, n_samples=n_samples, **row)
        scores["calibration_error"] = lambda: calibration_error(pred, y_true, **row)
        if pred.event_shape:
            scores["energy_score"] = lambda: energy_score(pred, y_true, n_samples=n_samples, **row)
        scores["hpd_ks" if pred.event_shape else "pit_ks"] = lambda: pit_ks(levels())
    if not interval:
        with torch.no_grad():
            mean, median = point(middle=False), point(middle=True)
        if mean is not None:
            scores["rmse"] = lambda: rmse(mean, y_true, **row)
            scores["r2"] = lambda: r2(mean, y_true, **row)
            scores["bias"] = lambda: bias(mean, y_true, **row)
        if median is not None:
            scores["mae"] = lambda: mae(median, y_true, **row)
            scores["nmad"] = lambda: nmad(median, y_true, mask=mask)
    if interval or isinstance(pred, Distribution):
        alpha = _level_of(pred) if alpha is None else alpha
        scores["alpha"] = lambda: torch.tensor(alpha, dtype=torch.float64)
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
