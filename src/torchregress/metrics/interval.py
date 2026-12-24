r"""Scores of prediction intervals.

``pred`` is a ``(lower, upper)`` tuple or a :class:`torch.distributions.Distribution`,
whose central ``1 - alpha`` interval is :func:`torchregress.distributions.interval`
(the calibrated set, for the output of a conformal predictor). :func:`coverage` of a
distribution is :func:`torchregress.distributions.contains`, so for the output of a
level-set conformal predictor it counts membership in the set itself. As everywhere in
torchregress, ``alpha`` is the miscoverage rate (``0.1`` is a 90% interval); it
defaults to the calibrated level of a conformal output, and to ``0.1`` otherwise.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions.intervals import _check_alpha, _level, contains, interval
from torchregress.distributions.pytree import _reference_tensor
from torchregress.utils.numerics import traced

from ._common import as_float, reduce_scores

__all__ = ["coverage", "interval_score", "interval_width"]


def _bounds(pred: Any, alpha: Optional[float]) -> tuple[Tensor, Tensor]:
    """``(lower, upper)`` of a tuple or of a distribution at ``alpha``."""
    if isinstance(pred, Distribution):
        return interval(pred, alpha)
    if alpha is not None:
        _check_alpha(alpha)
    if not isinstance(pred, (tuple, list)) or len(pred) != 2:
        raise TypeError(
            f"pred must be a (lower, upper) tuple or a Distribution, got {type(pred).__name__}"
        )
    lo = as_float(pred[0])
    lo, hi = torch.broadcast_tensors(lo, torch.as_tensor(pred[1], dtype=lo.dtype, device=lo.device))
    if not traced() and bool((hi < lo).any()):
        raise ValueError("upper bounds must be greater than or equal to lower bounds")
    return lo, hi


def _targets(y_true: Any, lo: Tensor) -> Tensor:
    """``y_true`` shaped as the bounds; ``[N]`` and ``[N, 1]`` match."""
    y = torch.as_tensor(y_true, dtype=lo.dtype, device=lo.device)
    if y.shape == lo.shape + (1,):
        y = y.squeeze(-1)
    elif lo.shape == y.shape + (1,):
        y = y.unsqueeze(-1)
    if y.shape != torch.broadcast_shapes(y.shape, lo.shape):
        raise ValueError(f"y_true shape {tuple(y.shape)} does not fit bounds {tuple(lo.shape)}")
    return y


def interval_score(
    pred: Any,
    y_true: Any,
    *,
    alpha: Optional[float] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Interval (Winkler) score of a central ``1 - alpha`` interval.

    .. math:: (u - l) + \tfrac{2}{\alpha}\big[(l - y)_+ + (y - u)_+\big]

    ``alpha`` defaults to the calibrated level of a conformal output, else ``0.1``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import interval_score
        >>> interval_score((torch.zeros(2), torch.ones(2)), torch.tensor([0.5, 2.0]), alpha=0.5)
        tensor(3.)
    """
    lo, hi = _bounds(pred, alpha)
    y = _targets(y_true, lo)
    miss = (lo - y).clamp_min(0) + (y - hi).clamp_min(0)
    score = (hi - lo) + (2.0 / _level(pred, alpha)) * miss
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def coverage(
    pred: Any,
    y_true: Any,
    *,
    alpha: Optional[float] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Fraction of targets inside the prediction set, :math:`\overline{\mathbf 1\{y \in C(x)\}}`.

    For a distribution, membership is :func:`~torchregress.distributions.contains`: in
    the calibrated set of a level-set conformal output (one answer per row), else in
    the central ``1 - alpha`` interval, per component. ``alpha`` only matters for a
    distribution, and defaults to the calibrated level of a conformal output, else
    ``0.1``; a tuple is used as given.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import coverage
        >>> coverage((torch.zeros(4), torch.ones(4)), torch.tensor([0.0, 0.5, 1.0, 2.0]))
        tensor(0.7500)
    """
    if isinstance(pred, Distribution):
        inside = contains(pred, y_true, alpha).to(as_float(_reference_tensor(pred)).dtype)
    else:
        lo, hi = _bounds(pred, alpha)
        y = _targets(y_true, lo)
        inside = ((y >= lo) & (y <= hi)).to(lo.dtype)
    return reduce_scores(inside, mask=mask, weights=weights, reduction=reduction)


def interval_width(
    pred: Any,
    *,
    alpha: Optional[float] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Mean width of the intervals, :math:`\overline{u(x) - l(x)}`: lower is sharper.

    For the output of a level-set conformal predictor, the width of the smallest interval
    that holds its set. ``alpha`` defaults as in :func:`coverage`.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import interval_width
        >>> interval_width(Normal(torch.zeros(3), torch.ones(3)), alpha=0.1)  # 2 * 1.645
        tensor(3.2897)
    """
    lo, hi = _bounds(pred, alpha)
    return reduce_scores(hi - lo, mask=mask, weights=weights, reduction=reduction)
