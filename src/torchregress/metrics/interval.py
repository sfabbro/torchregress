r"""Prediction-interval metrics.

``pred`` is a ``(lower, upper)`` tuple or a :class:`torch.distributions.Distribution`,
whose central ``1 - alpha`` interval is taken from its ``icdf``. As everywhere in
torchregress, ``alpha`` is the miscoverage rate (``0.1`` is a 90% interval).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions._special import _icdf_by_bisection
from torchregress.metrics.distribution import _ScoreMetric
from torchregress.metrics.utils import reduce_scores

__all__ = [
    "Coverage",
    "IntervalScore",
    "IntervalWidth",
    "coverage",
    "interval_metrics_report",
    "interval_score",
    "interval_width",
]


def _quantile(dist: Distribution, q: Tensor) -> Tensor:
    try:
        return dist.icdf(q)
    except NotImplementedError:
        return _icdf_by_bisection(dist, q)


def _bounds(pred: Any, alpha: float) -> Tuple[Tensor, Tensor]:
    if isinstance(pred, Distribution):
        ref = pred.mean
        lo = _quantile(pred, torch.full_like(ref, alpha / 2.0))
        hi = _quantile(pred, torch.full_like(ref, 1.0 - alpha / 2.0))
        return lo, hi
    if isinstance(pred, (tuple, list)) and len(pred) == 2:
        lo = torch.as_tensor(pred[0])
        if not lo.is_floating_point():
            lo = lo.to(torch.get_default_dtype())
        hi = torch.as_tensor(pred[1], dtype=lo.dtype, device=lo.device)
        lo, hi = torch.broadcast_tensors(lo, hi)
        if bool((hi < lo).any()):
            raise ValueError("upper bounds must be greater than or equal to lower bounds")
        return lo, hi
    raise TypeError(
        f"pred must be a (lower, upper) tuple or a Distribution, got {type(pred).__name__}"
    )


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")


def _y_like(y_true: Any, ref: Tensor) -> Tensor:
    y = torch.as_tensor(y_true, device=ref.device).to(ref.dtype)
    if y.shape != ref.shape:
        if y.shape == ref.shape + (1,):
            y = y.squeeze(-1)
        elif ref.dim() and ref.shape[-1] == 1 and y.shape == ref.shape[:-1]:
            y = y.unsqueeze(-1)
    if y.shape != torch.broadcast_shapes(y.shape, ref.shape):
        raise ValueError(f"y_true shape {tuple(y.shape)} does not fit bounds {tuple(ref.shape)}")
    return y


def interval_score(
    pred: Any,
    y_true: Any,
    *,
    alpha: float = 0.1,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Interval (Winkler) score of a central ``1 - alpha`` interval.

    .. math:: (u - l) + \tfrac{2}{\alpha}\big[(l - y)_+ + (y - u)_+\big]

    Example:
        >>> import torch
        >>> from torchregress.metrics import interval_score
        >>> interval_score((torch.zeros(2), torch.ones(2)), torch.tensor([0.5, 2.0]), alpha=0.5)
        tensor(3.)
    """
    _check_alpha(alpha)
    lo, hi = _bounds(pred, alpha)
    y = _y_like(y_true, lo)
    score = (hi - lo) + (2.0 / alpha) * ((lo - y).clamp(min=0) + (y - hi).clamp(min=0))
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def coverage(
    pred: Any,
    y_true: Any,
    *,
    alpha: float = 0.1,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Fraction of targets inside the interval (closed at both ends).

    ``alpha`` only matters for a distribution; a tuple is used as given.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import coverage
        >>> coverage((torch.zeros(4), torch.ones(4)), torch.tensor([0.0, 0.5, 1.0, 2.0]))
        tensor(0.7500)
    """
    _check_alpha(alpha)
    lo, hi = _bounds(pred, alpha)
    y = _y_like(y_true, lo)
    inside = ((y >= lo) & (y <= hi)).to(lo.dtype)
    return reduce_scores(inside, mask=mask, weights=weights, reduction=reduction)


def interval_width(
    pred: Any,
    *,
    alpha: float = 0.1,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    """Interval width ``upper - lower`` (sharpness; lower is sharper).

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import interval_width
        >>> round(
        ...     float(interval_width(Normal(torch.zeros(3), torch.ones(3)), alpha=0.1)), 3
        ... )  # 2 * 1.645
        3.29
    """
    _check_alpha(alpha)
    lo, hi = _bounds(pred, alpha)
    return reduce_scores(hi - lo, mask=mask, weights=weights, reduction=reduction)


def interval_metrics_report(
    predictions: Dict[str, Any],
    y_true: Any,
    *,
    alpha: float = 0.1,
) -> Dict[str, Dict[str, float]]:
    """Interval score, coverage and width for several models, as JSON-ready floats.

    ``predictions`` maps a model name to a ``(lower, upper)`` tuple or a distribution.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import interval_metrics_report
        >>> y = torch.tensor([0.5, 2.0])
        >>> report = interval_metrics_report({"narrow": (torch.zeros(2), torch.ones(2))}, y)
        >>> sorted(report["narrow"])
        ['coverage', 'interval_score', 'interval_width']
    """
    report: Dict[str, Dict[str, float]] = {}
    for name, pred in predictions.items():
        report[name] = {
            "interval_score": float(interval_score(pred, y_true, alpha=alpha)),
            "coverage": float(coverage(pred, y_true, alpha=alpha)),
            "interval_width": float(interval_width(pred, alpha=alpha)),
        }
    return report


class IntervalScore(_ScoreMetric):
    """Mean interval score, :func:`interval_score`; ``update(pred, y_true)``.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import IntervalScore
        >>> metric = IntervalScore(alpha=0.1)
        >>> metric.update((torch.zeros(2), torch.ones(2)), torch.tensor([0.5, 1.5]))
        >>> metric.compute()  # width 1, plus 2 / 0.1 * 0.5 for the miss, averaged
        tensor(6.)
    """

    def __init__(self, alpha: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        _check_alpha(alpha)
        self.alpha = alpha

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return interval_score(pred, y_true, alpha=self.alpha, reduction="none")


class Coverage(_ScoreMetric):
    """Empirical coverage, :func:`coverage`; ``update(pred, y_true)``.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import Coverage
        >>> metric = Coverage()
        >>> metric.update((torch.zeros(4), torch.ones(4)), torch.tensor([0.5, 0.2, 2.0, -1.0]))
        >>> metric.compute()
        tensor(0.5000)
    """

    higher_is_better = None  # the target is 1 - alpha, not 1

    def __init__(self, alpha: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        _check_alpha(alpha)
        self.alpha = alpha

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return coverage(pred, y_true, alpha=self.alpha, reduction="none")


class IntervalWidth(_ScoreMetric):
    """Mean interval width, :func:`interval_width`; ``update(pred, y_true)``.

    ``y_true`` is ignored; it is there so every metric updates the same way.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import IntervalWidth
        >>> metric = IntervalWidth()
        >>> metric.update((torch.zeros(3), torch.tensor([1.0, 2.0, 3.0])), torch.zeros(3))
        >>> metric.compute()
        tensor(2.)
    """

    def __init__(self, alpha: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        _check_alpha(alpha)
        self.alpha = alpha

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return interval_width(pred, alpha=self.alpha, reduction="none")
