r"""Central prediction intervals of predictive distributions.

:func:`interval` returns the central :math:`1 - \alpha` interval

.. math::

    \bigl[F^{-1}(\alpha / 2),\; F^{-1}(1 - \alpha / 2)\bigr]

of any univariate predictive distribution, from its ``icdf`` or, when it has none,
by bisection on its CDF, and :func:`contains` says whether targets lie in it.

The output of an interval conformal predictor is a distribution whose central interval
at its calibrated level is the conformal set, and ``alpha`` defaults to that level. The
output of a level-set conformal predictor is the input distribution carrying its
calibrated set: :func:`contains` is membership in that set, and :func:`interval` its
smallest enclosing interval (a box for vector targets).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Protocol

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent

from ._special import _icdf_by_bisection
from .operators import _cdf
from .pytree import _LEVEL, _SET, _reference_tensor

__all__ = ["contains", "interval"]

# Attribute that a conformal predictor sets on its outputs: the miscoverage rate it
# calibrated them for, which ``interval`` then uses by default.
_LEVEL_ATTR = _LEVEL

# Attribute that a level-set conformal predictor sets on its outputs: the calibrated set.
_SET_ATTR = _SET


class _CarriedSet(Protocol):
    """A calibrated prediction set carried by a distribution (one set per row)."""

    alphas: tuple[float, ...]

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]: ...

    def contains(self, y: Tensor, alpha: float) -> Tensor: ...

    def map(self, fn: Any, *others: Any) -> "_CarriedSet":
        """The set of ``tree_map(fn, carrier, *others' carriers)``."""
        ...


def _carried_set(dist: Any, alpha: Optional[float]) -> Optional[tuple[_CarriedSet, float]]:
    """The set ``dist`` carries at level ``alpha`` (its only level when ``None``)."""
    carried = getattr(dist, _SET_ATTR, None)
    if carried is None:
        return None
    if alpha is None:
        if len(carried.alphas) != 1:
            raise ValueError(
                f"this prediction carries sets at several levels, alpha={list(carried.alphas)}: "
                "pass alpha= to choose one"
            )
        return carried, carried.alphas[0]
    for level in carried.alphas:
        if math.isclose(level, alpha, rel_tol=1e-9, abs_tol=1e-12):
            return carried, level
    return None


def _level(dist: Any, alpha: Optional[float]) -> float:
    """``alpha``, else the calibrated level of a conformal output, else ``0.1``."""
    if alpha is not None:
        return float(alpha)
    return float(getattr(dist, _LEVEL_ATTR, 0.1))


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")


def _quantile(dist: Distribution, level: float) -> Tensor:
    """``dist.icdf`` at ``level`` for every row, by bisection on the CDF when there is
    no ``icdf``."""
    ref = _reference_tensor(dist)
    q = torch.full(dist.batch_shape, level, dtype=ref.dtype, device=ref.device)
    try:
        return dist.icdf(q)
    except NotImplementedError:
        return _icdf_by_bisection(dist, q, cdf=lambda x: _cdf(dist, x))


def interval(dist: Distribution, alpha: Optional[float] = None) -> tuple[Tensor, Tensor]:
    r"""Central ``1 - alpha`` prediction interval of a predictive distribution.

    ``alpha`` is the miscoverage rate, as everywhere in torchregress: ``0.1`` gives
    the 90% interval :math:`[F^{-1}(\alpha/2), F^{-1}(1 - \alpha/2)]`. Quantiles come
    from ``icdf``, or by bisection on the CDF for families without one
    (``MixtureSameFamily``, ``StudentT``). Bisected bounds carry the gradient of the
    implicit function theorem,
    :math:`\partial x / \partial \theta = -(\partial F / \partial \theta) / f(x)`, so an
    interval score can train a mixture head. For ``Independent`` distributions the
    interval is taken per component: marginal intervals, not a joint region (see
    :mod:`torchregress.joint` for joint regions). For the output of a conformal
    predictor, ``alpha`` defaults to the level it was calibrated for, and the interval
    at that level is the conformal set, with the finite-sample coverage guarantee of
    that predictor; at other levels it is an interval of the calibrated distribution,
    without a guarantee. For the output of a level-set predictor (:class:`CTI
    <torchregress.conformal.CTI>`, :class:`R2CConformal
    <torchregress.conformal.R2CConformal>`, the multivariate and joint regions) it is
    the smallest interval, or box, that holds the calibrated set; :func:`contains`
    tests membership in the set itself.

    Args:
        dist: A predictive distribution with a scalar event, an ``Independent``
            distribution over a scalar base, or an output of
            :mod:`torchregress.conformal`.
        alpha: Miscoverage rate in ``(0, 1)``. Default: the calibrated level of a
            conformal output, else ``0.1``.

    Returns:
        ``(lower, upper)``, each of shape ``batch_shape + event_shape``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import interval
        >>> lo, hi = interval(Normal(torch.zeros(2), torch.ones(2)), alpha=0.1)
        >>> hi
        tensor([1.6449, 1.6449])
    """
    carried = _carried_set(dist, alpha)
    if carried is not None:
        found, level = carried
        return found.interval(level)
    alpha = _level(dist, alpha)
    _check_alpha(alpha)
    base = dist
    while isinstance(base, Independent):
        base = base.base_dist
    if base.event_shape:
        raise TypeError(
            f"interval needs a scalar event, got {type(dist).__name__} with event shape "
            f"{tuple(dist.event_shape)}; take marginal(dist, j) for one component, or a "
            "joint region from torchregress.joint"
        )
    return _quantile(base, alpha / 2.0), _quantile(base, 1.0 - alpha / 2.0)


def _candidates(y: Any, shape: torch.Size, like: Tensor) -> Tensor:
    """``y`` as values of a prediction whose sets have ``shape``, with optional leading
    sample axes (``[n]`` and ``[n, 1]`` agree for one target per row)."""
    y = torch.as_tensor(y, device=like.device)
    if not y.is_floating_point():
        y = y.to(like.dtype)
    if tuple(y.shape[y.dim() - len(shape) :]) == tuple(shape) and y.dim() >= len(shape):
        return y
    if y.numel() == shape.numel():
        return y.reshape(shape)
    raise ValueError(
        f"y has shape {tuple(y.shape)}, but the prediction sets have shape {tuple(shape)} "
        "(y may lead with sample axes)"
    )


def contains(dist: Distribution, y: Any, alpha: Optional[float] = None) -> Tensor:
    r"""Whether ``y`` lies in the prediction set of ``dist``.

    For the output of a level-set conformal predictor, the calibrated set itself, one
    answer per row: ``y [*S, n, *event] -> [*S, n]``. Otherwise the closed central
    ``1 - alpha`` interval of :func:`interval`, per component: ``y [*S, *batch, *event]
    -> [*S, *batch, *event]``; for the output of an interval conformal predictor at its
    calibrated level, that is the conformal set. ``alpha`` defaults as in
    :func:`interval`, and the mean of ``contains`` over test rows estimates coverage.

    Args:
        dist: A predictive distribution, or an output of :mod:`torchregress.conformal`.
        y: Targets, optionally with leading sample axes.
        alpha: Miscoverage rate in ``(0, 1)``. Default: the calibrated level of a
            conformal output, else ``0.1``.

    Returns:
        A boolean tensor.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import contains
        >>> contains(Normal(torch.zeros(3), 1.0), torch.tensor([0.0, 1.0, 2.0]))
        tensor([ True,  True, False])
    """
    carried = _carried_set(dist, alpha)
    if carried is not None:
        found, level = carried
        return found.contains(torch.as_tensor(y), level)
    lower, upper = interval(dist, alpha)
    y = _candidates(y, lower.shape, lower)
    return (lower <= y) & (y <= upper)
