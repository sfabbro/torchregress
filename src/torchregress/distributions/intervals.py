r"""Central prediction intervals of predictive distributions.

:func:`interval` returns the central :math:`1 - \alpha` interval

.. math::

    \bigl[F^{-1}(\alpha / 2),\; F^{-1}(1 - \alpha / 2)\bigr]

of any univariate predictive distribution, from its ``icdf`` or, when it has none,
by bisection on its CDF. Distributions that carry their own prediction set (the
outputs of the conformal predictors) register a rule, so the same call returns
their calibrated set.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent

from ._special import _icdf_by_bisection
from .operators import _cdf
from .pytree import _reference_tensor

__all__ = ["interval"]

_Rule = Callable[[Distribution, float], tuple[Tensor, Tensor]]

# Interval rules of distributions that carry a calibrated prediction set, matched
# with isinstance (a base class covers its subclasses).
_INTERVALS: dict[type, _Rule] = {}


def _register_interval(cls: type) -> Callable[[_Rule], _Rule]:
    def decorator(fn: _Rule) -> _Rule:
        _INTERVALS[cls] = fn
        return fn

    return decorator


def _rule(dist: Distribution) -> _Rule | None:
    for cls in type(dist).__mro__:
        if cls in _INTERVALS:
            return _INTERVALS[cls]
    return None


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


def interval(dist: Distribution, alpha: float = 0.1) -> tuple[Tensor, Tensor]:
    r"""Central ``1 - alpha`` prediction interval of a predictive distribution.

    ``alpha`` is the miscoverage rate, as everywhere in torchregress: ``0.1`` gives
    the 90% interval :math:`[F^{-1}(\alpha/2), F^{-1}(1 - \alpha/2)]`. Quantiles come
    from ``icdf``, or by bisection on the CDF for families without one
    (``MixtureSameFamily``, ``StudentT``). Bisected bounds carry the gradient of the
    implicit function theorem,
    :math:`\partial x / \partial \theta = -(\partial F / \partial \theta) / f(x)`, so an
    interval score can train a mixture head. For ``Independent`` distributions the
    interval is taken per component: marginal intervals, not a joint region (see
    :mod:`torchregress.joint` for joint regions). The output of a conformal predictor
    returns its calibrated prediction set, which holds the finite-sample coverage
    guarantee of that predictor.

    Args:
        dist: A predictive distribution with a scalar event, an ``Independent``
            distribution over a scalar base, or a calibrated output of
            :mod:`torchregress.conformal`.
        alpha: Miscoverage rate in ``(0, 1)``.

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
    _check_alpha(alpha)
    rule = _rule(dist)
    if rule is not None:
        return rule(dist, alpha)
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
