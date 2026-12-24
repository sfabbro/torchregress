"""Values outside the support of a distribution (private).

torch refuses such a value when it validates its arguments, and returns anything (NaN, or a
positive density) when it does not. Here its density is 0, and a CDF is 0 below the support and
1 above it, so distributions with different supports can be mixed, convolved, truncated and
censored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional

import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Beta,
    Distribution,
    Gamma,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    StudentT,
    Transform,
    TransformedDistribution,
    constraints,
)

from ._special import _low_rank_terms, _t_log_density


class _OpenInterval(constraints.interval):
    def check(self, value: Tensor) -> Tensor:
        return (self.lower_bound < value) & (value < self.upper_bound)


def _constraint(dist: Distribution) -> Any:
    """The support of ``dist``, or ``None`` for a distribution that does not declare it.

    A Gamma density is 0 or infinite at 0, and a Beta one at 0 and 1: these ends are left out.
    """
    if isinstance(dist, Gamma):
        return constraints.positive
    if isinstance(dist, Beta):
        return _OpenInterval(0.0, 1.0)
    try:
        return dist.support
    except NotImplementedError:
        return None


def _bounds(constraint: Any) -> tuple[Any, Any]:
    low, high = (getattr(constraint, name, None) for name in ("lower_bound", "upper_bound"))
    return low, high


def _between(low: Any, high: Any, discrete: bool) -> Any:
    """A point between two bounds, one of which may be missing or infinite."""
    if low is None:
        return high - 1
    if high is None:
        return low + 1
    if discrete:
        return low
    low, high = torch.as_tensor(low), torch.as_tensor(high)
    return torch.where(torch.isinf(high), low + 1, 0.5 * (low + high))


def into_support(constraint: Any, y: Tensor) -> tuple[Tensor, Optional[Tensor]]:
    """``y`` with the values outside the bounds of ``constraint`` moved to a point between them,
    and where each was: -1 below, 1 above, 0 inside. ``None`` if there are no bounds."""
    low, high = _bounds(constraint)
    if low is None and high is None:
        return y, None
    point = torch.as_tensor(
        _between(low, high, constraint.is_discrete), dtype=y.dtype, device=y.device
    )
    inside = constraint.check(y) | y.isnan()  # NaN stays NaN
    side = torch.where(inside, 0, torch.where(y < point, -1, 1))
    return torch.where(inside, y, point), side


def elementwise(dist: TransformedDistribution) -> Optional[list[Transform]]:
    """The transforms of ``dist`` as maps of single targets, or ``None`` if one mixes targets."""
    out = []
    for t in dist.transforms:
        if type(t) is AffineTransform and t.event_dim:  # one target at a time all the same
            t = AffineTransform(t.loc, t.scale)
        if t.domain.event_dim or t.codomain.event_dim:
            return None
        out.append(t)
    return out


def support_point(dist: Distribution, like: Tensor) -> Tensor:
    """A value inside the support of ``dist``, one for all rows or one for each, with the dtype
    and the device of ``like``."""
    if isinstance(dist, MixtureSameFamily):  # of its first component, if they differ
        point = support_point(dist.component_distribution, like)
        k = -1 - len(dist.event_shape)
        return point.select(k, 0) if point.dim() >= -k else point
    support = _constraint(dist)
    while hasattr(support, "base_constraint"):
        support = support.base_constraint
    low, high = _bounds(support)
    value: Any = 1
    if support is constraints.simplex:
        value = 1.0 / dist.event_shape[-1]
    elif low is not None or high is not None:
        value = _between(low, high, support.is_discrete)
    elif isinstance(dist, TransformedDistribution) and (maps := elementwise(dist)) is not None:
        value = support_point(dist.base_dist, like)
        for t in maps:
            value = t(value)
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def _sum(t: Tensor, n: int) -> Tensor:
    """Sum over the last ``n`` axes."""
    return t.flatten(-n).sum(-1) if n else t


def _all(inside: Optional[Tensor], more: Optional[Tensor], n: int) -> Optional[Tensor]:
    """``inside``, and ``more`` on all of its last ``n`` axes."""
    if more is None:
        return inside
    more = more.flatten(-n).all(-1) if n else more
    return more if inside is None else inside & more


Density = tuple[Tensor, Optional[Tensor]]


def density(dist: Distribution, y: Tensor) -> Density:
    """``log p(y) [*S, *batch]``, and whether each ``y [*S, *batch, *event]`` lies in the support.

    Outside it, the first is the log density of a point inside, which keeps its gradient finite.
    The second is ``None`` for a support without bounds. A distribution whose support depends on
    its parts answers by a method ``_density(y)``.
    """
    if hasattr(dist, "_density"):
        return dist._density(y)
    if isinstance(dist, Independent):
        lp, inside = density(dist.base_dist, y)
        n = dist.reinterpreted_batch_ndims
        return _sum(lp, n), _all(None, inside, n)
    if isinstance(dist, MixtureSameFamily):
        lp, inside = density(dist.component_distribution, y.unsqueeze(-1 - len(dist.event_shape)))
        log_w = torch.log_softmax(dist.mixture_distribution.logits, dim=-1)
        return pooled(log_w + lp, inside, -1)
    if (
        isinstance(dist, TransformedDistribution)
        and type(dist).log_prob is TransformedDistribution.log_prob
    ):
        event, log_det, ok = len(dist.event_shape), torch.zeros((), device=y.device), None
        for t in reversed(dist.transforms):
            y, side = into_support(t.codomain, y)
            ok = _all(ok, None if side is None else side == 0, event)
            x = t.inv(y)
            event += t.domain.event_dim - t.codomain.event_dim
            log_det = log_det + _sum(t.log_abs_det_jacobian(x, y), event - t.domain.event_dim)
            y = x
        event -= len(dist.base_dist.event_shape)
        lp, inside = density(dist.base_dist, y)
        return _sum(lp, event) - log_det, _all(ok, inside, event)
    if type(dist) is StudentT:  # torch loses digits as df grows: 2e-2 at 1e5 in single precision
        z = (y - dist.loc) / dist.scale
        return _t_log_density(z.square(), dist.scale.log(), dist.df, torch.ones_like(dist.df)), None
    if type(dist) is LowRankMultivariateNormal:  # torch: 10 nats off where the diagonal is 1e-6
        factor, diag = dist._unbroadcasted_cov_factor, dist._unbroadcasted_cov_diag
        quad, half_log_det = _low_rank_terms(factor, diag, y - dist.loc)
        return -0.5 * (quad + y.shape[-1] * math.log(2.0 * math.pi)) - half_log_det, None
    y, side = into_support(_constraint(dist), y)
    return dist.log_prob(y), None if side is None else side == 0


def stacked(parts: Sequence[Density]) -> Density:
    """The densities of several components, on a new last axis."""
    lp = torch.stack([p for p, _ in parts], dim=-1)
    if all(inside is None for _, inside in parts):
        return lp, None
    yes = torch.ones((), dtype=torch.bool, device=lp.device)
    shape = lp.shape[:-1]
    return lp, torch.stack([(yes if i is None else i).expand(shape) for _, i in parts], dim=-1)


def log_sum(parts: Tensor, dim: int) -> Tensor:
    """``logsumexp`` whose gradient is 0, and not NaN, where every part is ``-inf``."""
    none = (parts == -math.inf).all(dim, keepdim=True)
    total = torch.logsumexp(torch.where(none, 0.0, parts), dim=dim)
    return torch.where(none.squeeze(dim), -math.inf, total)


def pooled(parts: Tensor, inside: Optional[Tensor], dim: int) -> Density:
    """The density of a mixture from the weighted ones of its components on axis ``dim``, of
    which only those whose support holds the value count."""
    if inside is None:
        return log_sum(parts, dim), None
    some = inside.any(dim, keepdim=True)
    return log_sum(torch.where(inside | ~some, parts, -math.inf), dim), some.squeeze(dim)


def within(lp: Tensor, inside: Optional[Tensor]) -> Tensor:
    """``lp`` inside the support, and ``-inf`` outside."""
    return lp if inside is None else torch.where(inside, lp, -math.inf)


def log_density(dist: Distribution, y: Tensor) -> Tensor:
    """``dist.log_prob(y)``, and ``-inf`` outside the support."""
    return within(*density(dist, y))
