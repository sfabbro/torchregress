r"""Closed-form CRPS per distribution type.

:func:`register_crps` adds an exact CRPS for a :class:`~torch.distributions.Distribution`
subclass; :func:`crps_closed_form` looks it up, walking the class hierarchy.
:func:`torchregress.metrics.crps` uses this registry, and the fair sample estimator for the
types that have none.

Formulas: Gneiting & Raftery (2007) (Normal), Jordan, Krueger & Lerch (2019,
``scoringRules``) (Laplace, Student-t), Wei & Held (2014) (Poisson), Murphy (1971) (ordered
classes), Grimit et al. (2006) (Normal mixtures), Ferro et al. (2008) (fair ensemble estimator).
"""

from __future__ import annotations

import math
from typing import Callable, Optional, cast

import torch
from torch import Tensor
from torch.distributions import (
    Categorical,
    Cauchy,
    Distribution,
    HalfCauchy,
    Independent,
    Laplace,
    MixtureSameFamily,
    Normal,
    Poisson,
    StudentT,
)

from ..utils.numerics import work_dtype
from ._special import _lgamma_ratio, _student_t_log_cdf_vec, _t_log_density
from ._support import log_density
from ._univariate import _cdf
from .empirical import Empirical, _LinearCDF

__all__ = ["register_crps"]

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

_CRPSFn = Callable[[Distribution, Tensor], Optional[Tensor]]
_REGISTRY: dict[type, _CRPSFn] = {}


def register_crps(cls: type) -> Callable[[_CRPSFn], _CRPSFn]:
    """Register ``fn(dist, y) -> Tensor`` as the exact CRPS of ``cls``.

    The returned CRPS has the shape ``dist.batch_shape`` broadcast with ``y``;
    ``fn`` may return ``None`` for instances it cannot score exactly.

    Example:
        >>> import torch
        >>> from torch.distributions import Uniform
        >>> from torchregress.distributions import register_crps
        >>> from torchregress.metrics import crps
        >>> @register_crps(Uniform)
        ... def _crps_uniform(d, y):
        ...     w = d.high - d.low
        ...     u = ((y - d.low) / w).clamp(0, 1)
        ...     tails = (y - d.high).clamp(min=0) + (d.low - y).clamp(min=0)
        ...     return w * (u.square() - u + 1 / 3) + tails
        >>> crps(Uniform(0.0, 1.0), torch.tensor(0.5))
        tensor(0.0833)
    """

    def decorator(fn: _CRPSFn) -> _CRPSFn:
        _REGISTRY[cls] = fn
        return fn

    return decorator


def crps_closed_form(dist: Distribution, y: Tensor) -> Optional[Tensor]:
    """Exact CRPS of ``dist`` at ``y``, or ``None`` when ``type(dist)`` has no closed form."""
    for cls in type(dist).__mro__:
        fn = _REGISTRY.get(cls)
        if fn is not None:
            return fn(dist, y)
    return None


def ensemble_crps(draws: Tensor, y: Tensor) -> Tensor:
    """Fair CRPS of draws ``[S, ...]``: ``E|X - y| - E|X - X'| / 2`` with the
    unbiased ``1 / (S (S - 1))`` pair average (sorted-rank form, O(S log S))."""
    s = draws.shape[0]
    term1 = (draws - y).abs().mean(dim=0)
    if s < 2:
        return term1
    ordered = draws.sort(dim=0).values
    j = torch.arange(s, device=draws.device, dtype=draws.dtype)
    weights = (2.0 * j - s + 1.0).reshape((s,) + (1,) * (draws.dim() - 1))
    half_pair = (weights * ordered).sum(dim=0) / (s * (s - 1))
    return term1 - half_pair


@register_crps(Poisson)
def _crps_poisson(d: Distribution, y: Tensor) -> Tensor:
    rate = cast(Poisson, d).rate
    bessel = torch.special.i0e(2.0 * rate) + torch.special.i1e(2.0 * rate)  # times exp(-2 rate)
    mass = log_density(d, y.floor()).exp()
    return (y - rate) * (2.0 * _cdf(d, y) - 1.0) + 2.0 * rate * mass - rate * bessel


@register_crps(Categorical)
def _crps_categorical(d: Distribution, y: Tensor) -> Tensor:
    """Ranked probability score of the ordered classes ``0 .. K - 1``."""
    cdf = cast(Categorical, d).probs.cumsum(-1)[..., :-1]
    k = torch.arange(cdf.shape[-1], device=cdf.device)
    return (cdf - (y.unsqueeze(-1) <= k).to(cdf)).square().sum(-1)


@register_crps(Normal)
def _crps_normal(d: Distribution, y: Tensor) -> Tensor:
    z = (y - d.loc) / d.scale
    pdf = torch.exp(-0.5 * z.square()) * _INV_SQRT_2PI
    return d.scale * (z * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * pdf - _INV_SQRT_PI)


@register_crps(Cauchy)
@register_crps(HalfCauchy)
def _crps_without_mean(d: Distribution, y: Tensor) -> Tensor:
    return torch.full_like(y, math.inf)


@register_crps(Laplace)
def _crps_laplace(d: Distribution, y: Tensor) -> Tensor:
    z = (y - d.loc).abs() / d.scale
    return d.scale * (z + torch.exp(-z) - 0.75)


@register_crps(StudentT)
def _crps_student_t(d: Distribution, y: Tensor) -> Tensor:
    nu, z = torch.broadcast_tensors(d.df, (y - d.loc) / d.scale)
    square = z.square().clamp_max(torch.finfo(z.dtype).max)  # not inf, for the product below
    cdf = _student_t_log_cdf_vec(z, nu).exp()
    pdf = _t_log_density(square, torch.zeros_like(z), nu, torch.ones_like(nu)).exp()
    # 2 sqrt(nu) B(1/2, nu - 1/2) / B(1/2, nu / 2)^2, by differences of lgamma that keep their
    # precision for large nu
    wide = nu.clamp_min(1.0).to(work_dtype(nu.device))
    half = torch.full_like(wide, 0.5)
    ratio = 2.0 * _lgamma_ratio(0.5 * wide, half) - _lgamma_ratio(wide - 0.5, half)
    const = ((wide**3 / (wide - 0.5) / math.pi).sqrt() * ratio.exp()).to(z)
    out = d.scale * (z * (2.0 * cdf - 1.0) + (2.0 * pdf * (nu + square) - const) / (nu - 1.0))
    return torch.where(nu > 1.0, out, math.inf)


def _a_term(m: Tensor, s: Tensor) -> Tensor:
    """``E|X|`` for ``X ~ N(m, s^2)``."""
    z = m / s
    return (
        m * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * s * torch.exp(-0.5 * z * z) * _INV_SQRT_2PI
    )


@register_crps(MixtureSameFamily)
def _crps_mixture(d: Distribution, y: Tensor) -> Optional[Tensor]:
    comp = d.component_distribution
    w = d.mixture_distribution.probs  # [..., K]
    if isinstance(comp, Categorical):
        return _crps_categorical(Categorical(probs=(w.unsqueeze(-1) * comp.probs).sum(-2)), y)
    if type(comp) is not Normal:
        return None
    mu, sd = comp.loc, comp.scale
    t1 = (w * _a_term(y.unsqueeze(-1) - mu, sd)).sum(-1)
    dm = mu.unsqueeze(-1) - mu.unsqueeze(-2)
    ds = torch.sqrt(sd.unsqueeze(-1).square() + sd.unsqueeze(-2).square())
    t2 = (w.unsqueeze(-1) * w.unsqueeze(-2) * _a_term(dm, ds)).sum((-1, -2))
    return t1 - 0.5 * t2


@register_crps(Independent)
def _crps_independent(d: Distribution, y: Tensor) -> Optional[Tensor]:
    return crps_closed_form(d.base_dist, y)


@register_crps(Empirical)
def _crps_empirical(d: Distribution, y: Tensor) -> Tensor:
    if d.event_dims:
        raise NotImplementedError("CRPS is univariate; use energy_score for event_dims=1")
    return ensemble_crps(d.samples, y)


@register_crps(_LinearCDF)
def _crps_linear_cdf(d: Distribution, y: Tensor) -> Tensor:
    """Exact CRPS of a CDF that is linear between knots, with exponential tails or none:
    the integral of ``(F(t) - 1{y <= t})^2`` over each piece."""
    x, f = d._x, d._f
    y = torch.as_tensor(y, dtype=x.dtype, device=x.device)
    y = y.expand(torch.broadcast_shapes(y.shape, d.batch_shape)).unsqueeze(-1)
    a, b, fa, fb = x[..., :-1], x[..., 1:], f[..., :-1], f[..., 1:]
    c = torch.minimum(torch.maximum(y, a), b)
    fc = fa + (fb - fa) * (c - a) / (b - a)
    below = (c - a) * (fa * fa + fa * fc + fc * fc) / 3.0
    gc, gb = 1.0 - fc, 1.0 - fb
    above = (b - c) * (gc * gc + gc * gb + gb * gb) / 3.0
    out = (below + above).sum(-1)
    left, right = (x[..., :1] - y).clamp(min=0.0), (y - x[..., -1:]).clamp(min=0.0)
    if d._tails is not None:
        _, m0, b0, _, m1, b1 = d._tail_terms()
        left = left - 2.0 * b0 * m0 * -torch.expm1(-left / b0) + 0.5 * b0 * m0.square()
        right = right - 2.0 * b1 * m1 * -torch.expm1(-right / b1) + 0.5 * b1 * m1.square()
    return out + (left + right).squeeze(-1)
