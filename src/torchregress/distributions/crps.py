r"""Closed-form CRPS per distribution type.

:func:`register_crps` adds an exact CRPS for a :class:`~torch.distributions.Distribution`
subclass; :func:`crps_closed_form` looks it up (walking the class hierarchy) and
returns ``None`` when the type has none. :func:`torchregress.metrics.crps` and
:class:`torchregress.losses.CRPSLoss` use this registry and fall back to the fair
sample estimator only when asked to with ``n_samples``.

Formulas: Gneiting & Raftery (2007) (Normal), Jordan, Krueger & Lerch (2019,
``scoringRules``) (Laplace, Student-t), Grimit et al. (2006) (Normal mixtures),
Ferro et al. (2008) (fair ensemble estimator).
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    Laplace,
    MixtureSameFamily,
    Normal,
    StudentT,
)

from ._special import _student_t_log_cdf_vec
from .empirical import Empirical, Histogram, QuantileDistribution

__all__ = ["crps_closed_form", "crps_from_draws", "register_crps"]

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
        >>> from torchregress.distributions import crps_closed_form, register_crps
        >>> @register_crps(Uniform)
        ... def _crps_uniform(d, y):
        ...     w = d.high - d.low
        ...     u = ((y - d.low) / w).clamp(0, 1)
        ...     tails = (y - d.high).clamp(min=0) + (d.low - y).clamp(min=0)
        ...     return w * (u.square() - u + 1 / 3) + tails
        >>> crps_closed_form(Uniform(0.0, 1.0), torch.tensor(0.5))
        tensor(0.0833)
    """

    def decorator(fn: _CRPSFn) -> _CRPSFn:
        _REGISTRY[cls] = fn
        return fn

    return decorator


def crps_closed_form(dist: Distribution, y: Tensor) -> Optional[Tensor]:
    """Exact CRPS of ``dist`` at ``y``, or ``None`` when ``type(dist)`` has no closed form.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import crps_closed_form
        >>> crps_closed_form(Normal(torch.zeros(2), torch.ones(2)), torch.tensor([0.0, 1.0]))
        tensor([0.2337, 0.6024])
    """
    for cls in type(dist).__mro__:
        fn = _REGISTRY.get(cls)
        if fn is not None:
            return fn(dist, y)
    return None


def _ensemble_crps(draws: Tensor, y: Tensor) -> Tensor:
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


def crps_from_draws(dist: Distribution, y: Tensor, n_samples: int) -> Tensor:
    """Fair CRPS from ``n_samples`` draws of ``dist`` (``rsample`` when available).

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import crps_from_draws
        >>> _ = torch.manual_seed(0)
        >>> score = crps_from_draws(
        ...     Normal(torch.zeros(3), torch.ones(3)), torch.zeros(3), n_samples=4000
        ... )
        >>> score.shape
        torch.Size([3])
    """
    sample = dist.rsample if dist.has_rsample else dist.sample
    return _ensemble_crps(sample(torch.Size([n_samples])), y)


@register_crps(Normal)
def _crps_normal(d: Distribution, y: Tensor) -> Tensor:
    z = (y - d.loc) / d.scale
    pdf = torch.exp(-0.5 * z.square()) * _INV_SQRT_2PI
    return d.scale * (z * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * pdf - _INV_SQRT_PI)


@register_crps(Laplace)
def _crps_laplace(d: Distribution, y: Tensor) -> Tensor:
    z = (y - d.loc).abs() / d.scale
    return d.scale * (z + torch.exp(-z) - 0.75)


@register_crps(StudentT)
def _crps_student_t(d: Distribution, y: Tensor) -> Tensor:
    nu = d.df
    z = (y - d.loc) / d.scale
    nu_b, z_b = torch.broadcast_tensors(nu, z)
    cdf = torch.exp(_student_t_log_cdf_vec(z_b, nu_b))
    log_pdf = (
        torch.lgamma((nu + 1.0) / 2.0)
        - torch.lgamma(nu / 2.0)
        - 0.5 * torch.log(nu * math.pi)
        - ((nu + 1.0) / 2.0) * torch.log1p(z * z / nu)
    )
    # log B(1/2, a) = lgamma(1/2) + lgamma(a) - lgamma(a + 1/2)
    half = 0.5 * math.log(math.pi)
    log_b1 = half + torch.lgamma(nu - 0.5) - torch.lgamma(nu)
    log_b2 = half + torch.lgamma(nu / 2.0) - torch.lgamma((nu + 1.0) / 2.0)
    const = 2.0 * torch.sqrt(nu) * torch.exp(log_b1 - 2.0 * log_b2) / (nu - 1.0)
    out = d.scale * (
        z * (2.0 * cdf - 1.0) + 2.0 * torch.exp(log_pdf) * (nu + z * z) / (nu - 1.0) - const
    )
    return torch.where(nu > 1.0, out, torch.full_like(out, float("inf")))


def _a_term(m: Tensor, s: Tensor) -> Tensor:
    """``E|X|`` for ``X ~ N(m, s^2)``."""
    z = m / s
    return (
        m * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * s * torch.exp(-0.5 * z * z) * _INV_SQRT_2PI
    )


@register_crps(MixtureSameFamily)
def _crps_mixture(d: Distribution, y: Tensor) -> Optional[Tensor]:
    comp = d.component_distribution
    if type(comp) is not Normal:
        return None
    w = d.mixture_distribution.probs  # [..., K]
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
    return _ensemble_crps(d.samples, y)


def _crps_piecewise_linear(x: Tensor, f: Tensor, y: Tensor, batch_shape: torch.Size) -> Tensor:
    """Exact CRPS of a CDF that is linear between knots ``x [..., K]`` with values
    ``f [..., K]`` (``f`` rises from 0 to 1): the integral of ``(F - 1{y <= t})^2``."""
    y = torch.as_tensor(y, dtype=x.dtype, device=x.device)
    shape = torch.broadcast_shapes(y.shape, batch_shape)
    x = x.expand(shape + x.shape[-1:])
    f = f.expand(shape + f.shape[-1:])
    yk = y.expand(shape).unsqueeze(-1)
    a, b = x[..., :-1], x[..., 1:]
    fa, fb = f[..., :-1], f[..., 1:]
    c = torch.minimum(torch.maximum(yk, a), b)
    width = (b - a).clamp_min(torch.finfo(x.dtype).tiny)
    fc = fa + (fb - fa) * (c - a) / width
    left = (c - a) * (fa * fa + fa * fc + fc * fc) / 3.0
    gc, gb = 1.0 - fc, 1.0 - fb
    right = (b - c) * (gc * gc + gc * gb + gb * gb) / 3.0
    yv = yk.squeeze(-1)
    outside = (x[..., 0] - yv).clamp(min=0.0) + (yv - x[..., -1]).clamp(min=0.0)
    return (left + right).sum(-1) + outside


@register_crps(QuantileDistribution)
def _crps_quantile(d: Distribution, y: Tensor) -> Tensor:
    """Exact CRPS of the piecewise-linear quantile function."""
    return _crps_piecewise_linear(d.knots, d.knot_levels, y, d.batch_shape)


@register_crps(Histogram)
def _crps_histogram(d: Distribution, y: Tensor) -> Tensor:
    """Exact CRPS of the piecewise-linear CDF of a histogram."""
    return _crps_piecewise_linear(d.edges, d.cdf_knots, y, d.batch_shape)


def crps(dist: Distribution, y: Tensor, n_samples: Optional[int] = None) -> Tensor:
    """CRPS of ``dist`` at ``y``: the registered closed form, else the fair estimator
    on ``n_samples`` draws. Raises ``NotImplementedError`` when the type has no
    closed form and ``n_samples`` is ``None``."""
    score = crps_closed_form(dist, y)
    if score is not None:
        return score
    if n_samples is None:
        raise NotImplementedError(
            f"no closed-form CRPS for {type(dist).__name__}; pass n_samples= to use the "
            "fair estimator on that many draws"
        )
    return crps_from_draws(dist, y, n_samples)
