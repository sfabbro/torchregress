r"""The CRPS of a distribution: a closed form by type, else a quadrature of the CDF.

:func:`exact_crps` looks a closed form up, walking the class hierarchy, and integrates the CDF of
the types that have none. :func:`torchregress.metrics.crps` uses the fair estimator from draws
for what is left: distributions without a CDF.

Formulas: Gneiting & Raftery (2007) (Normal), Jordan, Krueger & Lerch (2019,
``scoringRules``) (Laplace, Student-t, Gamma, Beta), Wei & Held (2014) (Poisson), Murphy (1971)
(ordered classes), Grimit et al. (2006) (Normal mixtures), Ferro et al. (2008) (fair ensemble
estimator).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Beta,
    Categorical,
    Cauchy,
    Distribution,
    Gamma,
    Independent,
    Laplace,
    MixtureSameFamily,
    Normal,
    Poisson,
    StudentT,
    TransformedDistribution,
)

from ..utils.numerics import row_blocks, traced, work_dtype
from ._special import _lgamma_ratio, _student_t_log_cdf_vec, _t_log_density
from ._support import (
    _is_transformed,
    _push,
    atoms,
    counts,
    is_discrete,
    log_density,
    nearest,
    origin,
)
from ._univariate import _cdf, _cdf_ends, _quantile, landmarks
from .empirical import Empirical, _LinearCDF

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

_CRPSFn = Callable[[Any, Tensor], Optional[Tensor]]
_REGISTRY: dict[type, _CRPSFn] = {}


def closed_form(cls: type) -> Callable[[_CRPSFn], _CRPSFn]:
    """Take ``fn(dist, y)`` for the CRPS of ``cls``. It returns the shape ``dist.batch_shape``
    broadcast with ``y``, or ``None`` for an instance that it cannot score."""

    def decorator(fn: _CRPSFn) -> _CRPSFn:
        _REGISTRY[cls] = fn
        return fn

    return decorator


def exact_crps(dist: Distribution, y: Tensor) -> Optional[Tensor]:
    """CRPS of ``dist`` at ``y`` by a closed form or a quadrature of the CDF, or ``None`` without a
    CDF. It is infinite where ``y`` is."""
    score, finite = None, y.isfinite()
    at = torch.where(finite, y, 0.0)
    try:
        for cls in type(dist).__mro__:
            if cls in _REGISTRY and score is None:
                score = _REGISTRY[cls](dist, at)
        score = crps_by_quadrature(dist, at) if score is None else score
    except NotImplementedError:
        return None
    return torch.where(finite, score, y.abs())


#: The inner nodes of the Lobatto rule of four nodes, from either end of a panel.
_NODE = 0.5 - 0.5 / math.sqrt(5.0)


def crps_by_quadrature(dist: Any, y: Tensor) -> Tensor:
    r"""The integral of :math:`F^2` below ``y`` and of :math:`(1 - F)^2` above, for a ``dist`` with
    a CDF ``F``.

    The panels end at ``y`` and at a few :func:`landmarks`. As ``F`` never decreases, the error
    of a panel is at most its length times the change of the integrand. Rounds of halving the
    eight with the largest such bounds go on until none is above 1% of the score, whatever the
    shape of ``F``. Then comes a Lobatto rule with four nodes in every panel, and the limits of
    ``F`` from inside at its ends: a point mass between two panels costs nothing. For counts, also
    on another scale or with limits, a panel is a sum over whole numbers, exact for up to four of
    them. Panels of any other distribution of single values are split at the value that halves
    their probability.
    """
    y = y.expand(torch.broadcast_shapes(dist.batch_shape, y.shape))
    image = _is_transformed(dist) and counts(dist.base_dist)
    d = dist.base_dist if image else dist
    whole, steps = counts(d), atoms(d) == 2
    t, at = landmarks(d, y), y
    if whole:
        t = torch.cat([t.floor(), t[-1:].floor() + 1.0]).clamp_min(0.0)
        at = (origin(dist, y) if image else y).floor()
        at = torch.where(at == math.inf, t[-1], at).clamp_min(0.0)
    elif steps:
        t = nearest(d, t)

    def place(t: Tensor) -> Tensor:  # a whole number, or the limit that it is beyond
        return nearest(d, t) if whole and not is_discrete(d) else t

    def value(t: Tensor) -> Tensor:  # of the target
        return _push(dist, place(t)) if image else place(t)

    def ends(t: Tensor) -> Tensor:  # P(Y < t) and P(Y <= t)
        return torch.stack(_cdf_ends(d, place(t)))

    def in_blocks(fn: Callable[[Tensor], Tensor], t: Tensor, dim: int) -> Tensor:
        """``fn`` of panels ``t [P, *shape]``; a CDF may hold dozens of numbers for each value."""
        if torch.compiler.is_compiling():
            return fn(t)
        return torch.cat([fn(t[b]) for b in row_blocks(len(t), 32 * y.numel())], dim)

    t = torch.stack([v.expand(y.shape) for v in (*t, at)]).sort(dim=0).values
    f, fixed, enough = in_blocks(ends, t, 1), traced(), 1e-3 if steps else 1e-2
    for _ in range(6 if fixed else 40):
        width, first, last, above = value(t).diff(dim=0).abs(), f[1, :-1], f[0, 1:], t[:-1] >= at
        size = torch.where(above, 1.0 - 0.5 * (first + last), 0.5 * (first + last))
        least = 4.0 if whole else 4.0 * torch.finfo(t.dtype).eps * t[1:].abs()
        split = t.diff(dim=0) > least  # else exact, or as short as the numbers allow
        bound = torch.where(split, 2.0 * width * (last - first) * size, 0.0)
        bound = bound.topk(min(8, len(width)), dim=0)
        if not fixed and not bool((bound.values[0] > enough * (width * size**2).sum(0)).any()):
            break
        if steps:
            middle = nearest(d, _quantile(d, 0.5 * (first + last).gather(0, bound.indices)))
        else:
            middle = 0.5 * (t.gather(0, bound.indices) + t.gather(0, bound.indices + 1))
            middle = middle.floor() if whole else middle
        t, order = torch.cat([t, middle]).sort(dim=0)
        f = torch.cat([f, in_blocks(ends, middle, 1)], 1).gather(1, order.expand(2, *order.shape))

    width, above = t.diff(dim=0), t[:-1] >= at
    if whole:  # `width` whole numbers from the start of the panel; exact for cubics
        most = (width - 1.0).clamp_min(0.0)
        gap = (_NODE * most).round()
        inner = width * most * (width - 2.0) / (gap * (most - gap)).clamp_min(1.0) / 12.0
        inside = (t[:-1] + gap, t[:-1] + most - gap)
    else:
        inner, inside = width * 5.0 / 12.0, (t[:-1] + _NODE * width, t[1:] - _NODE * width)
    middle = in_blocks(lambda t: _cdf(d, place(t)), torch.cat(inside), 0)
    f = torch.stack([f[1, :-1], f[0, 1:], *middle.reshape(2, *width.shape)])
    f = torch.where(above, 1.0 - f, f).square()
    weight = torch.stack([0.5 * width - inner, inner]).repeat_interleave(2, 0)
    if not whole:
        return (weight * f).sum((0, 1))
    # The weight of a whole number is the step after it, and those of a panel sum to its length.
    nodes = torch.stack([t[:-1], t[:-1] + most, *inside])
    weight = weight * (value(nodes + 1.0) - value(nodes)).abs()
    total = weight.sum(0)
    share = value(t).diff(dim=0).abs() / torch.where(total > 0, total, 1.0)
    out = ((weight * f).sum(0) * share).sum(0)
    return out + (y - value(at)) * (2.0 * _cdf_ends(dist, y)[0] - 1.0)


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


def _half_ratio(x: Tensor) -> Tensor:
    r"""``Γ(x + 1/2) / Γ(x)``."""
    return x.sqrt() * _lgamma_ratio(x, 0.5).exp()


# For these three, with mean m, the score is (y - m) (2 F(y) - 1) + 2 E(X - m)^+ over X > y
# - E|X - X'| / 2, where the second term is a factor of the density or mass at y. In double
# precision, as the logarithm of a mass subtracts terms as large as the mean.


@closed_form(Poisson)
def _crps_poisson(d: Any, y: Tensor) -> Tensor:
    work = work_dtype(y.device)
    at, rate = y.floor().to(work), d.rate.to(work)
    bessel = torch.special.i0e(2.0 * rate) + torch.special.i1e(2.0 * rate)  # times exp(-2 rate)
    mass = log_density(Poisson(rate, validate_args=False), at).exp()
    rest = rate * (2.0 * mass - bessel)
    return (y - d.mean) * (2.0 * _cdf(d, y) - 1.0) + rest.to(y)


@closed_form(Gamma)
def _crps_gamma(d: Any, y: Tensor) -> Tensor:
    work = work_dtype(y.device)
    k, x = d.concentration.to(work), (d.rate * y).to(work)
    density = log_density(Gamma(k, torch.ones_like(k), validate_args=False), x).exp()
    rest = 2.0 * x * density - _half_ratio(k) / math.sqrt(math.pi)
    return (y - d.mean) * (2.0 * _cdf(d, y) - 1.0) + rest.to(y) / d.rate


@closed_form(Beta)
def _crps_beta(d: Any, y: Tensor) -> Tensor:
    work = work_dtype(y.device)
    a, b, x = d.concentration1.to(work), d.concentration0.to(work), y.to(work)
    density = log_density(Beta(a, b, validate_args=False), x).exp()
    pair = _half_ratio(a) * _half_ratio(b) / _half_ratio(a + b) / math.sqrt(math.pi)
    rest = (2.0 * x * (1.0 - x) * density - pair) / (a + b)
    return (y - d.mean) * (2.0 * _cdf(d, y) - 1.0) + rest.to(y)


@closed_form(Categorical)
def _crps_categorical(d: Any, y: Tensor) -> Tensor:
    """Ranked probability score of the ordered classes ``0 .. K - 1``."""
    cdf = d.probs.cumsum(-1)[..., :-1]
    k = torch.arange(cdf.shape[-1], device=cdf.device)
    return (cdf - (y.unsqueeze(-1) <= k).to(cdf)).square().sum(-1)


@closed_form(Normal)
def _crps_normal(d: Any, y: Tensor) -> Tensor:
    z = (y - d.loc) / d.scale
    pdf = torch.exp(-0.5 * z.square()) * _INV_SQRT_2PI
    return d.scale * (z * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * pdf - _INV_SQRT_PI)


@closed_form(Laplace)
def _crps_laplace(d: Any, y: Tensor) -> Tensor:
    z = (y - d.loc).abs() / d.scale
    return d.scale * (z + torch.exp(-z) - 0.75)


@closed_form(StudentT)
def _crps_student_t(d: Any, y: Tensor) -> Tensor:
    """Finite for ``df > 1/2``, also where the mean is not."""
    nu, z = torch.broadcast_tensors(d.df, (y - d.loc) / d.scale)
    work = work_dtype(z.device)
    wide, square = nu.to(work), z.to(work).square().clamp_max(torch.finfo(work).max)
    at_one = (wide - 1.0).abs() < torch.finfo(work).eps ** 0.5  # where the quotient is 0 / 0
    safe = torch.where(at_one | (wide <= 0.5), 2.0, wide)
    pdf = _t_log_density(square, torch.zeros_like(wide), safe, torch.ones_like(wide)).exp()
    # 2 sqrt(nu) B(1/2, nu - 1/2) / B(1/2, nu / 2)^2, by differences of lgamma that keep their
    # precision for large nu
    ratio = 2.0 * _lgamma_ratio(0.5 * safe, 0.5) - _lgamma_ratio(safe - 0.5, 0.5)
    const = (safe**3 / (safe - 0.5) / math.pi).sqrt() * ratio.exp()
    rest = (2.0 * pdf * (safe + square) - const) / (safe - 1.0)
    rest = torch.where(at_one, (math.log(4.0) - torch.log1p(square)) / math.pi, rest)
    rest = torch.where(wide > 0.5, rest, math.inf).to(z)
    return d.scale * (z * (2.0 * _student_t_log_cdf_vec(z, nu).exp() - 1.0) + rest)


@closed_form(Cauchy)
def _crps_cauchy(d: Any, y: Tensor) -> Optional[Tensor]:
    return _crps_student_t(StudentT(1.0, d.loc, d.scale, validate_args=False), y)


def _a_term(m: Tensor, s: Tensor) -> Tensor:
    """``E|X|`` for ``X ~ N(m, s^2)``."""
    z = m / s
    return (
        m * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * s * torch.exp(-0.5 * z * z) * _INV_SQRT_2PI
    )


@closed_form(MixtureSameFamily)
def _crps_mixture(d: Any, y: Tensor) -> Optional[Tensor]:
    comp = d.component_distribution
    w = d.mixture_distribution.probs  # [..., K]
    if isinstance(comp, Categorical):
        return _crps_categorical(Categorical(probs=(w.unsqueeze(-1) * comp.probs).sum(-2)), y)
    if type(comp) is not Normal or w.shape[-1] > 50:  # more pairs than nodes
        return None
    mu, sd = comp.loc, comp.scale
    t1 = (w * _a_term(y.unsqueeze(-1) - mu, sd)).sum(-1)
    dm = mu.unsqueeze(-1) - mu.unsqueeze(-2)
    ds = torch.sqrt(sd.unsqueeze(-1).square() + sd.unsqueeze(-2).square())
    t2 = (w.unsqueeze(-1) * w.unsqueeze(-2) * _a_term(dm, ds)).sum((-1, -2))
    return t1 - 0.5 * t2


@closed_form(Independent)
def _crps_independent(d: Any, y: Tensor) -> Optional[Tensor]:
    return exact_crps(d.base_dist, y)


@closed_form(TransformedDistribution)
def _crps_affine(d: Any, y: Tensor) -> Optional[Tensor]:
    """An affine map of the outcome scales the score."""
    *rest, last = d.transforms
    if type(last) is not AffineTransform or not _is_transformed(d):
        return None
    base = TransformedDistribution(d.base_dist, rest, validate_args=False) if rest else d.base_dist
    score = exact_crps(base, last.inv(y))
    return None if score is None else score * abs(last.scale)


@closed_form(Empirical)
def _crps_empirical(d: Any, y: Tensor) -> Tensor:
    return ensemble_crps(d.samples, y)


@closed_form(_LinearCDF)
def _crps_linear_cdf(d: Any, y: Tensor) -> Tensor:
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
