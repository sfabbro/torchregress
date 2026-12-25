"""CDF, quantiles and normal scores of any univariate distribution (private).

torch gives a CDF or an inverse CDF to some families only. The helpers here cover the rest:
Student-t's, Betas and counts by the incomplete beta and gamma functions, mixtures from their
components, and quantiles by Newton steps (mixtures of Normals and Student-t's) or by bisection
on the CDF. A location-scale family is solved once for each distinct shape. In the tails, where
``F`` or ``1 - F`` rounds to 1, they work with logarithms.

A distribution that knows more about itself says so by methods: ``_log_tail(x, upper)`` and
``_tail_quantile(q, upper)`` for its tails, or ``_to_normal(y)`` and ``_from_normal(z)`` when it
is a map of a standard normal. Univariate transforms of another distribution need neither.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from statistics import NormalDist
from typing import Any, Optional, cast

import torch
from torch import Tensor
from torch.distributions import (
    Beta,
    Binomial,
    Distribution,
    Exponential,
    Gamma,
    Gumbel,
    Laplace,
    MixtureSameFamily,
    NegativeBinomial,
    Normal,
    Poisson,
    StudentT,
    TransformedDistribution,
    Uniform,
)

from ..utils.numerics import (
    mills_ratio,
    normal_cdf,
    normal_icdf,
    normal_log_cdf,
    row_blocks,
    work_dtype,
)
from ._special import (
    _icdf_by_bisection,
    _implicit_gradient,
    _log1mexp,
    _reg_inc_beta,
    _reg_inc_gamma,
    _student_t_log_cdf_vec,
    _traced,
)
from ._support import _constraint, into_support
from .families import SkewNormal, SkewT
from .student_t_mixture import _mixture_tail_quantile

_SYMMETRIC = (Normal, StudentT, Laplace)


def _log_cdf_standard(d: Distribution, z: Tensor) -> Tensor:
    """``log F`` at standardized ``z`` for Normal, Student-t and Laplace."""
    if type(d) is Normal:
        return normal_log_cdf(z)
    if type(d) is StudentT:
        df, zb = torch.broadcast_tensors(d.df, z)
        return _student_t_log_cdf_vec(zb, df).to(z.dtype)
    neg, pos = z.clamp(max=0.0), z.clamp(min=0.0)  # Laplace
    return torch.where(z < 0, neg - math.log(2.0), torch.log1p(-0.5 * torch.exp(-pos)))


def _normal_maps(
    d: Distribution,
) -> Optional[tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]]:
    """The maps from outcomes of ``d`` to normal scores and back, if it is defined by them or
    transforms another distribution."""
    if hasattr(d, "_to_normal"):
        return d._to_normal, cast(Any, d)._from_normal
    if not isinstance(d, TransformedDistribution) or d.event_shape or d.base_dist.event_shape:
        return None
    if type(d) is Gumbel or not all(t.bijective for t in d.transforms):
        return None  # a Gumbel's uniform base rounds to 1 in the upper tail
    base, transforms = d.base_dist, d.transforms
    sign = math.prod(t.sign for t in transforms)

    def to(y: Tensor) -> Tensor:
        beyond, so_far = torch.zeros_like(y), 1  # -1 or 1 once a value has left the range of a map
        for t in reversed(transforms):
            y, side = into_support(t.codomain, y)
            if side is not None:
                beyond = torch.where(beyond == 0, so_far * side, beyond)
            y, so_far = t.inv(y), so_far * t.sign
        return torch.where(beyond == 0, sign * _normal_scores(base, y), beyond * math.inf)

    def back(z: Tensor) -> Tensor:
        y = _from_normal_scores(base, sign * z)
        for t in transforms:
            y = t(y)
        return y

    return to, back


def is_discrete(d: Distribution) -> bool:
    return bool(getattr(_constraint(d), "is_discrete", False))


def _inside(d: Distribution, x: Tensor) -> tuple[Tensor, Optional[Tensor]]:
    """:func:`into_support` for a CDF. A discrete ``d`` also has one between its values, and
    that of a continuous one is 0 or 1 at the ends of the support."""
    discrete = is_discrete(d)
    return into_support(_constraint(d), x.floor() if discrete else x, ends=discrete)


def _own_tail(d: Any, x: Tensor, upper: bool = False, log: bool = False) -> Tensor:
    """``F(x)`` inside the support, or ``1 - F(x)`` if ``upper``, or the logarithm. Exact in both
    tails for exponentials, gammas, betas and counts, some of which have no CDF in torch."""
    if isinstance(d, Exponential) and log:
        return -d.rate * x if upper else _log1mexp(-d.rate * x)
    if isinstance(d, Gamma):  # a Chi2 too
        return _reg_inc_gamma(d.concentration, d.rate * x, upper, log, shape_gradient=True)
    if type(d) is Poisson:
        return _reg_inc_gamma(x + 1.0, d.rate, not upper, log)
    if type(d) is Beta:
        return _reg_inc_beta(d.concentration1, d.concentration0, x, 1.0 - x, upper, log)
    if type(d) is NegativeBinomial:
        return _reg_inc_beta(d.total_count, x + 1.0, 1.0 - d.probs, d.probs, upper, log)
    if type(d) is Binomial:
        more = d.total_count - x  # none left at the last value, where F is 1
        tail = _reg_inc_beta(more.clamp_min(1.0), x + 1.0, 1.0 - d.probs, d.probs, upper, log)
        last = 0.0 if upper else 1.0
        return torch.where(more > 0, tail, (-math.inf if upper else 0.0) if log else last)
    try:
        c = d.cdf(x)
    except NotImplementedError as err:
        raise NotImplementedError(f"{type(d).__name__} has no cdf") from err
    if upper:  # a multiple of eps / 2: 0 only says that it is smaller
        c = (1.0 - c).clamp_min(torch.finfo(c.dtype).eps / 2)
    return c.clamp_min(torch.finfo(c.dtype).tiny).log() if log else c


def _log_tail(d: Distribution, x: Tensor, upper: bool) -> Tensor:
    """``log F(x)``, or ``log(1 - F(x))`` if ``upper``: accurate in that tail for Normal,
    Student-t, Laplace, their mixtures and transforms, and distributions with a method for it."""
    maps = _normal_maps(d)
    if maps is not None:
        z = maps[0](x)
        return normal_log_cdf(-z if upper else z)
    if hasattr(d, "_log_tail"):
        return d._log_tail(x, upper)
    if type(d) in _SYMMETRIC:
        z = (d.loc - x if upper else x - d.loc) / d.scale
        return _log_cdf_standard(d, z)
    if isinstance(d, MixtureSameFamily) and not d.event_shape:
        each = _log_tail(d.component_distribution, x.unsqueeze(-1), upper)
        log_w = torch.log_softmax(cast(Tensor, d.mixture_distribution.logits), dim=-1)
        return torch.logsumexp(log_w + each, dim=-1)
    if type(d) is Gumbel:
        log_cdf = -((d.loc - x) / d.scale).exp().clamp_min(torch.finfo(x.dtype).tiny)
        return _log1mexp(log_cdf) if upper else log_cdf
    x, side = _inside(d, x)
    log_tail = _own_tail(d, x, upper, log=True)
    if side is None:
        return log_tail
    return torch.where(side == 0, log_tail, torch.where((side > 0) == upper, -math.inf, 0.0))


def _log_cdf(d: Distribution, x: Tensor) -> Tensor:
    """``log F(x)`` (see :func:`_log_tail`)."""
    return _log_tail(d, x, upper=False)


def _log_sf(d: Distribution, x: Tensor) -> Tensor:
    """``log(1 - F(x))`` (see :func:`_log_tail`)."""
    return _log_tail(d, x, upper=True)


def _cdf(d: Distribution, x: Tensor) -> Tensor:
    """``d.cdf(x)``, also outside the support, and for torch's Student-t, Beta, Poisson and
    (negative) binomial distributions, which have none, their mixtures and transforms."""
    if isinstance(d, MixtureSameFamily) and not d.event_shape:
        each = _cdf(d.component_distribution, x.unsqueeze(-1))
        return (each * cast(Tensor, d.mixture_distribution.probs)).sum(-1)
    if type(d) is StudentT or _normal_maps(d) is not None:
        return _log_cdf(d, x).exp()
    x, side = _inside(d, x)
    c = _own_tail(d, x)
    return c if side is None else torch.where(side == 0, c, (side > 0).to(c.dtype))


def _cdf_ends(d: Distribution, x: Tensor) -> tuple[Tensor, Tensor]:
    """``P(Y < x)`` and ``P(Y <= x)``: one tensor for a ``d`` without point masses."""
    if hasattr(d, "_cdf_ends"):
        return d._cdf_ends(x)
    if isinstance(d, MixtureSameFamily) and not d.event_shape:
        w = cast(Tensor, d.mixture_distribution.probs)
        ends = _cdf_ends(d.component_distribution, x.unsqueeze(-1))
        upto = (ends[1] * w).sum(-1)
        return upto if ends[0] is ends[1] else (ends[0] * w).sum(-1), upto
    upto = _cdf(d, x)
    return _cdf(d, x - 1.0) if is_discrete(d) else upto, upto


def _quantile(
    d: Distribution, q: Tensor, upper: Optional[Tensor] = None, wide: Optional[Tensor] = None
) -> Tensor:
    r"""``F^{-1}(q)`` of a univariate ``d``, and ``F^{-1}(1 - q)`` where ``upper`` is true;
    for a discrete ``d`` the smallest value whose CDF reaches the level. ``wide`` is ``q`` in
    double precision, where a level underflows in the precision of ``d``.

    From ``d.icdf`` where it exists. Student-t's and mixtures of Normals or Student-t's are
    solved by safeguarded Newton steps, the rest by bisection, both on the nearer tail when
    ``upper`` is given, so extreme quantiles keep their relative accuracy. Solved quantiles
    carry the gradient of the implicit function theorem.
    """
    maps = _normal_maps(d)
    if maps is not None:
        z = normal_icdf(q)
        return maps[1](z if upper is None else torch.where(upper, -z, z))
    parts = _standardized(d)
    if parts is not None:
        loc, scale, family, shapes = parts
        return loc + scale * _standard_quantile(family, shapes, q, upper, wide)
    return _solved_quantile(d, q, upper, wide)


def _solved_quantile(
    d: Distribution, q: Tensor, upper: Optional[Tensor], wide: Optional[Tensor]
) -> Tensor:
    """:func:`_quantile` row by row."""
    if upper is None:
        level = q
    elif type(d) in (Normal, Laplace):
        low = d.loc + d.scale * normal_icdf(q) if type(d) is Normal else d.icdf(q)
        return torch.where(upper, 2.0 * d.loc - low, low)
    elif hasattr(d, "_tail_quantile"):
        return d._tail_quantile(q, upper)
    else:  # a level that rounds to 1 has an infinite quantile
        level = torch.where(upper, 1.0 - q, q).clamp(max=1.0 - torch.finfo(q.dtype).eps / 2)
    solved = _solve_mixture(d, q if wide is None else wide, upper)
    if solved is None:
        try:
            return d.icdf(level)
        except NotImplementedError:
            if is_discrete(d) or upper is None:
                x = _icdf_by_bisection(d, level, cdf=lambda x: _cdf(d, x))
                return x.round() if is_discrete(d) else x  # onto the value where the CDF steps
        solved = _solve_tail(d, q, upper)
    if torch.is_grad_enabled():
        return _implicit_gradient(d, solved, level, lambda x: _cdf(d, x))
    return solved


def _standardized(
    d: Any,
) -> Optional[tuple[Any, Tensor, Callable[..., Distribution], tuple[Tensor, ...]]]:
    """``loc``, ``scale``, the family of ``Z`` and its shape parameters, for a ``d`` without
    quantiles in closed form that is the law of ``loc + scale * Z``."""
    if type(d) is StudentT:
        return d.loc, d.scale, partial(StudentT, validate_args=False), (d.df,)
    if type(d) is SkewNormal:
        return d.loc, d.scale, partial(SkewNormal, 0.0, 1.0, validate_args=False), (d.alpha,)
    if type(d) is SkewT:
        return d.loc, d.scale, partial(SkewT, 0.0, 1.0, validate_args=False), (d.alpha, d.df)
    if isinstance(d, Gamma):  # a Chi2 too
        return (
            0.0,
            d.rate.reciprocal(),
            partial(Gamma, rate=1.0, validate_args=False),
            (d.concentration,),
        )
    return None


def _standard_quantile(
    family: Callable[..., Distribution],
    shapes: tuple[Tensor, ...],
    q: Tensor,
    upper: Optional[Tensor],
    wide: Optional[Tensor],
) -> Tensor:
    """:func:`_quantile` of ``family(*shapes)``, solved once for each distinct combination of
    shape parameters and level: predictions often share theirs, however many rows there are."""
    batch = torch.broadcast_shapes(q.shape, shapes[0].shape)
    with torch.no_grad():
        if _traced():
            z = _solved_quantile(family(*shapes), q, upper, wide)  # no shape may depend on values
        else:
            rows = [None if t is None else t.expand(batch).reshape(-1) for t in (q, upper, wide)]
            params = [t.expand(batch).reshape(-1) for t in shapes]
            one, back = _distinct(*params, *(t for t in rows if t is not None))
            law = family(*(t[one] for t in params))
            level, side, fine = (None if t is None else t[one] for t in rows)
            z = _solved_quantile(law, cast(Tensor, level), side, fine)[back].reshape(batch)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, *shapes)):
        law, level = family(*shapes), q if upper is None else torch.where(upper, 1.0 - q, q)
        z = _implicit_gradient(law, z, level, lambda x: _cdf(law, x))
    return z


def _distinct(*keys: Tensor) -> tuple[Tensor, Tensor]:
    """The index of one element for each distinct combination of the flat ``keys``, and which of
    these combinations each element has."""
    code = torch.zeros_like(keys[0], dtype=torch.long)
    for key in keys:
        values, inverse = torch.unique(key, return_inverse=True)
        _, code = torch.unique(code * len(values) + inverse, return_inverse=True)
    one = code.new_zeros(int(code.max()) + 1 if code.numel() else 0)
    return one.scatter_(0, code, torch.arange(len(code), device=code.device)), code


@torch.no_grad()
def _solve_tail(d: Distribution, q: Tensor, upper: Tensor) -> Tensor:
    """The value with mass ``q`` below it, or above it where ``upper``, by bisection on the
    logarithm of that mass: near 1 a level has too few digits left."""

    def log_mass(x: Tensor) -> Tensor:  # increasing in x on both sides
        return torch.where(upper, -_log_tail(d, x, upper=True), _log_tail(d, x, upper=False))

    return _icdf_by_bisection(d, torch.where(upper, -q.log(), q.log()), cdf=log_mass)


@torch.no_grad()
def _solve_mixture(d: Distribution, q: Tensor, upper: Optional[Tensor]) -> Optional[Tensor]:
    """Quantiles of a Student-t, or of a mixture of Normals or Student-t's, else ``None``.

    Also ``None`` under ``vmap`` and ``torch.compile``, which cannot stop the solver on a value.
    """
    mixed = isinstance(d, MixtureSameFamily)
    part: Any = d.component_distribution if mixed else d
    if type(part) not in ((Normal, StudentT) if mixed else (StudentT,)):
        return None
    if _traced():
        return None
    if mixed:
        log_w = torch.log_softmax(cast(Tensor, d.mixture_distribution.logits), dim=-1)
    else:
        log_w = torch.zeros_like(part.loc).unsqueeze(-1)
    df = part.df if type(part) is StudentT else torch.full_like(part.loc, math.inf)
    params = [p if mixed else p.unsqueeze(-1) for p in (part.loc, part.scale, df)]
    shape = torch.broadcast_shapes(q.shape, d.batch_shape)
    k = log_w.shape[-1]
    rows = shape[len(shape) - len(d.batch_shape) :]
    work = work_dtype(q.device)
    flat = [p.expand(rows + (k,)).reshape(-1, k).to(work) for p in (log_w, *params)]
    if upper is None:
        upper = q > 0.5
        q = torch.where(upper, 1.0 - q, q)
    tail = q.to(work).expand(shape).reshape(-1)
    side = upper.expand(shape).reshape(-1)
    out = []
    # Sample axes lead and batch axes trail, so point e belongs to row e modulo their number.
    for b in row_blocks(tail.numel(), 4 * k):  # the solver holds several numbers per component
        row = torch.arange(b.start, b.stop, device=q.device) % max(1, flat[0].shape[0])
        at = [p[row] for p in flat]
        out.append(_mixture_tail_quantile(tail[b], side[b], *at, tol=1e-12, max_iter=100))
    return torch.cat(out).reshape(shape).to(part.loc.dtype)


def _ndtri_exp(log_p: Tensor) -> Tensor:
    r""":math:`\Phi^{-1}(e^{\ell})` for :math:`\ell \le \log \tfrac12`, also where
    :math:`e^{\ell}` underflows: there by Newton steps on :math:`\log \Phi`."""
    info = torch.finfo(log_p.dtype)
    none = log_p < -info.max / 32  # -inf, or so far that the square of the score overflows
    log_p = torch.where(none, -1.0, log_p)
    floor = math.log(info.tiny)
    near = normal_icdf(log_p.clamp_min(floor).exp())
    if not _traced() and not bool((none | (log_p < floor)).any()):
        return near  # no tail to solve
    fixed = log_p.detach()
    t = (-2.0 * fixed).clamp_min(-floor)
    z = -(t - (2.0 * math.pi * t).log()).sqrt()  # from the tail expansion of Phi
    for _ in range(3):
        z = z - (normal_log_cdf(z) - fixed) * mills_ratio(z)
    # The slope is the ratio Phi / phi, and that of the ratio is 1 + z times it.
    slope, step = mills_ratio(z), log_p - fixed
    z = z + slope * step * (1.0 + 0.5 * step * (1.0 + z * slope))
    return torch.where(none, -math.inf, torch.where(log_p < floor, z, near))


def _quantile_exp(d: Distribution, log_q: Tensor, upper: Tensor) -> Tensor:
    """:func:`_quantile` at the level ``exp(log_q)``, which may underflow for a Normal and for
    transforms of one."""
    maps = _normal_maps(d)
    if maps is None and type(d) is not Normal:
        return _quantile(d, _level(log_q), upper, _level(log_q.to(work_dtype(log_q.device))))
    z = _ndtri_exp(log_q)
    z = torch.where(upper, -z, z)
    return d.loc + d.scale * z if maps is None else maps[1](z)


def _level(log_q: Tensor) -> Tensor:
    return log_q.exp().clamp_min(torch.finfo(log_q.dtype).tiny)


def _normal_scores(d: Distribution, y: Tensor, eps: float = 0.0) -> Tensor:
    r""":math:`\Phi^{-1}(F(y))`, with ``F(y)`` kept in ``[eps, 1 - eps]``; affine for a Normal,
    where nothing is clipped."""
    if type(d) is Normal:
        return (y - d.loc) / d.scale
    maps = _normal_maps(d)
    if maps is not None:
        z = maps[0](y)
    elif type(d) is Uniform:  # stored PIT values
        z = normal_icdf(((y - d.low) / (d.high - d.low)).clamp(0.0, 1.0))
    else:
        below, above = _log_tail(d, y, upper=False), _log_tail(d, y, upper=True)
        z = _ndtri_exp(torch.minimum(below, above))
        z = torch.where(above < below, -z, z)
    return _clip(z, eps)


def _from_normal_scores(d: Distribution, z: Tensor, eps: float = 0.0) -> Tensor:
    r"""Inverse of :func:`_normal_scores`: :math:`F^{-1}(\Phi(z))`, in blocks of draws or of
    levels ``z [S, *batch]``."""
    if type(d) is Normal:
        return d.loc + d.scale * z
    if z.dim() > len(d.batch_shape):
        blocks = row_blocks(len(z), 16 * z[:1].numel())
        if len(blocks) > 1:
            return torch.cat([_from_normal_scores(d, z[b], eps) for b in blocks])
    z = _clip(z, eps)
    if type(d) is Uniform:
        return d.low + (d.high - d.low) * normal_cdf(z)
    maps = _normal_maps(d)
    if maps is not None:
        return maps[1](z)
    return _quantile_exp(d, normal_log_cdf(-z.abs()), upper=z > 0)


def _clip(z: Tensor, eps: float) -> Tensor:
    return z.clamp(NormalDist().inv_cdf(eps), NormalDist().inv_cdf(1.0 - eps)) if eps else z
