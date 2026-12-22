r"""What the conformal predictors return when called (private).

An interval predictor returns a distribution whose central :math:`1 - \alpha` interval is the
conformal set, row by row (per target for vector targets): the input distribution mapped by
the increasing affine map that sends its own central interval onto the conformal one.
Location-scale families stay in their family. A tensor of point predictions stands for the
point plus the law of the calibration residuals, symmetrised (the conformal predictive
distribution of the absolute residual, Vovk et al. 2019), so a point model gets a distribution
as well.

A level-set predictor returns the input distribution unchanged (a shallow copy) carrying
its calibrated set: an object with ``alphas``, ``contains(y, alpha)`` and
``interval(alpha)``, which :func:`~torchregress.distributions.contains` and
:func:`~torchregress.distributions.interval` use.

A set can be unbounded on some rows (a test weight too large, too little weight near a row):
those rows get an infinite interval and a warning, and the rest of the batch is calibrated as
usual. An interval predictor then leaves their distributions as given and carries the exact
bounds (:class:`BoundsSet`).
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from typing import Any, Callable

import torch
from torch import Tensor
from torch.distributions import Distribution, Normal

from .._predictions import quantile_at, scalar_base
from ..distributions._affine import onto
from ..distributions._recalibrated import Recalibrated, _Spline, score_map
from ..distributions._support import log_density
from ..distributions.empirical import Histogram
from ..distributions.intervals import _candidates, interval
from ..distributions.pytree import _LEVEL, _SET, _reference_tensor, tree_map
from ..utils.validation import _values_checked


class ResidualLaw:
    """The calibration residuals of point predictions, symmetrised, per component.

    The law of ``|y - yhat|`` with a random sign: a ``Normal(0, s)`` reference
    recalibrated through its PIT values, so it keeps a smooth density and finite moments,
    and a small size whatever the number of calibration rows.
    """

    def __init__(self, maps: tuple[_Spline, ...], scale: Tensor) -> None:
        self.maps = maps
        self.scale = scale

    @classmethod
    def fit(cls, point: Tensor, target: Tensor) -> ResidualLaw:
        r = (target.detach() - point.detach()).reshape(point.shape[0], -1).double()
        scale = r.square().mean(0).sqrt()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        z = torch.cat([r, -r]) / scale
        return cls(tuple(score_map(z[:, j]) for j in range(r.shape[1])), scale)

    def distribution(self, point: Tensor, who: str) -> Distribution:
        point = torch.as_tensor(point)
        trailing = point.shape[1:]
        d = math.prod(trailing)
        if d != len(self.maps):
            raise ValueError(
                f"{who} was fitted on {len(self.maps)} targets per row, got predictions "
                f"of shape {tuple(point.shape)}"
            )
        dtype = point.dtype if point.is_floating_point() else torch.get_default_dtype()
        point = point.to(dtype)
        scale = self.scale.to(device=point.device, dtype=dtype).reshape(trailing)
        cell = torch.arange(d, device=point.device).reshape(trailing)
        reference = Normal(point, scale.expand(point.shape), validate_args=False)
        return Recalibrated(reference, self.maps, cell.expand(point.shape))


UNBOUNDED_HINT = "test weights too large; raise alpha or calibrate on more rows"
LOCAL_HINT = "too few calibration rows near them; widen bandwidth= or calibrate on more rows"


# Warnings point at the first frame outside the package: the user's call.
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def warn_unbounded(unbounded: Tensor, alpha: float, who: str, hint: str, what: str) -> bool:
    """Warn when some prediction sets are unbounded (``unbounded``, one flag per set),
    saying ``what`` becomes of them; whether any is. Values are not checked under
    ``torch.compile``."""
    if not _values_checked() or not bool(unbounded.any()):
        return False
    warnings.warn(
        f"{who}: {int(unbounded.sum())} of {unbounded.numel()} prediction sets are "
        f"unbounded at alpha={alpha:g}, so {what} ({hint})",
        UserWarning,
        skip_file_prefixes=(_PACKAGE,),
    )
    return True


def require_bounded(
    threshold: Tensor, alpha: float, who: str, hint: str = UNBOUNDED_HINT
) -> Tensor:
    """``threshold`` (one per row), after checking that every set it gives is bounded:
    for regions, whose geometry needs a finite threshold."""
    unbounded = ~torch.isfinite(threshold)
    if _values_checked() and bool(unbounded.any()):
        raise ValueError(
            f"{who}: {int(unbounded.sum())} of {unbounded.numel()} prediction sets are "
            f"unbounded at alpha={alpha:g} ({hint})"
        )
    return threshold


def warn_unbounded_sets(threshold: Tensor, alpha: float, who: str, hint: str) -> Tensor:
    """``threshold`` (one per row), with a warning when some sets it gives hold every
    value (an infinite threshold)."""
    warn_unbounded(~torch.isfinite(threshold), alpha, who, hint, "their sets hold every value")
    return threshold


def pin(
    base: Distribution,
    alpha: float,
    lower: Tensor,
    upper: Tensor,
    who: str,
    hint: str = UNBOUNDED_HINT,
) -> Distribution:
    """``base`` mapped affinely so that its central ``1 - alpha`` interval is
    ``[lower, upper]`` (value shape). Where a set is unbounded (an infinite bound),
    ``base`` stays as it is, with a warning, and the output carries the exact bounds
    (a :class:`BoundsSet`), which ``interval`` and ``contains`` then use."""
    q_lo, q_hi = interval(base, alpha)
    width = q_hi - q_lo
    if _values_checked() and not bool((width > 0).all()):
        raise ValueError(
            f"{who}: the input distribution's central {1 - alpha:.0%} interval has zero "
            "width on some rows, so it cannot be mapped onto the conformal set"
        )
    exact_lo = lower = lower.to(width.dtype)
    exact_hi = upper = upper.to(width.dtype)
    unbounded = ~(torch.isfinite(lower) & torch.isfinite(upper))
    some = warn_unbounded(
        unbounded,
        alpha,
        who,
        hint,
        "their intervals are infinite and their distributions stay as given",
    )
    if some:
        lower = torch.where(unbounded, q_lo, lower)
        upper = torch.where(unbounded, q_hi, upper)
    mid = 0.5 * (lower + upper)
    # An empty set (upper < lower, possible with CQR) becomes its midpoint, and a point
    # set keeps a sliver of width so that the map stays invertible.
    lower = torch.minimum(lower, mid)
    upper = torch.maximum(torch.maximum(upper, mid), lower + torch.finfo(width.dtype).eps * width)
    out = onto(base, (q_lo, q_hi), (lower, upper))
    if not some:
        return out
    exact = BoundsSet(
        torch.where(unbounded, exact_lo, lower), torch.where(unbounded, exact_hi, upper), alpha
    )
    return with_set(out, exact)


def set_level(out: Distribution, alpha: float) -> Distribution:
    """Record the calibrated level on ``out``, which ``interval`` uses by default."""
    try:
        setattr(out, _LEVEL, float(alpha))
    except AttributeError:
        pass
    return out


# ---------------------------------------------------------------------------
# Level sets: the input distribution carrying its calibrated set
# ---------------------------------------------------------------------------


def with_set(dist: Distribution, carried: Any) -> Distribution:
    """A shallow copy of ``dist`` (the same parameters) that carries ``carried``."""
    out = copy.copy(dist)
    try:
        setattr(out, _SET, carried)
    except AttributeError:
        pass
    return out


def _same_levels(sets: tuple[Any, ...]) -> None:
    if any(s.alphas != sets[0].alphas for s in sets[1:]):
        raise ValueError("these predictions carry sets calibrated at different levels")


def _by_rows(t: Tensor, batch: tuple[int, ...], event: int = 0) -> Tensor:
    """``t`` with the batch shape first: a value shared by every row is expanded (no
    copy), so that a function of each leaf maps it as it maps the rows."""
    return t.expand(tuple(batch) + tuple(t.shape[t.dim() - event :]) if event else tuple(batch))


class BoundsSet:
    """The interval ``[lower, upper]`` of each row (value shape), carried by the output
    of an interval predictor when some of its sets are unbounded: no affine map of the
    input reaches an infinite bound, so the bounds are kept as they are."""

    def __init__(self, lower: Tensor, upper: Tensor, alpha: float) -> None:
        self.lower = lower
        self.upper = upper
        self.alphas = (float(alpha),)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        y = _candidates(y, self.lower.shape, self.lower)
        return (self.lower <= y) & (y <= self.upper)

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        return self.lower, self.upper

    def map(self, fn: Callable[..., Any], *others: BoundsSet) -> BoundsSet:
        sets = (self, *others)
        _same_levels(sets)
        lower = fn(*(s.lower for s in sets))
        return BoundsSet(lower, fn(*(s.upper for s in sets)), self.alphas[0])


class DensitySet:
    """The density level set ``{y : -log p(y) <= t}`` of each row (:class:`CTI`)."""

    def __init__(self, dist: Distribution, threshold: Tensor, alpha: float, grid_size: int) -> None:
        self.dist = dist
        self.threshold = threshold
        self.alphas = (float(alpha),)
        self.grid_size = int(grid_size)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        dist = self.dist
        ref = _reference_tensor(dist)
        y = _candidates(y, torch.Size(dist.batch_shape + dist.event_shape), ref)
        with torch.no_grad():
            score = -log_density(dist, y.to(ref.dtype) if y.is_floating_point() else y)
        return score <= self.threshold.to(score)

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        event = self.dist.event_shape
        if event.numel() != 1:
            raise TypeError(
                "the density level set of a vector target has no interval; test membership "
                "with contains(out, y), or use torchregress.joint.JointConformal for joint "
                "regions with volumes and bounding boxes"
            )
        lower, upper = density_hull(self.dist, self.threshold, self.grid_size)
        shape = self.dist.batch_shape + event
        return lower.reshape(shape), upper.reshape(shape)

    def map(self, fn: Callable[..., Any], *others: DensitySet) -> DensitySet:
        sets = (self, *others)
        _same_levels(sets)
        dist = tree_map(fn, self.dist, *(s.dist for s in others))
        threshold = fn(*(_by_rows(s.threshold, s.dist.batch_shape) for s in sets))
        return DensitySet(dist, threshold, self.alphas[0], self.grid_size)


_HULL_TAIL = 1e-6  # the search starts on the input's [tail, 1 - tail] quantile range
_HULL_DRAWS = 256  # without a CDF, it starts on the range of this many draws
_BISECTIONS = 50
_PAIRS = 131_072  # (row, candidate) pairs per log_prob call of the grid search


def _search_range(dist: Distribution, ref: Tensor) -> tuple[Tensor, Tensor]:
    """Where the interval search starts, per row: the ``[1e-6, 1 - 1e-6]`` quantile
    range, or without a CDF (a normalizing flow) the range of 256 draws under a fixed
    seed (the caller's random state is kept)."""
    batch = dist.batch_shape
    try:
        lo = quantile_at(dist, torch.full(batch, _HULL_TAIL, dtype=ref.dtype, device=ref.device))
        hi = quantile_at(
            dist, torch.full(batch, 1 - _HULL_TAIL, dtype=ref.dtype, device=ref.device)
        )
        return lo.reshape(batch), hi.reshape(batch)
    except (TypeError, NotImplementedError):
        pass
    devices = [ref.device] if ref.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        draws = dist.sample((_HULL_DRAWS,)).reshape((_HULL_DRAWS,) + tuple(batch))
    return draws.amin(0).to(ref.dtype), draws.amax(0).to(ref.dtype)


@torch.no_grad()
def density_hull(dist: Distribution, threshold: Tensor, grid_size: int) -> tuple[Tensor, Tensor]:
    """Lowest and highest point of ``{y : -log p(y) <= t}`` for each row of a distribution over
    one value (a scalar event, or an event of one element), with the batch shape.

    Exact for a histogram. Otherwise found on a grid over the ``[1e-6, 1 - 1e-6]`` quantile range
    (the range of draws without a CDF), walking outward when the set reaches past it, and refined
    by bisection; both bounds sit just outside the set. A row whose set holds no grid point gets
    its densest point of the grid, twice, and a row with an infinite threshold gets infinite
    bounds.
    """
    ref = _reference_tensor(dist)
    batch, event = dist.batch_shape, dist.event_shape
    t = threshold.to(ref).expand(batch)
    if isinstance(base := scalar_base(dist), Histogram):
        lower, upper = _bins_hull(base, t.reshape(base.batch_shape))
        return lower.reshape(batch), upper.reshape(batch)
    lo, hi = _search_range(dist, ref)
    every = t == math.inf  # the set holds every value

    def score_of(v: Tensor) -> Tensor:  # v [*S, *batch] -> [*S, *batch]
        return -log_density(dist, v.reshape(v.shape + event))

    def outside(v: Tensor) -> Tensor:
        return score_of(v) > t

    frac = torch.linspace(0.0, 1.0, grid_size, dtype=lo.dtype, device=lo.device)
    grid = lo + (hi - lo) * frac.reshape((-1,) + (1,) * len(batch))  # [G, *batch]
    step = max(1, _PAIRS // max(1, batch.numel()))
    if grid_size <= step or torch.compiler.is_compiling():
        score = score_of(grid)
    else:  # bounded memory for scores that cost a network per pair (flows)
        score = torch.cat([score_of(grid[i : i + step]) for i in range(0, grid_size, step)])
    inside = score <= t
    has = inside.any(0)
    first = inside.to(torch.uint8).argmax(0, keepdim=True)
    last = grid_size - 1 - inside.flip(0).to(torch.uint8).argmax(0, keepdim=True)
    in_lo = grid.gather(0, first).squeeze(0)
    in_hi = grid.gather(0, last).squeeze(0)
    out_lo = grid.gather(0, (first - 1).clamp(min=0)).squeeze(0)
    out_hi = grid.gather(0, (last + 1).clamp(max=grid_size - 1)).squeeze(0)
    span = (hi - lo).clamp(min=torch.finfo(lo.dtype).tiny)
    out_lo = _walk_out(outside, in_lo, -span, has & ~every & (first.squeeze(0) == 0), out_lo)
    out_hi = _walk_out(
        outside, in_hi, span, has & ~every & (last.squeeze(0) == grid_size - 1), out_hi
    )
    finite_lo, finite_hi = torch.isfinite(out_lo), torch.isfinite(out_hi)
    for _ in range(_BISECTIONS):
        mid = torch.where(finite_lo, 0.5 * (out_lo + in_lo), in_lo)
        away = outside(mid)
        out_lo, in_lo = torch.where(away, mid, out_lo), torch.where(away, in_lo, mid)
        mid = torch.where(finite_hi, 0.5 * (out_hi + in_hi), in_hi)
        away = outside(mid)
        out_hi, in_hi = torch.where(away, mid, out_hi), torch.where(away, in_hi, mid)
    best = grid.gather(0, score.argmin(0, keepdim=True)).squeeze(0)
    lower, upper = torch.where(has, out_lo, best), torch.where(has, out_hi, best)
    return torch.where(every, -math.inf, lower), torch.where(every, math.inf, upper)


def _bins_hull(dist: Histogram, threshold: Tensor) -> tuple[Tensor, Tensor]:
    """:func:`density_hull` of a histogram, from the edges of the bins in the set."""
    density, edges = dist.density, dist.edges
    kept = -density.log() <= threshold.unsqueeze(-1)
    lower = torch.where(kept, edges[..., :-1], math.inf).amin(-1)
    upper = torch.where(kept, edges[..., 1:], -math.inf).amax(-1)
    middle = (0.5 * (edges[..., :-1] + edges[..., 1:])).expand(density.shape)
    best = middle.gather(-1, density.argmax(-1, keepdim=True)).squeeze(-1)
    every, none = threshold == math.inf, ~kept.any(-1)
    lower, upper = torch.where(none, best, lower), torch.where(none, best, upper)
    return torch.where(every, -math.inf, lower), torch.where(every, math.inf, upper)


def _walk_out(
    outside: Callable[[Tensor], Tensor], start: Tensor, step: Tensor, need: Tensor, given: Tensor
) -> Tensor:
    """For rows in ``need``, a point outside the set beyond ``start`` (doubling steps), or
    an infinite bound when none is found; other rows keep ``given``. ``torch.compile``
    cannot stop on a value: it takes a fixed 24 steps (2**24 spans out)."""
    compiling = torch.compiler.is_compiling()
    if not compiling and not bool(need.any()):
        return given
    found = ~need
    point = given.clone()
    for k in range(24 if compiling else 64):
        candidate = start + step * 2.0**k
        away = outside(candidate) & ~found
        point = torch.where(away, candidate, point)
        found = found | away
        if not compiling and bool(found.all()):
            break
    infinite = torch.full_like(point, math.inf) * torch.sign(step)
    return torch.where(found, point, infinite)


class RegionSet:
    """A :class:`~torchregress.joint.JointRegion` as the set of a joint predictive."""

    def __init__(self, region: Any, alphas: tuple[float, ...]) -> None:
        self.region = region
        self.alphas = tuple(float(a) for a in alphas)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        inside = self.region.contains(y)
        if len(self.alphas) > 1:
            inside = inside[..., self.alphas.index(alpha)]
        return inside

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        region = self.region
        region._require_complete_rows("interval()")
        closed = region.score._closed_box(region._state, region.threshold, region._masked)
        if closed is None:
            raise TypeError(
                f"the bounding box of a {region.score!r} region has no closed form; test "
                "membership with contains(out, y), or take a Monte Carlo inner estimate with "
                "cp.region(pred).bounding_box()"
            )
        lower, upper = closed
        level = self.alphas.index(alpha)
        return lower[:, level], upper[:, level]

    def map(self, fn: Callable[..., Any], *others: RegionSet) -> RegionSet:
        raise TypeError(
            "the region of a JointConformal output does not follow tree_map; call the "
            "predictor on the selected or moved predictive instead"
        )
