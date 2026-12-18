r"""What the conformal predictors return when called (private).

A conformal predictor called on predictions returns a distribution whose central
:math:`1 - \alpha` interval is the conformal set, row by row (per component for vector
targets): the input distribution mapped by the increasing affine map that sends its own
central interval onto the conformal one. Location-scale families stay in their family.
A tensor of point predictions stands for the point plus the law of the calibration
residuals, symmetrised (the conformal predictive distribution of the absolute residual
score, Vovk et al. 2019), so a point model gets a distribution as well.

A level-set predictor returns the input distribution unchanged (a shallow copy) carrying
its calibrated set: an object with ``alphas``, ``contains(y, alpha)`` and
``interval(alpha)``, which :func:`~torchregress.distributions.contains` and
:func:`~torchregress.distributions.interval` use.

A set can be unbounded on some rows (a test weight too large, too little kernel weight
near a row): those rows get an infinite interval and a warning, and the rest of the batch
is calibrated as usual. An interval predictor then leaves their distributions as given
and carries the exact bounds (:class:`BoundsSet`).
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from typing import Any, Callable, Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal

from torchregress.distributions._affine import onto
from torchregress.distributions._recalibrated import Knots, Recalibrated, pit_map
from torchregress.distributions._special import _icdf_by_bisection
from torchregress.distributions.intervals import _LEVEL_ATTR, _SET_ATTR, _candidates, interval
from torchregress.distributions.operators import _cdf
from torchregress.distributions.pytree import _reference_tensor, tree_map
from torchregress.utils.validation import _values_checked

Prediction = Union[Distribution, Tensor]


def value_shape(pred: Prediction, who: str) -> torch.Size:
    """Shape of the targets that ``pred`` predicts: ``batch_shape + event_shape`` of a
    distribution (rows on the first batch axis), or the shape of a tensor of points."""
    if isinstance(pred, Distribution):
        if not pred.batch_shape:
            raise ValueError(
                f"{who} needs one prediction per row: a distribution with a batch axis, "
                f"got {type(pred).__name__} with batch shape ()"
            )
        return torch.Size(pred.batch_shape + pred.event_shape)
    shape = torch.as_tensor(pred).shape
    if not shape:
        raise ValueError(f"{who} needs one prediction per row, got a scalar")
    return shape


def device_of(pred: Prediction) -> torch.device:
    if isinstance(pred, Distribution):
        return _reference_tensor(pred).device
    return torch.as_tensor(pred).device


def target_like(y: Any, shape: torch.Size, device: torch.device, who: str) -> Tensor:
    """``y`` with the value shape of the predictions (``[n]`` and ``[n, 1]`` agree)."""
    target = torch.as_tensor(y, device=device)
    if target.numel() != math.prod(shape) or (target.dim() and target.shape[0] != shape[0]):
        raise ValueError(
            f"{who}: y has shape {tuple(target.shape)}, the predictions predict targets of "
            f"shape {tuple(shape)} (one per row)"
        )
    return target.reshape(shape)


def rows2d(t: Tensor) -> Tensor:
    """``[n, ...] -> [n, k]``: the layout of the predictors' internal tensors."""
    return t.reshape(t.shape[0], -1)


def center(pred: Prediction, who: str) -> Tensor:
    """Point predictions: a tensor as it is, or the mean of a distribution."""
    if isinstance(pred, Distribution):
        try:
            return pred.mean
        except NotImplementedError as err:
            raise TypeError(
                f"{who} needs the mean of {type(pred).__name__}, which has none"
            ) from err
    return torch.as_tensor(pred)


def spread(dist: Distribution, who: str) -> Tensor:
    try:
        return dist.stddev
    except NotImplementedError as err:
        raise TypeError(
            f"{who} needs the standard deviation of {type(dist).__name__}, which has none"
        ) from err


def scalar_base(dist: Distribution) -> Distribution:
    base = dist
    while isinstance(base, Independent):
        base = base.base_dist
    return base


def quantile_at(dist: Distribution, level: Tensor) -> Tensor:
    """Per-element quantiles of a scalar-event (or ``Independent``) distribution at
    ``level``, which has its value shape; bisection on the CDF without ``icdf``."""
    base = scalar_base(dist)
    if base.event_shape:
        raise TypeError(f"quantiles need a scalar event, got {type(dist).__name__}")
    ref = _reference_tensor(base)
    level = level.to(ref.dtype).reshape(base.batch_shape)
    try:
        q = base.icdf(level)
    except NotImplementedError:
        q = _icdf_by_bisection(base, level, cdf=lambda x: _cdf(base, x))
    return q.reshape(dist.batch_shape + dist.event_shape)


def continuous(dist: Distribution, who: str) -> None:
    base = scalar_base(dist)
    try:
        discrete = bool(getattr(base.support, "is_discrete", False))
    except NotImplementedError:
        discrete = False
    if discrete:
        raise TypeError(f"{who} needs a continuous distribution; {type(base).__name__} is discrete")


class ResidualLaw:
    """The calibration residuals of point predictions, symmetrised, per component.

    The law of ``|y - yhat|`` with a random sign: a ``Normal(0, s)`` reference
    recalibrated through its PIT values, so it keeps a density and finite moments, and
    at most 512 knots whatever the number of calibration rows.
    """

    def __init__(self, maps: tuple[Knots, ...], scale: Tensor) -> None:
        self.maps = maps
        self.scale = scale

    @classmethod
    def fit(cls, point: Tensor, target: Tensor) -> ResidualLaw:
        r = (target.detach() - point.detach()).reshape(point.shape[0], -1).double()
        scale = r.square().mean(0).sqrt()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        z = r.abs() / scale
        u = torch.special.ndtr(torch.cat([z, -z], 0))
        return cls(tuple(pit_map(u[:, j]) for j in range(r.shape[1])), scale)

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


def rows_needed(alpha: float) -> int:
    """Fewest calibration rows whose split-conformal threshold is finite at ``alpha``:
    the smallest ``n`` with ``ceil((n + 1)(1 - alpha)) <= n``."""
    n = max(1, int((1.0 - alpha) / alpha) - 2)
    while math.ceil((n + 1) * (1.0 - alpha)) > n:
        n += 1
    return n


def require_finite(
    q_hat: Any, alpha: float, n: int, who: str, weighted: bool, why: Optional[str] = None
) -> None:
    """Raise when a calibrated threshold is infinite: every set would be unbounded.
    ``why`` replaces the default reason for groups (a predictor whose groups have
    their own levels)."""
    hint = (
        "or calibration weights that leave too little mass below the test point"
        if weighted
        else f"it needs at least {rows_needed(alpha)} rows"
    )
    if isinstance(q_hat, dict):
        bad = sorted(g for g, q in q_hat.items() if not bool(torch.isfinite(q).all()))
        if bad:
            raise ValueError(
                f"{who}: group(s) {bad} have too few calibration rows for alpha={alpha}, "
                f"so their prediction sets would be unbounded ({why or hint + ' per group'}); "
                "merge small groups, raise alpha or calibrate on more rows"
            )
    elif isinstance(q_hat, Tensor) and not bool(torch.isfinite(q_hat).all()):
        raise ValueError(
            f"{who}: {n} calibration rows are too few for alpha={alpha}, so every "
            f"prediction set would be unbounded ({hint}); raise alpha or calibrate "
            "on more rows"
        )


UNBOUNDED_HINT = (
    "too few calibration rows in their group, or test weights too large; raise alpha "
    "or calibrate on more rows"
)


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
        setattr(out, _LEVEL_ATTR, float(alpha))
    except AttributeError:
        pass
    return out


def level_of(dist: Distribution) -> Optional[float]:
    level = getattr(dist, _LEVEL_ATTR, None)
    return None if level is None else float(level)


# ---------------------------------------------------------------------------
# Level sets: the input distribution carrying its calibrated set
# ---------------------------------------------------------------------------


def with_set(dist: Distribution, carried: Any) -> Distribution:
    """A shallow copy of ``dist`` (the same parameters) that carries ``carried``."""
    out = copy.copy(dist)
    try:
        setattr(out, _SET_ATTR, carried)
    except AttributeError:
        pass
    return out


def _anchor(dist: Distribution) -> Tensor:
    """One value in the support of every row: a draw under a fixed seed (the caller's
    random state is kept), or under ``torch.compile``, which cannot fork the random
    state, the mean where it is finite (inside a convex support)."""
    if torch.compiler.is_compiling():
        try:
            mean = dist.mean
        except NotImplementedError:
            return _reference_tensor(dist).new_zeros(dist.batch_shape + dist.event_shape)
        return torch.where(torch.isfinite(mean), mean, torch.zeros_like(mean))
    ref = _reference_tensor(dist)
    devices = [ref.device] if ref.device.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        return dist.sample()


def log_density(dist: Distribution, y: Tensor, anchor: Optional[Tensor] = None) -> Tensor:
    """``dist.log_prob(y)``, ``-inf`` for values outside the support (which a validating
    distribution would refuse), ``y [*S, *batch, *event] -> [*S, *batch]``."""
    try:
        support = dist.support
        ok = None if support is None else support.check(y)
    except (NotImplementedError, ValueError):  # no support, or one that cannot be checked
        ok = None
    # torch.compile cannot branch on ``ok``: it always takes the masked path
    if ok is not None and (torch.compiler.is_compiling() or not bool(ok.all())):
        anchor = _anchor(dist) if anchor is None else anchor
        event = len(dist.event_shape)
        y = torch.where(ok.reshape(ok.shape + (1,) * event), y, anchor.to(y))
        lp = dist.log_prob(y)
        return torch.where(ok, lp, torch.full_like(lp, -math.inf))
    return dist.log_prob(y)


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
    """Lowest and highest point of ``{y : -log p(y) <= t}`` for each row of a
    distribution over one value (a scalar event, or an event of one element): the
    search of :func:`level_hull`, started on its ``[1e-6, 1 - 1e-6]`` quantile range
    (the range of draws without a CDF). Bounds have the batch shape."""
    ref = _reference_tensor(dist)
    event = dist.event_shape
    lo, hi = _search_range(dist, ref)
    anchor = _anchor(dist)

    def score_of(v: Tensor) -> Tensor:  # v [*S, *batch] -> [*S, *batch]
        return -log_density(dist, v.reshape(v.shape + event), anchor)

    return level_hull(score_of, threshold, lo, hi, grid_size)


@torch.no_grad()
def level_hull(
    score_of: Callable[[Tensor], Tensor],
    threshold: Tensor,
    lo: Tensor,
    hi: Tensor,
    grid_size: int,
) -> tuple[Tensor, Tensor]:
    """Lowest and highest point of the set ``{v : score_of(v) <= t}`` of each row, for
    scores of one value per row (``score_of`` maps values ``[*S, *batch]`` to scores of
    the same shape), found on a grid over ``[lo, hi]`` (batch shape), walking outward
    when the set reaches past it, and refined by bisection; both bounds sit just
    outside the set. A row whose set holds no grid point gets the point of the grid
    with the lowest score, twice, and a row with an infinite threshold gets infinite
    bounds. Bounds have the batch shape."""
    batch = lo.shape
    t = threshold.to(device=lo.device, dtype=lo.dtype).expand(batch)
    every = t == math.inf  # the set holds every value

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


class BinSet:
    """The most probable bins of each row, in order, until the calibrated mass is
    reached (:class:`R2CConformal`); a target counts by its bin."""

    def __init__(self, edges: Tensor, probs: Tensor, threshold: Tensor, alpha: float) -> None:
        sorted_probs, order = probs.sort(dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        before = torch.cat([torch.zeros_like(cumulative[..., :1]), cumulative[..., :-1]], -1)
        kept = before < threshold.to(probs).unsqueeze(-1)
        self.included = torch.zeros_like(kept).scatter(-1, order, kept)  # [n, K], bin order
        self.edges = edges
        self.alphas = (float(alpha),)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        n, k = self.included.shape
        y = _candidates(y, torch.Size([n]), self.edges)
        bins = torch.searchsorted(self.edges[1:-1].contiguous(), y.contiguous())
        hit = self.included.expand(y.shape + (k,)).gather(-1, bins.unsqueeze(-1)).squeeze(-1)
        return hit & (y >= self.edges[0]) & (y <= self.edges[-1])

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        inf = torch.full_like(self.edges[1:], math.inf)
        lower = torch.where(self.included, self.edges[:-1], inf).amin(-1)
        upper = torch.where(self.included, self.edges[1:], -inf).amax(-1)
        return lower, upper

    def map(self, fn: Callable[..., Any], *others: BinSet) -> BinSet:
        sets = (self, *others)
        _same_levels(sets)
        included = fn(*(s.included for s in sets)).to(torch.bool)
        if included.dim() != 2:
            raise TypeError(
                "the bins of an R2CConformal output follow a selection of rows or a move, "
                f"not a change of batch shape (got {tuple(included.shape[:-1])})"
            )
        # the edges are shared: mapped as every row's copy, then read from one row
        edges = fn(*(_by_rows(s.edges, s.included.shape[:-1], 1) for s in sets))
        edges = edges.reshape(-1, edges.shape[-1])[0] if edges.numel() else self.edges.to(edges)
        out = object.__new__(BinSet)
        out.included, out.edges, out.alphas = included, edges, self.alphas
        return out


def gaussian_score(mean: Tensor, cov: Tensor, y: Tensor, kind: str) -> Tensor:
    """Mahalanobis (``kind="mahalanobis"``) or Gaussian negative log-likelihood score of
    ``y [*S, n, d]`` under ``mean [n, d]`` and ``cov`` (``[n, d]`` diagonal or
    ``[n, d, d]``): ``[*S, n]``."""
    diff = y - mean
    d = mean.shape[-1]
    if cov.dim() == mean.dim():
        var = cov.clamp_min(torch.finfo(mean.dtype).tiny)
        quad = (diff.square() / var).sum(-1)
        logdet = var.log().sum(-1)
    else:
        chol = torch.linalg.cholesky(cov)
        z = torch.linalg.solve_triangular(chol, diff.unsqueeze(-1), upper=False).squeeze(-1)
        quad = z.square().sum(-1)
        logdet = 2.0 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    if kind == "nll":
        return 0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)
    return quad


class EllipsoidSet:
    """``{y : s(y) <= r}`` for a Gaussian score (:class:`MultivariateScoreConformal`):
    an ellipsoid per row."""

    def __init__(self, mean: Tensor, cov: Tensor, radius: Tensor, alpha: float, kind: str) -> None:
        self.mean = mean
        self.cov = cov
        self.radius = radius
        self.kind = kind
        self.alphas = (float(alpha),)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        y = _candidates(y, self.mean.shape, self.mean).to(self.mean.dtype)
        score = gaussian_score(self.mean, self.cov, y, self.kind)
        return score <= self.radius.to(score)

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        """The bounding box: ``mean +- sqrt(q * diag(cov))``, with ``q`` the squared
        Mahalanobis radius."""
        diagonal = self.cov if self.cov.dim() == self.mean.dim() else self.cov.diagonal(0, -2, -1)
        q = self.radius.to(self.mean)
        if self.kind == "nll":
            d = self.mean.shape[-1]
            if self.cov.dim() == self.mean.dim():
                logdet = diagonal.clamp_min(torch.finfo(self.mean.dtype).tiny).log().sum(-1)
            else:
                logdet = torch.linalg.slogdet(self.cov).logabsdet
            q = 2.0 * q - d * math.log(2.0 * math.pi) - logdet
        half = (q.clamp(min=0).unsqueeze(-1) * diagonal).sqrt()
        half = torch.where((q == math.inf).unsqueeze(-1), math.inf, half)
        return self.mean - half, self.mean + half

    def map(self, fn: Callable[..., Any], *others: EllipsoidSet) -> EllipsoidSet:
        sets = (self, *others)
        _same_levels(sets)
        mean = fn(*(s.mean for s in sets))
        cov = fn(
            *(_by_rows(s.cov, s.mean.shape[:-1], s.cov.dim() - s.mean.dim() + 1) for s in sets)
        )
        radius = fn(*(_by_rows(s.radius, s.mean.shape[:-1]) for s in sets))
        return EllipsoidSet(mean, cov, radius, self.alphas[0], self.kind)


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
