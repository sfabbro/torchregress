r"""Distributions recalibrated through their CDF (private).

:class:`Recalibrated` is a univariate distribution whose CDF :math:`F` went through a map
:math:`G` fitted on held-out targets, and :class:`RecalibratedJoint` a joint distribution
whose marginals did, with its dependence between targets (its copula) unchanged. They are what
the PIT calibrators of :mod:`torchregress.calibration` return. The maps act on normal scores,
:math:`\tilde G = \Phi^{-1} \circ G \circ \Phi`, so nothing is lost where :math:`F` rounds
to 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution
from torch.types import _size

from ..utils.numerics import normal_cdf, normal_icdf, work_dtype
from ._support import Density, density, log_density, within
from ._univariate import _from_normal_scores, _normal_scores
from .masking import _observed, exact_marginals
from .operators import _register_marginal, marginal
from .pytree import _map_params, _reference_tensor, _register

_NODES = 256  # quadrature nodes of the moments, over normal scores
_SPAN = 8.0  # normal scores within which they lie


class _Spline:
    r"""A strictly increasing :math:`C^1` map of the real line through knots :math:`(x_k, y_k)`.

    Monotone rational-quadratic between the knots (Gregory and Delbourgo 1982), with the
    harmonic mean of the neighbouring secants as slope at each inner knot, so it is monotone
    for any increasing knots and exact where they lie on a line. Beyond the outer knots it is
    linear, with the secant over ``tail_span`` intervals as slope, which steadies the tails of
    noisy knots. Value, inverse (a quadratic root) and slope are in closed form.
    """

    def __init__(self, x: Any, y: Any, tail_span: int = 1) -> None:
        x, y = (torch.as_tensor(t, dtype=torch.float64).detach().cpu() for t in (x, y))
        if x.dim() != 1 or x.shape != y.shape or x.shape[0] < 2:
            raise ValueError("knots must be two 1-D tensors of the same length >= 2")
        if not bool((x.diff() > 0).all() and (y.diff() > 0).all()):
            raise ValueError("knots must be strictly increasing in both coordinates")
        s = y.diff() / x.diff()
        m = min(max(tail_span, 1), x.shape[0] - 1)
        left = (y[m] - y[0]) / (x[m] - x[0])
        right = (y[-1] - y[-1 - m]) / (x[-1] - x[-1 - m])
        inner = 2.0 * s[:-1] * s[1:] / (s[:-1] + s[1:])
        self.x, self.y = x, y
        self.slope = torch.cat([left.reshape(1), inner, right.reshape(1)])
        self.args = (tuple(x.tolist()), tuple(y.tolist()), tail_span)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Spline) and self.args == other.args

    def __hash__(self) -> int:
        return hash(self.args)

    def __call__(self, v: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        """``y(v)``, or ``x(v)`` with ``inverse``, and ``log dy/dx`` at that point."""
        x, y, slope = (t.to(v.device, v.dtype) for t in (self.x, self.y, self.slope))
        knots = y if inverse else x
        at = v.clamp(knots[0], knots[-1])
        k = torch.searchsorted(knots, at.contiguous(), right=True).sub(1).clamp(0, len(x) - 2)
        width, height, d0, d1 = (t[k] for t in (x.diff(), y.diff(), slope[:-1], slope[1:]))
        s = height / width
        bend = d0 + d1 - 2.0 * s
        if inverse:
            up = at - y[k]
            a, b, c = height * (s - d0) + up * bend, height * d0 - up * bend, -s * up
            t = (2.0 * c / (-b - (b.square() - 4.0 * a * c).clamp_min(0.0).sqrt())).clamp(0.0, 1.0)
        else:
            t = (at - x[k]) / width
        u = t * (1.0 - t)
        den = s + bend * u
        log_slope = 2.0 * (s / den).log()
        log_slope = log_slope + (d1 * t * t + 2.0 * s * u + d0 * (1.0 - t).square()).log()
        out = x[k] + t * width if inverse else y[k] + height * (s * t * t + d0 * u) / den
        for beyond, end in ((v < knots[0], 0), (v > knots[-1], -1)):
            step = (v - knots[end]) / slope[end] if inverse else (v - knots[end]) * slope[end]
            out = torch.where(beyond, (x if inverse else y)[end] + step, out)
            log_slope = torch.where(beyond, slope[end].log(), log_slope)
        return out, log_slope


def score_map(scores: Tensor, n_knots: Union[int, None, Literal["all"]] = None) -> _Spline:
    r"""The map :math:`\tilde G` fitted on the normal scores ``w`` of ``m`` held-out targets.

    A :class:`_Spline` through :math:`(w_{(k)}, \Phi^{-1}(k / (m + 1)))` at ``n_knots`` ranks
    :math:`k`, evenly spaced from 1 to ``m`` and symmetric about the middle one. Tied scores
    share one knot at their mean rank, and a single distinct score gives a shift.
    """
    w = scores.detach().reshape(-1).double().cpu().sort().values
    m = w.numel()
    if m == 0:
        raise ValueError("need at least one held-out target")
    value, count = torch.unique_consecutive(w, return_counts=True)
    rank = (count.cumsum(0) - 0.5 * (count - 1)).double()
    if n_knots is None:
        n_knots = 2 * min(50, max(5, round(0.25 * math.sqrt(m))))
    if n_knots != "all" and n_knots < value.numel():
        near = torch.linspace(1, m, n_knots, dtype=torch.float64).floor()
        half = near[: n_knots // 2]
        low = torch.searchsorted(rank, near[: (n_knots + 1) // 2])
        high = value.numel() - 1 - torch.searchsorted((m + 1 - rank).flip(0), half)
        keep = torch.cat([low, high]).unique()
        value, rank = value[keep], rank[keep]
    level = normal_icdf(rank / (m + 1))
    if value.numel() == 1:
        value, level = (torch.cat([t, t + 1.0]) for t in (value, level))
    return _Spline(value, level, tail_span=round(math.sqrt(value.numel())))


class Recalibrated(Distribution):
    r"""The univariate distribution with CDF :math:`\Phi(\tilde G(\Phi^{-1}(F(y))))`.

    :math:`F` is the CDF of ``base``. ``maps`` holds the fitted :math:`\tilde G`, and ``cell``
    (an integer per element of the batch) says which one an element uses: a single map for all
    of them, one per target or one per covariate cell. ``mean`` and ``variance`` are quadratures
    over normal scores between -8 and 8.
    """

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(
        self,
        base: Distribution,
        maps: Sequence[_Spline],
        cell: Optional[Tensor] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        if base.event_shape:
            raise ValueError("Recalibrated needs a scalar-event base distribution")
        self.base, self.maps = base, tuple(maps)
        ref = _reference_tensor(base)
        if cell is None:
            cell = torch.zeros((), dtype=torch.long, device=ref.device)
        self.cell = cell.expand(base.batch_shape)
        super().__init__(base.batch_shape, validate_args=False)
        self._dtype, self._device = ref.dtype, ref.device

    @property
    def support(self) -> Any:  # type: ignore[override]
        return self.base.support

    def expand(self, batch_shape: _size, _instance: Any = None) -> Recalibrated:
        batch_shape = torch.Size(batch_shape)
        return Recalibrated(self.base.expand(batch_shape), self.maps, self.cell.expand(batch_shape))

    def _work(self, value: Any) -> Tensor:
        return torch.as_tensor(value, dtype=work_dtype(self._device), device=self._device)

    def _map(self, w: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        r""":math:`\tilde G`, or its inverse, of ``w [*S, *batch]``, and the log slope there."""
        if len(self.maps) == 1:
            return self.maps[0](w, inverse)
        w = w.expand(torch.broadcast_shapes(w.shape, self.cell.shape))
        out, log_slope = torch.zeros_like(w), torch.zeros_like(w)
        for c, spline in enumerate(self.maps):
            mine = self.cell == c
            out[..., mine], log_slope[..., mine] = spline(w[..., mine], inverse)
        return out, log_slope

    def _to_normal(self, y: Tensor) -> Tensor:
        """The normal scores of ``y``."""
        return self._map(_normal_scores(self.base, self._work(y)))[0]

    def _from_normal(self, z: Tensor) -> Tensor:
        """The values with normal scores ``z``."""
        w = self._map(self._work(z), inverse=True)[0]
        return _from_normal_scores(self.base, w).to(self._dtype)

    def _scored(self, y: Tensor) -> tuple[Tensor, Density]:
        """The normal scores that ``y`` has here, its log density and whether it lies in the
        support."""
        lp, inside = density(self.base, y)
        w = _normal_scores(self.base, y)
        w = w if inside is None else torch.where(inside, w, 0.0)
        new, log_slope = self._map(w)
        return new, (lp + log_slope + 0.5 * (w.square() - new.square()), inside)

    def pull(self, y: Tensor) -> tuple[Tensor, Density]:
        """The value ``v`` that has under ``base`` the level that ``y`` has here, ``log dv/dy``,
        and whether ``y`` lies in the support."""
        new, (lp, inside) = self._scored(self._work(y))
        v = _from_normal_scores(self.base, new)
        return v, (lp - density(self.base, v)[0], inside)

    def push(self, v: Tensor) -> Tensor:
        """The value here at the level that ``v`` has under ``base``: the inverse of ``pull``."""
        return self._from_normal(_normal_scores(self.base, self._work(v)))

    def cdf(self, value: Tensor) -> Tensor:
        return normal_cdf(self._to_normal(value)).to(self._dtype)

    def icdf(self, value: Tensor) -> Tensor:
        return self._from_normal(normal_icdf(self._work(value)))

    def _density(self, value: Tensor) -> Density:
        _, (lp, inside) = self._scored(self._work(value))
        return lp.to(self._dtype), inside

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = torch.Size(sample_shape) + self.batch_shape
        with torch.no_grad():
            return self._from_normal(torch.randn(shape, device=self._device))

    def _moments(self) -> tuple[Tensor, Tensor]:
        z = self._work(torch.linspace(-_SPAN, _SPAN, _NODES))
        z = z.reshape((-1,) + (1,) * len(self.batch_shape))
        weight = torch.exp(-0.5 * z.square())
        weight = weight / weight.sum()
        x = self._from_normal(z.expand((-1,) + self.batch_shape)).to(z.dtype)
        mean = (weight * x).sum(0)
        return mean.to(self._dtype), (weight * (x - mean).square()).sum(0).to(self._dtype)

    @property
    def mean(self) -> Tensor:
        return self._moments()[0]

    @property
    def variance(self) -> Tensor:
        return self._moments()[1]


class RecalibratedJoint(Distribution):
    r"""A joint distribution with ``marginals`` for those of ``base``, and the copula of ``base``.

    With :math:`F_j` the marginal CDFs of ``base`` and :math:`F'_j` the new ones, it is the law
    of :math:`Y_j = F_j'^{-1}(F_j(V_j))` for :math:`V \sim` ``base``, so

    .. math::
        \log p(y) = \log p_{\mathrm{base}}(v) + \sum_j \log \frac{dv_j}{dy_j}, \qquad
        v_j = F_j^{-1}(F'_j(y_j)),

    and missing targets are integrated out exactly wherever ``base`` can do it.
    """

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(
        self, base: Distribution, marginals: Recalibrated, validate_args: Optional[bool] = None
    ) -> None:
        self.base, self.marginals = base, marginals
        super().__init__(base.batch_shape, base.event_shape, validate_args=False)

    @property
    def support(self) -> Any:  # type: ignore[override]
        return self.base.support

    @property
    def has_density(self) -> bool:
        return bool(getattr(self.base, "has_density", True))

    @property
    def exact_marginals(self) -> bool:
        return self.has_density and exact_marginals(self.base)

    def _per_target(self) -> Distribution:
        return self.marginals

    def expand(self, batch_shape: _size, _instance: Any = None) -> RecalibratedJoint:
        batch_shape = torch.Size(batch_shape)
        marginals = self.marginals.expand(batch_shape + self.event_shape)
        return RecalibratedJoint(self.base.expand(batch_shape), marginals)

    def _density(self, value: Tensor, mask: Optional[Tensor] = None) -> Density:
        dtype = self.marginals._dtype
        v, (change, inside) = self.marginals.pull(value)
        v, change = v.to(dtype), change.to(dtype)
        if mask is None:
            lp, seen = density(self.base, v)[0], torch.ones_like(v, dtype=torch.bool)
        else:
            lp, seen = _observed(self.base, v, mask)[0], mask
        inside = None if inside is None else (inside | ~seen).all(-1)
        return lp + torch.where(seen, change, 0.0).sum(-1), inside

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        return within(*self._density(value, mask))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.marginals.push(self.base.sample(torch.Size(sample_shape)))

    @property
    def mean(self) -> Tensor:
        return self.marginals.mean

    @property
    def variance(self) -> Tensor:
        return self.marginals.variance


@_register_marginal(RecalibratedJoint)
def _marginal_recalibrated(d: RecalibratedJoint, idx: list[int], squeeze: bool) -> Distribution:
    axis = len(d.batch_shape)
    if squeeze:
        return _map_params(lambda t: t.select(axis, idx[0]), d.marginals)
    at = torch.as_tensor(idx, device=d.marginals.cell.device)
    marginals = _map_params(lambda t: t.index_select(axis, at.to(t.device)), d.marginals)
    return RecalibratedJoint(marginal(d.base, idx), marginals)


_register(
    Recalibrated,
    lambda d: (("base", "cell"), [d.base, d.cell], d.maps),
    lambda c, maps: Recalibrated(c[0], maps, c[1]),
    dump=lambda maps: [spline.args for spline in maps],
    load=lambda args: tuple(_Spline(*a) for a in args),
)
_register(
    RecalibratedJoint,
    lambda d: (("base", "marginals"), [d.base, d.marginals], None),
    lambda c, _: RecalibratedJoint(*c),
)
