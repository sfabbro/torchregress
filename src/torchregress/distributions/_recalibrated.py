r"""Distributions recalibrated through their CDF (private).

:class:`Recalibrated` is what :class:`~torchregress.calibration.PITCalibrator` and
:class:`~torchregress.calibration.BinnedPITCalibrator` return: the distribution with
CDF :math:`R(F(y))`, where :math:`F` is the CDF of the input and :math:`R` a monotone
piecewise-linear map of :math:`[0, 1]` fitted on held-out PIT values (Kuleshov et al.
2018).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Distribution

from ._special import _icdf_by_bisection
from .operators import _cdf
from .pytree import _reference_tensor, _register

__all__ = ["Recalibrated", "pit_map"]

# A knot table: strictly increasing ``u`` and ``r``, from (0, 0) to (1, 1).
Knots = tuple[tuple[float, ...], tuple[float, ...]]

_MAX_KNOTS = 512
_QUADRATURE_NODES = 256


def pit_map(pit: Tensor) -> Knots:
    """Knots of the recalibration map fitted on PIT values ``pit`` (any shape, in (0, 1)).

    ``R`` is the empirical CDF of the PIT values, at levels ``(i + 1/2) / n`` on the sorted
    values and linear between them, with ``R(0) = 0`` and ``R(1) = 1``. Tied values share
    one knot at their mean level. Above ``_MAX_KNOTS`` distinct values the map keeps that
    many, evenly spaced in rank, which changes ``R`` by far less than its sampling noise.
    """
    u = pit.detach().reshape(-1).double().sort().values
    n = u.numel()
    if n == 0:
        raise ValueError("need at least one PIT value")
    levels = (torch.arange(n, dtype=torch.float64, device=u.device) + 0.5) / n
    knots, inverse, counts = torch.unique_consecutive(u, return_inverse=True, return_counts=True)
    level = torch.zeros_like(knots).index_add_(0, inverse, levels) / counts
    if knots.numel() > _MAX_KNOTS:
        keep = torch.linspace(0, knots.numel() - 1, _MAX_KNOTS, device=u.device).round().long()
        knots, level = knots[keep], level[keep]
    inside = (knots > 0) & (knots < 1)
    u_knots = (0.0, *knots[inside].tolist(), 1.0)
    r_knots = (0.0, *level[inside].tolist(), 1.0)
    return u_knots, r_knots


@lru_cache(maxsize=None)
def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return 0.5 * (nodes + 1.0), 0.5 * weights


class Recalibrated(Distribution):
    r"""The distribution with CDF :math:`R(F(y))`.

    :math:`F` is the CDF of ``base`` (scalar event) and :math:`R` a monotone map of
    :math:`[0, 1]`, linear between knots ``(u_j, r_j)`` that run from ``(0, 0)`` to
    ``(1, 1)``. ``maps`` holds one knot table per cell and ``cell`` (an integer per row of
    the batch) picks the table of each row: one table for every row after
    :class:`~torchregress.calibration.PITCalibrator`, one per covariate cell after
    :class:`~torchregress.calibration.BinnedPITCalibrator`.

    ``cdf`` is :math:`R(F(y))`, ``log_prob`` is :math:`\log R'(F(y)) + \log f(y)` and
    ``icdf`` is :math:`F^{-1}(R^{-1}(q))` (by bisection when ``base`` has no ``icdf``);
    ``sample`` draws through ``icdf``. ``mean`` and ``variance`` are Gauss-Legendre
    quadratures of the quantile function (256 nodes), so they miss the far tails of
    heavy-tailed bases.
    """

    arg_constraints: dict = {}
    has_rsample = False

    def __init__(
        self,
        base: Distribution,
        maps: Sequence[Knots],
        cell: Optional[Tensor] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        if base.event_shape:
            raise ValueError("Recalibrated needs a scalar-event base distribution")
        self.base = base
        self.maps = tuple((tuple(u), tuple(r)) for u, r in maps)
        if not self.maps:
            raise ValueError("maps needs at least one knot table")
        ref = _reference_tensor(base)
        if cell is None:
            cell = torch.zeros((), dtype=torch.long, device=ref.device).expand(base.batch_shape)
        self.cell = cell.to(torch.long)
        super().__init__(base.batch_shape, validate_args=False)
        self._tables: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}

    @property
    def support(self) -> Any:  # type: ignore[override]
        return self.base.support

    def expand(self, batch_shape: torch.Size, _instance: Any = None) -> Recalibrated:
        batch_shape = torch.Size(batch_shape)
        return Recalibrated(self.base.expand(batch_shape), self.maps, self.cell.expand(batch_shape))

    def _table(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Every cell's ``u`` and ``r`` knots in one increasing sequence (cell ``c`` is
        shifted by ``2c``), and where each cell starts in it."""
        if device not in self._tables:
            u = [np.asarray(m[0]) + 2.0 * c for c, m in enumerate(self.maps)]
            r = [np.asarray(m[1]) + 2.0 * c for c, m in enumerate(self.maps)]
            starts = np.cumsum([0] + [len(m[0]) for m in self.maps])
            self._tables[device] = (
                torch.as_tensor(np.concatenate(u), dtype=torch.float64, device=device),
                torch.as_tensor(np.concatenate(r), dtype=torch.float64, device=device),
                torch.as_tensor(starts, dtype=torch.long, device=device),
            )
        return self._tables[device]

    def _interp(self, value: Tensor, forward: bool, exact: bool = False) -> tuple[Tensor, Tensor]:
        """``R(value)`` (``forward``) or ``R^{-1}(value)``, and the slope ``dR/du`` there
        (float64 with ``exact``, else in the dtype of ``value``)."""
        u_flat, r_flat, starts = self._table(value.device)
        xs, ys = (u_flat, r_flat) if forward else (r_flat, u_flat)
        cell = self.cell.to(value.device).expand(
            torch.broadcast_shapes(value.shape, self.cell.shape)
        )
        value = value.expand(cell.shape)
        offset = 2.0 * cell.to(torch.float64)
        q = value.to(torch.float64).clamp(0.0, 1.0) + offset
        j = torch.searchsorted(xs, q.reshape(-1).contiguous()).reshape(q.shape)
        j = torch.minimum(torch.maximum(j, starts[cell] + 1), starts[cell + 1] - 1)
        x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        t = ((q - x0) / (x1 - x0)).clamp(0.0, 1.0)
        out = y0 + t * (y1 - y0) - offset
        slope = (r_flat[j] - r_flat[j - 1]) / (u_flat[j] - u_flat[j - 1])
        if exact:
            return out, slope
        return out.to(value.dtype), slope.to(value.dtype)

    def cdf(self, value: Tensor) -> Tensor:
        return self._interp(_cdf(self.base, value), forward=True)[0]

    def log_prob(self, value: Tensor) -> Tensor:
        _, slope = self._interp(_cdf(self.base, value), forward=True)
        return torch.log(slope) + self.base.log_prob(value)

    def icdf(self, value: Tensor) -> Tensor:
        ref = _reference_tensor(self.base)
        value = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
        # The base quantile is taken at the float64 level: a level within float32
        # rounding of 0 or 1 (an extreme calibration PIT) would give an infinite quantile.
        level = self._interp(value, forward=False, exact=True)[0]
        try:
            out = self.base.icdf(level)
        except NotImplementedError:
            level = level.to(ref.dtype)
            return _icdf_by_bisection(self.base, level, cdf=lambda x: _cdf(self.base, x))
        return out.to(ref.dtype)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = torch.Size(sample_shape) + self.batch_shape
        ref = _reference_tensor(self.base)
        with torch.no_grad():
            return self.icdf(torch.rand(shape, dtype=ref.dtype, device=ref.device))

    def _moments(self) -> tuple[Tensor, Tensor]:
        ref = _reference_tensor(self.base)
        nodes, weights = _gauss_legendre(_QUADRATURE_NODES)
        q = torch.as_tensor(nodes, dtype=ref.dtype, device=ref.device)
        w = torch.as_tensor(weights, dtype=ref.dtype, device=ref.device)
        q = q.reshape((-1,) + (1,) * len(self.batch_shape)).expand((-1,) + self.batch_shape)
        x = self.icdf(q)
        w = w.reshape((-1,) + (1,) * len(self.batch_shape))
        mean = (w * x).sum(0)
        return mean, (w * (x - mean).square()).sum(0)

    @property
    def mean(self) -> Tensor:
        return self._moments()[0]

    @property
    def variance(self) -> Tensor:
        return self._moments()[1]


def _register_recalibrated() -> None:
    def parts(d: Recalibrated) -> tuple[Sequence[str], list[Any], Any]:
        return ("base", "cell"), [d.base, d.cell.expand(d.batch_shape)], d.maps

    def build(children: list[Any], maps: Any) -> Any:
        return Recalibrated(children[0], maps, children[1])

    _register(Recalibrated, parts, build)


_register_recalibrated()
