"""Predictive draws and quantile sets as :class:`torch.distributions.Distribution` objects.

Wrapping draws or quantiles states their layout once, so every metric and loss
reads them the same way, and scores that have an exact form for them (CRPS of
an ensemble, CRPS of a piecewise-linear quantile function) use it.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, constraints

__all__ = ["Empirical", "Histogram", "QuantileDistribution"]


def _validating(validate_args: Optional[bool]) -> bool:
    """Whether to run the argument checks that read tensor values: always, unless
    ``validate_args=False`` (as ``vmap`` and ``torch.export`` need) or while
    ``torch.compile`` traces, which cannot branch on tensor values. They ignore torch's
    global default, which importing zuko turns off."""
    return validate_args is not False and not torch.compiler.is_compiling()


class Empirical(Distribution):
    """Equal-weight distribution of predictive draws.

    Args:
        samples: Draws, with the draw axis at ``sample_dim``.
        sample_dim: Axis of ``samples`` that indexes the draws. Default 0, so
            ``[S, N]`` or ``[S, N, D]``, the layout of ``sample((S,))`` of any
            torch distribution, :class:`~torchregress.joint.JointPredictive`
            included.
        event_dims: Number of trailing axes that form one joint outcome
            (``1`` for ``[S, N, D]`` draws scored jointly, e.g. by the energy
            score). Default 0: every trailing axis is a batch axis.

    ``log_prob`` is undefined (draws have no density); ``cdf`` and ``icdf`` are
    the empirical CDF and the linearly interpolated sample quantile.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> draws = torch.tensor([[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]])  # [S=3, N=2]
        >>> d = Empirical(draws)
        >>> d.batch_shape, d.mean
        (torch.Size([2]), tensor([ 1., 11.]))
    """

    arg_constraints: dict = {}
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        samples: Tensor,
        sample_dim: int = 0,
        event_dims: int = 0,
        validate_args: Optional[bool] = None,
    ) -> None:
        samples = torch.as_tensor(samples)
        if not samples.is_floating_point():
            samples = samples.to(torch.get_default_dtype())
        if samples.dim() < 1:
            raise ValueError("samples needs at least one axis (the draws)")
        samples = samples.movedim(sample_dim, 0)
        if event_dims < 0 or event_dims > samples.dim() - 1:
            raise ValueError(
                f"event_dims={event_dims} does not fit samples of shape {tuple(samples.shape)}"
            )
        self.samples = samples
        self.event_dims = event_dims
        rest = samples.shape[1:]
        split = len(rest) - event_dims
        super().__init__(
            batch_shape=rest[:split], event_shape=rest[split:], validate_args=validate_args
        )

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def mean(self) -> Tensor:
        return self.samples.mean(dim=0)

    @property
    def variance(self) -> Tensor:
        if self.n_samples < 2:
            return torch.zeros_like(self.samples[0])
        return self.samples.var(dim=0, correction=1)

    @property
    def covariance_matrix(self) -> Tensor:
        if self.event_dims != 1:
            raise NotImplementedError("covariance_matrix needs event_dims=1")
        centred = self.samples - self.mean
        denom = max(self.n_samples - 1, 1)
        return torch.einsum("s...i,s...j->...ij", centred, centred) / denom

    def expand(
        self, batch_shape: torch.Size, _instance: Optional[Distribution] = None
    ) -> "Empirical":
        batch_shape = torch.Size(batch_shape)
        shape = (self.n_samples,) + batch_shape + self.event_shape
        return Empirical(self.samples.expand(shape), 0, self.event_dims, validate_args=False)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        sample_shape = torch.Size(sample_shape)
        n = int(math.prod(sample_shape))
        idx = torch.randint(self.n_samples, (n,) + self.batch_shape, device=self.samples.device)
        idx = idx.reshape(idx.shape + (1,) * self.event_dims).expand(
            (n,) + self.batch_shape + self.event_shape
        )
        draws = torch.gather(self.samples, 0, idx)
        return draws.reshape(sample_shape + self.batch_shape + self.event_shape)

    def log_prob(self, value: Tensor) -> Tensor:
        raise NotImplementedError(
            "Empirical draws have no density; score them with crps, energy_score or "
            "variogram_score, or fit a density first"
        )

    def _univariate(self, what: str) -> None:
        if self.event_dims:
            raise NotImplementedError(f"{what} is defined for event_dims=0 only")

    def cdf(self, value: Tensor) -> Tensor:
        self._univariate("cdf")
        draws = self.samples.movedim(0, -1)  # batch + (draws,)
        value = torch.as_tensor(value, dtype=draws.dtype, device=draws.device)
        return (draws <= value.unsqueeze(-1)).to(draws.dtype).mean(dim=-1)

    def icdf(self, value: Tensor) -> Tensor:
        self._univariate("icdf")
        ordered = self.samples.sort(dim=0).values.movedim(0, -1)  # batch + (draws,)
        value = torch.as_tensor(value, dtype=ordered.dtype, device=ordered.device)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        pos = value.expand(shape) * (self.n_samples - 1)
        lo = pos.floor().clamp(0, self.n_samples - 1).long()
        hi = (lo + 1).clamp(max=self.n_samples - 1)
        frac = pos - lo.to(pos.dtype)
        ordered = ordered.expand(shape + (self.n_samples,))
        q_lo = torch.gather(ordered, -1, lo.unsqueeze(-1)).squeeze(-1)
        q_hi = torch.gather(ordered, -1, hi.unsqueeze(-1)).squeeze(-1)
        return q_lo + frac * (q_hi - q_lo)


class QuantileDistribution(Distribution):
    r"""Distribution given by quantiles, with a piecewise-linear quantile function.

    Args:
        levels: Strictly increasing quantile levels in ``(0, 1)``, shape ``[Q]``
            (shared by every row) or ``[..., Q]``, with ``Q >= 2``.
        values: Quantiles, shape ``[..., Q]`` (the level axis last). They are
            sorted along that axis, so crossed quantiles become valid.
        min_width: Smallest gap between neighbouring quantiles, which keeps the
            density finite when two quantiles coincide.

    Between the outer quantiles the CDF interpolates linearly; beyond them it
    continues with the slope of the outer segment until it reaches 0 or 1, so
    the support is bounded and the density is piecewise constant. CRPS of this
    distribution is exact (:func:`torchregress.metrics.crps`).

    Example:
        >>> import torch
        >>> from torchregress.distributions import QuantileDistribution
        >>> levels = torch.tensor([0.25, 0.5, 0.75])
        >>> d = QuantileDistribution(levels, torch.tensor([[-1.0, 0.0, 1.0]]))
        >>> d.cdf(torch.tensor([0.5])), d.icdf(torch.tensor([0.5]))
        (tensor([0.6250]), tensor([0.]))
    """

    arg_constraints: dict = {}
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        levels: Union[Tensor, Sequence[float]],
        values: Tensor,
        min_width: float = 1e-12,
        validate_args: Optional[bool] = None,
    ) -> None:
        values = torch.as_tensor(values)
        if not values.is_floating_point():
            values = values.to(torch.get_default_dtype())
        levels = torch.as_tensor(levels, dtype=values.dtype, device=values.device)
        if levels.dim() < 1 or levels.shape[-1] < 2:
            raise ValueError("levels needs at least two entries on its last axis")
        if values.shape[-1] != levels.shape[-1]:
            raise ValueError(
                f"values has {values.shape[-1]} quantiles on its last axis, "
                f"but {levels.shape[-1]} levels were given"
            )
        if _validating(validate_args):
            inside = ((levels > 0) & (levels < 1)).all()
            if not bool(inside & (levels.diff(dim=-1) > 0).all()):
                raise ValueError("levels must be strictly increasing inside (0, 1)")
        batch_shape = torch.broadcast_shapes(values.shape[:-1], levels.shape[:-1])
        self.levels = levels
        self.min_width = min_width
        self.values = values.expand(batch_shape + values.shape[-1:]).sort(dim=-1).values
        gaps = self.values.diff(dim=-1).clamp_min(min_width)
        q = torch.cat([self.values[..., :1], self.values[..., :1] + gaps.cumsum(-1)], dim=-1)
        dl = levels.diff(dim=-1)
        left = q[..., :1] - levels[..., :1] * gaps[..., :1] / dl[..., :1]
        right = q[..., -1:] + (1.0 - levels[..., -1:]) * gaps[..., -1:] / dl[..., -1:]
        self.knots = torch.cat([left, q, right], dim=-1)  # [..., Q + 2]
        zero = levels.new_zeros(levels.shape[:-1] + (1,))
        self.knot_levels = torch.cat([zero, levels, zero + 1.0], dim=-1)  # [Q + 2] or [..., Q + 2]
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def expand(
        self, batch_shape: torch.Size, _instance: Optional[Distribution] = None
    ) -> "QuantileDistribution":
        batch_shape = torch.Size(batch_shape)
        levels = self.levels
        if levels.dim() > 1:
            levels = levels.expand(batch_shape + levels.shape[-1:])
        return QuantileDistribution(
            levels,
            self.values.expand(batch_shape + self.values.shape[-1:]),
            self.min_width,
            validate_args=False,
        )

    def _levels_at(self, idx: Tensor) -> Tensor:
        """Knot levels at knot indices ``idx``."""
        kl = self.knot_levels
        if kl.dim() == 1:
            return kl[idx]
        kl = kl.expand(idx.shape + kl.shape[-1:])
        return torch.gather(kl, -1, idx.unsqueeze(-1)).squeeze(-1)

    @property
    def mean(self) -> Tensor:
        a, b = self.knots[..., :-1], self.knots[..., 1:]
        return (self.knot_levels.diff() * (a + b) / 2.0).sum(-1)

    @property
    def variance(self) -> Tensor:
        a, b = self.knots[..., :-1], self.knots[..., 1:]
        second = (self.knot_levels.diff() * (a * a + a * b + b * b) / 3.0).sum(-1)
        return (second - self.mean.square()).clamp_min(0.0)

    def _segment(self, value: Tensor) -> tuple[Tensor, Tensor]:
        value = torch.as_tensor(value, dtype=self.knots.dtype, device=self.knots.device)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        knots = self.knots.expand(shape + self.knots.shape[-1:]).contiguous()
        value = value.expand(shape).contiguous()
        idx = torch.searchsorted(knots, value.unsqueeze(-1), right=True).squeeze(-1)
        return knots, idx.clamp(1, knots.shape[-1] - 1)

    def cdf(self, value: Tensor) -> Tensor:
        knots, idx = self._segment(value)
        value = torch.as_tensor(value, dtype=knots.dtype).expand(knots.shape[:-1])
        a = torch.gather(knots, -1, (idx - 1).unsqueeze(-1)).squeeze(-1)
        b = torch.gather(knots, -1, idx.unsqueeze(-1)).squeeze(-1)
        fa, fb = self._levels_at(idx - 1), self._levels_at(idx)
        t = ((value - a) / (b - a)).clamp(0.0, 1.0)
        return fa + t * (fb - fa)

    def log_prob(self, value: Tensor) -> Tensor:
        knots, idx = self._segment(value)
        value = torch.as_tensor(value, dtype=knots.dtype).expand(knots.shape[:-1])
        a = torch.gather(knots, -1, (idx - 1).unsqueeze(-1)).squeeze(-1)
        b = torch.gather(knots, -1, idx.unsqueeze(-1)).squeeze(-1)
        dens = (self._levels_at(idx) - self._levels_at(idx - 1)) / (b - a)
        inside = (value >= knots[..., 0]) & (value <= knots[..., -1])
        return torch.where(inside, torch.log(dens), torch.full_like(dens, float("-inf")))

    def icdf(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(value, dtype=self.knots.dtype, device=self.knots.device)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        value = value.expand(shape)
        kl = self.knot_levels
        if kl.dim() == 1:
            idx = torch.searchsorted(kl, value.contiguous(), right=True)
        else:
            kl = kl.expand(shape + kl.shape[-1:]).contiguous()
            idx = torch.searchsorted(kl, value.unsqueeze(-1).contiguous(), right=True)
            idx = idx.squeeze(-1)
        idx = idx.clamp(1, kl.shape[-1] - 1)
        knots = self.knots.expand(shape + self.knots.shape[-1:])
        a = torch.gather(knots, -1, (idx - 1).unsqueeze(-1)).squeeze(-1)
        b = torch.gather(knots, -1, idx.unsqueeze(-1)).squeeze(-1)
        fa, fb = self._levels_at(idx - 1), self._levels_at(idx)
        return a + (value - fa) / (fb - fa) * (b - a)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        u = torch.rand(shape, dtype=self.knots.dtype, device=self.knots.device)
        return self.icdf(u)


class Histogram(Distribution):
    r"""Distribution with a piecewise-constant density on bin edges.

    Args:
        edges: Strictly increasing bin edges, shape ``[K + 1]`` (shared by every
            row) or ``[..., K + 1]``.
        probs: Non-negative bin masses, shape ``[..., K]``. Each row is divided
            by its sum, so unnormalised counts are fine.

    The mass of each bin is spread uniformly over it, so the CDF is linear
    between edges and the support is ``[edges[0], edges[-1]]``. CRPS
    (:func:`torchregress.metrics.crps`) and the highest-density level
    (:func:`torchregress.metrics.hpd_level`) are exact.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Histogram
        >>> d = Histogram(torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[1.0, 3.0]]))
        >>> d.cdf(torch.tensor([1.5])), d.mean
        (tensor([0.6250]), tensor([1.2500]))
    """

    arg_constraints: dict = {}
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        edges: Union[Tensor, Sequence[float]],
        probs: Tensor,
        validate_args: Optional[bool] = None,
    ) -> None:
        probs = torch.as_tensor(probs)
        if not probs.is_floating_point():
            probs = probs.to(torch.get_default_dtype())
        edges = torch.as_tensor(edges, dtype=probs.dtype, device=probs.device)
        if probs.dim() < 1 or edges.dim() < 1 or edges.shape[-1] != probs.shape[-1] + 1:
            raise ValueError(
                f"edges must have one more entry than probs on the last axis, got "
                f"{tuple(edges.shape)} and {tuple(probs.shape)}"
            )
        total = probs.sum(-1, keepdim=True)
        if _validating(validate_args):
            if not bool((edges.diff(dim=-1) > 0).all()):
                raise ValueError("edges must be strictly increasing")
            if bool((probs < 0).any()):
                raise ValueError("probs must be non-negative")
            if bool((total <= 0).any()):
                raise ValueError("every row of probs needs positive mass")
        self.edges = edges
        self.probs = probs / total
        zero = self.probs.new_zeros(self.probs.shape[:-1] + (1,))
        self.cdf_knots = torch.cat([zero, self.probs.cumsum(-1)], dim=-1).clamp(max=1.0)
        batch_shape = torch.broadcast_shapes(probs.shape[:-1], edges.shape[:-1])
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def expand(
        self, batch_shape: torch.Size, _instance: Optional[Distribution] = None
    ) -> "Histogram":
        batch_shape = torch.Size(batch_shape)
        edges = (
            self.edges
            if self.edges.dim() == 1
            else self.edges.expand(batch_shape + self.edges.shape[-1:])
        )
        probs = self.probs.expand(batch_shape + self.probs.shape[-1:])
        return Histogram(edges, probs, validate_args=False)

    @property
    def widths(self) -> Tensor:
        return self.edges.diff(dim=-1)

    @property
    def density(self) -> Tensor:
        """Density in each bin, shape ``[..., K]``."""
        return self.probs / self.widths

    @property
    def mean(self) -> Tensor:
        a, b = self.edges[..., :-1], self.edges[..., 1:]
        return (self.probs * (a + b) / 2.0).sum(-1)

    @property
    def variance(self) -> Tensor:
        a, b = self.edges[..., :-1], self.edges[..., 1:]
        second = (self.probs * (a * a + a * b + b * b) / 3.0).sum(-1)
        return (second - self.mean.square()).clamp_min(0.0)

    def _locate(self, value: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Edges expanded to the broadcast shape, the value and its bin index (from 1)."""
        value = torch.as_tensor(value, dtype=self.probs.dtype, device=self.probs.device)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        edges = self.edges.expand(shape + self.edges.shape[-1:]).contiguous()
        value = value.expand(shape).contiguous()
        idx = torch.searchsorted(edges, value.unsqueeze(-1), right=True).squeeze(-1)
        return edges, value, idx.clamp(1, edges.shape[-1] - 1)

    def _gather(self, t: Tensor, idx: Tensor) -> Tensor:
        t = t.expand(idx.shape + t.shape[-1:])
        return torch.gather(t, -1, idx.unsqueeze(-1)).squeeze(-1)

    def cdf(self, value: Tensor) -> Tensor:
        edges, value, idx = self._locate(value)
        a, b = self._gather(edges, idx - 1), self._gather(edges, idx)
        fa, fb = self._gather(self.cdf_knots, idx - 1), self._gather(self.cdf_knots, idx)
        t = ((value - a) / (b - a)).clamp(0.0, 1.0)
        return fa + t * (fb - fa)

    def log_prob(self, value: Tensor) -> Tensor:
        edges, value, idx = self._locate(value)
        dens = self._gather(self.density, idx - 1)
        inside = (value >= edges[..., 0]) & (value <= edges[..., -1])
        return torch.where(inside, torch.log(dens), torch.full_like(dens, float("-inf")))

    def icdf(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(value, dtype=self.probs.dtype, device=self.probs.device)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        cum = self.cdf_knots.expand(shape + self.cdf_knots.shape[-1:]).contiguous()
        value = value.expand(shape).contiguous()
        idx = torch.searchsorted(cum, value.unsqueeze(-1), right=False).squeeze(-1)
        idx = idx.clamp(1, cum.shape[-1] - 1)
        edges = self.edges.expand(shape + self.edges.shape[-1:])
        a, b = self._gather(edges, idx - 1), self._gather(edges, idx)
        fa, fb = self._gather(cum, idx - 1), self._gather(cum, idx)
        t = (value - fa) / (fb - fa).clamp_min(torch.finfo(cum.dtype).tiny)
        return a + t.clamp(0.0, 1.0) * (b - a)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        u = torch.rand(shape, dtype=self.probs.dtype, device=self.probs.device)
        return self.icdf(u)
