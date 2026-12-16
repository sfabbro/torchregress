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

__all__ = ["Empirical", "QuantileDistribution"]


class Empirical(Distribution):
    """Equal-weight distribution of predictive draws.

    Args:
        samples: Draws, with the draw axis at ``sample_dim``.
        sample_dim: Axis of ``samples`` that indexes the draws. Default 0, so
            ``[S, N]`` or ``[S, N, D]``. Draws of a
            :class:`~torchregress.joint.JointPredictive` (``sample(S)`` is
            ``[N, S, D]``) use ``sample_dim=1``.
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

    def expand(self, batch_shape: torch.Size, _instance: Optional[Distribution] = None) -> "Empirical":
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
        return (self.samples <= value).to(self.samples.dtype).mean(dim=0)

    def icdf(self, value: Tensor) -> Tensor:
        self._univariate("icdf")
        ordered = self.samples.sort(dim=0).values
        value = torch.as_tensor(value, dtype=ordered.dtype, device=ordered.device)
        pos = value.expand(self.batch_shape) * (self.n_samples - 1)
        lo = pos.floor().clamp(0, self.n_samples - 1).long()
        hi = (lo + 1).clamp(max=self.n_samples - 1)
        frac = pos - lo.to(pos.dtype)
        q_lo = torch.gather(ordered, 0, lo.unsqueeze(0)).squeeze(0)
        q_hi = torch.gather(ordered, 0, hi.unsqueeze(0)).squeeze(0)
        return q_lo + frac * (q_hi - q_lo)


class QuantileDistribution(Distribution):
    r"""Distribution given by quantiles, with a piecewise-linear quantile function.

    Args:
        levels: Strictly increasing quantile levels in ``(0, 1)``, shape ``[Q]``
            with ``Q >= 2``.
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
        if levels.dim() != 1 or levels.numel() < 2:
            raise ValueError("levels must be a 1-D tensor with at least two entries")
        if values.shape[-1] != levels.numel():
            raise ValueError(
                f"values has {values.shape[-1]} quantiles on its last axis, "
                f"but {levels.numel()} levels were given"
            )
        if not bool(((levels > 0) & (levels < 1)).all()) or not bool((levels.diff() > 0).all()):
            raise ValueError("levels must be strictly increasing inside (0, 1)")
        self.levels = levels
        self.values = values.sort(dim=-1).values
        gaps = self.values.diff(dim=-1).clamp_min(min_width)
        q = torch.cat([self.values[..., :1], self.values[..., :1] + gaps.cumsum(-1)], dim=-1)
        dl = levels.diff()
        left = q[..., :1] - levels[0] * gaps[..., :1] / dl[0]
        right = q[..., -1:] + (1.0 - levels[-1]) * gaps[..., -1:] / dl[-1]
        self.knots = torch.cat([left, q, right], dim=-1)  # [..., Q + 2]
        zero = levels.new_zeros(1)
        self.knot_levels = torch.cat([zero, levels, zero + 1.0])  # [Q + 2]
        super().__init__(batch_shape=values.shape[:-1], validate_args=validate_args)

    def expand(
        self, batch_shape: torch.Size, _instance: Optional[Distribution] = None
    ) -> "QuantileDistribution":
        batch_shape = torch.Size(batch_shape)
        return QuantileDistribution(
            self.levels, self.values.expand(batch_shape + self.values.shape[-1:]), validate_args=False
        )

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
        fa, fb = self.knot_levels[idx - 1], self.knot_levels[idx]
        t = ((value - a) / (b - a)).clamp(0.0, 1.0)
        return fa + t * (fb - fa)

    def log_prob(self, value: Tensor) -> Tensor:
        knots, idx = self._segment(value)
        value = torch.as_tensor(value, dtype=knots.dtype).expand(knots.shape[:-1])
        a = torch.gather(knots, -1, (idx - 1).unsqueeze(-1)).squeeze(-1)
        b = torch.gather(knots, -1, idx.unsqueeze(-1)).squeeze(-1)
        dens = (self.knot_levels[idx] - self.knot_levels[idx - 1]) / (b - a)
        inside = (value >= knots[..., 0]) & (value <= knots[..., -1])
        return torch.where(inside, torch.log(dens), torch.full_like(dens, float("-inf")))

    def icdf(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(value, dtype=self.knots.dtype, device=self.knots.device)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        value = value.expand(shape)
        idx = torch.searchsorted(self.knot_levels, value.contiguous(), right=True)
        idx = idx.clamp(1, self.knot_levels.numel() - 1)
        knots = self.knots.expand(shape + self.knots.shape[-1:])
        a = torch.gather(knots, -1, (idx - 1).unsqueeze(-1)).squeeze(-1)
        b = torch.gather(knots, -1, idx.unsqueeze(-1)).squeeze(-1)
        fa, fb = self.knot_levels[idx - 1], self.knot_levels[idx]
        return a + (value - fa) / (fb - fa) * (b - a)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        u = torch.rand(shape, dtype=self.knots.dtype, device=self.knots.device)
        return self.icdf(u)
