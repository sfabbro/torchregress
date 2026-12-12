"""Measurement heads: how one label source reports the latent true label.

A measurement head gives ``log p_s(y_obs | y, context)`` for source ``s``,
evaluated at every latent node. Heads return ``[B, Q]`` log-densities summed
over the observed components of a row; components masked out add nothing.

Gauge
-----
If every source carries a free additive bias (or slope), the latent label is
only defined up to that common shift: the likelihood is exactly invariant to
``y -> y + c`` together with ``b_s -> b_s - c`` for all ``s``. At least one
source (an anchor: a reference survey, benchmark objects, a simulator) must
therefore have no free bias or slope. :class:`~torchregress.experimental.latent.LatentLabelNLL`
checks this; see ``is_anchored``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = [
    "MeasurementHead",
    "GaussianMeasurement",
    "StudentTMeasurement",
    "OutlierMixtureMeasurement",
    "ForwardModelMeasurement",
]

_LOG_2PI = math.log(2 * math.pi)


def _inv_softplus(x: float) -> float:
    return x + math.log(-math.expm1(-x))


class MeasurementHead(nn.Module):
    """Base class. Subclasses implement :meth:`log_prob`."""

    @property
    def is_anchored(self) -> bool:
        """True when the head has no free location or scale gauge freedom."""
        return True

    def log_prob(
        self,
        observed: Any,
        latent: Tensor,
        *,
        mask: Tensor,
        noise_std: Tensor | None = None,
        context: Tensor | None = None,
    ) -> Tensor:
        """``[B, Q]`` log-densities of ``observed`` (``[B, K]`` or a report) at ``latent``."""
        raise NotImplementedError


class _LocationScaleMeasurement(MeasurementHead):
    def __init__(
        self,
        dim: int,
        *,
        observed_dims: Sequence[int] | None = None,
        learn_bias: bool = True,
        learn_slope: bool = False,
        learn_scatter: bool = True,
        scatter_init: float = 0.1,
        bias_net: nn.Module | None = None,
        latent_net: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.observed_dims = list(range(dim)) if observed_dims is None else list(observed_dims)
        k = len(self.observed_dims)
        self.dim = dim
        self.bias = nn.Parameter(torch.zeros(k), requires_grad=learn_bias)
        self.log_slope = nn.Parameter(torch.zeros(k), requires_grad=learn_slope)
        raw = _inv_softplus(scatter_init) if scatter_init > 0 else -30.0
        self.raw_scatter = nn.Parameter(torch.full((k,), raw), requires_grad=learn_scatter)
        self.bias_net = bias_net
        self.latent_net = latent_net
        self._learn_bias, self._learn_slope = learn_bias, learn_slope

    @property
    def is_anchored(self) -> bool:
        return not (
            self._learn_bias
            or self._learn_slope
            or self.bias_net is not None
            or self.latent_net is not None
        )

    @property
    def scatter(self) -> Tensor:
        """Intrinsic extra scatter of the source, added in quadrature to ``noise_std``."""
        return F.softplus(self.raw_scatter)

    def _standardise(
        self, observed: Tensor, latent: Tensor, noise_std: Tensor | None, context: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        loc, tau2 = self.location_and_scatter(latent, context)  # [B,Q,K] each
        var = tau2
        if noise_std is not None:
            var = var + noise_std.square().unsqueeze(1)
        var = var.clamp_min(1e-24)
        obs = torch.nan_to_num(observed).unsqueeze(1)
        return (obs - loc) / var.sqrt(), 0.5 * var.log()

    def location_and_scatter(self, latent: Tensor, context: Tensor | None) -> tuple[Tensor, Tensor]:
        """Expected observation ``a y + b (+ b(c) + b(y))`` and extra variance, ``[B, Q, K]``."""
        y = latent[..., self.observed_dims]  # [B,Q,K]
        loc = self.log_slope.exp() * y + self.bias
        tau2 = self.scatter.square().expand_as(y)
        if self.bias_net is not None:
            if context is None:
                raise ValueError("bias_net needs context")
            loc = loc + self.bias_net(context).unsqueeze(1)
        if self.latent_net is not None:
            out = self.latent_net(y)
            k = y.shape[-1]
            loc = loc + out[..., :k]
            tau2 = tau2 * torch.exp(2 * out[..., k : 2 * k])
        return loc, tau2

    def _elementwise(self, z: Tensor, half_log_var: Tensor) -> Tensor:
        raise NotImplementedError

    def log_prob(self, observed, latent, *, mask, noise_std=None, context=None):
        if noise_std is not None:
            noise_std = torch.where(mask, noise_std, torch.ones_like(noise_std))
        z, half_log_var = self._standardise(observed, latent, noise_std, context)
        lp = self._elementwise(z, half_log_var)
        return torch.where(mask.unsqueeze(1), lp, torch.zeros_like(lp)).sum(-1)


class GaussianMeasurement(_LocationScaleMeasurement):
    r"""``y_obs = a * y + b (+ b(context)) + e``, ``e ~ N(0, noise_std**2 + tau**2)``.

    Args:
        dim: Latent label dimension ``D``.
        observed_dims: Latent components this source reports (default all); the
            observation then has ``K = len(observed_dims)`` columns.
        learn_bias / learn_slope: Free additive offset / log-slope per component.
            An anchor source sets both ``False``.
        learn_scatter: Learn an extra scatter ``tau`` beyond the reported errors.
        scatter_init: Initial ``tau``; ``0`` with ``learn_scatter=False`` trusts
            the reported errors exactly.
        bias_net: Optional module ``context [B, F] -> [B, K]`` for a
            context-dependent bias (for example, a colour- or S/N-dependent offset).
        latent_net: Optional module ``y [B, Q, K] -> [B, Q, 2K]`` giving a
            label-dependent bias (first ``K`` outputs) and log-multiplier of the
            extra scatter (last ``K``), for example scatter growing with redshift.
            It is identified only where an anchored source overlaps in ``y``.

    Masked components never enter the density, so ``nan`` observations and
    ``nan`` errors at masked components are allowed.
    """

    def _elementwise(self, z, half_log_var):
        return -0.5 * z.square() - half_log_var - 0.5 * _LOG_2PI


class StudentTMeasurement(_LocationScaleMeasurement):
    """Heavy-tailed version of :class:`GaussianMeasurement` with ``df`` degrees of freedom."""

    def __init__(self, dim: int, *, df: float = 4.0, learn_df: bool = False, **kwargs) -> None:
        super().__init__(dim, **kwargs)
        self.raw_df = nn.Parameter(torch.tensor(_inv_softplus(df)), requires_grad=learn_df)

    @property
    def df(self) -> Tensor:
        return F.softplus(self.raw_df) + 1e-3

    def _elementwise(self, z, half_log_var):
        nu = self.df
        return (
            torch.lgamma((nu + 1) / 2)
            - torch.lgamma(nu / 2)
            - 0.5 * torch.log(nu * math.pi)
            - (nu + 1) / 2 * torch.log1p(z.square() / nu)
            - half_log_var
        )


class OutlierMixtureMeasurement(MeasurementHead):
    r"""Catastrophic-failure mixture around a base head.

    .. math::

        p(y_\mathrm{obs} \mid y) = (1-\eta)\, p_\mathrm{base}(y_\mathrm{obs} \mid y)
            + \eta\, p_\mathrm{out}(y_\mathrm{obs})

    The whole observation vector of a row fails together (a wrong redshift, a
    failed pipeline fit), and a failure carries no information about ``y``.
    ``p_out`` is uniform on ``[low, high]`` per component when both are given,
    otherwise a broad Gaussian with learnable location and scale.

    Args:
        base: Head for good measurements.
        rate: Initial outlier fraction ``eta``.
        rate_net: Optional ``context [B, F] -> [B]`` (or ``[B, 1]``) logit of a
            context-dependent outlier rate (for example, falling with S/N).
        low, high: Bounds of a uniform outlier density.
        outlier_loc, outlier_scale: Initial broad-Gaussian outlier density.
    """

    def __init__(
        self,
        base: "_LocationScaleMeasurement",
        *,
        rate: float = 0.02,
        learn_rate: bool = True,
        rate_net: nn.Module | None = None,
        low: Sequence[float] | float | None = None,
        high: Sequence[float] | float | None = None,
        outlier_loc: float = 0.0,
        outlier_scale: float = 10.0,
    ) -> None:
        super().__init__()
        if not 0.0 < rate < 1.0:
            raise ValueError("rate must lie in (0, 1)")
        self.base = base
        self.rate_logit = nn.Parameter(
            torch.tensor(math.log(rate / (1 - rate))), requires_grad=learn_rate
        )
        self.rate_net = rate_net
        k = len(base.observed_dims)
        if (low is None) != (high is None):
            raise ValueError("give both low and high for a uniform outlier density, or neither")
        self.uniform = low is not None and high is not None
        if self.uniform:
            lo = torch.as_tensor(low, dtype=torch.float32).expand(k).clone()
            hi = torch.as_tensor(high, dtype=torch.float32).expand(k).clone()
            if bool((hi <= lo).any()):
                raise ValueError("high must exceed low")
            self.register_buffer("low", lo)
            self.register_buffer("high", hi)
        self.out_loc = nn.Parameter(
            torch.full((k,), float(outlier_loc)), requires_grad=not self.uniform
        )
        self.out_log_scale = nn.Parameter(
            torch.full((k,), math.log(outlier_scale)), requires_grad=not self.uniform
        )

    @property
    def is_anchored(self) -> bool:
        return self.base.is_anchored

    def _log_rate(self, batch: int, context: Tensor | None, like: Tensor) -> tuple[Tensor, Tensor]:
        logit = self.rate_logit.expand(batch).to(like)
        if self.rate_net is not None:
            if context is None:
                raise ValueError("rate_net needs context")
            logit = logit + self.rate_net(context).reshape(batch)
        return F.logsigmoid(logit), F.logsigmoid(-logit)

    def _outlier_log_prob(self, observed: Tensor, mask: Tensor) -> Tensor:
        obs = torch.nan_to_num(observed)
        if self.uniform:
            low, high = self.get_buffer("low"), self.get_buffer("high")
            outside = mask & ((obs < low) | (obs > high))
            if bool(outside.any()):
                raise ValueError(
                    "observations outside the uniform outlier range [low, high] cannot be "
                    "outliers; widen the range or use the Gaussian outlier density"
                )
            lp = -(high - low).log().expand_as(obs)
        else:
            z = (obs - self.out_loc) / self.out_log_scale.exp()
            lp = -0.5 * z.square() - self.out_log_scale - 0.5 * _LOG_2PI
        return torch.where(mask, lp, torch.zeros_like(lp)).sum(-1)  # [B]

    def components(
        self, observed, latent, *, mask, noise_std=None, context=None
    ) -> tuple[Tensor, Tensor]:
        """Return ``(log((1-eta) p_base), log(eta p_out))``, each ``[B, Q]``."""
        good = self.base.log_prob(observed, latent, mask=mask, noise_std=noise_std, context=context)
        log_eta, log_keep = self._log_rate(good.shape[0], context, good)
        point = observed.mean_value() if hasattr(observed, "mean_value") else observed
        bad = (log_eta + self._outlier_log_prob(point, mask)).unsqueeze(1).expand_as(good)
        return log_keep.unsqueeze(1) + good, bad

    def log_prob(self, observed, latent, *, mask, noise_std=None, context=None):
        good, bad = self.components(
            observed, latent, mask=mask, noise_std=noise_std, context=context
        )
        return torch.logaddexp(good, bad)


class ForwardModelMeasurement(MeasurementHead):
    r"""Treat a high-dimensional observation (a spectrum, an image) as a source.

    ``log p(x_obs | y) = log N(x_obs; m(y, context), noise_std**2 + tau**2)``,
    where ``m`` is a differentiable forward model ``(latent [N, D], context
    [N, F] | None) -> [N, P]``, typically an
    :class:`~torchregress.experimental.latent.OrthogonalResidualForward`. The forward model is
    evaluated at every latent node (``B * Q`` rows).

    With ``pass_noise`` (default: on for
    :class:`~torchregress.experimental.latent.OrthogonalResidualForward`), the per-row
    ``noise_std`` is passed as ``noise_std=`` to the forward model, so the
    residual is projected in the same metric the likelihood uses.

    !!! warning
        If the predictive ``p(y | x)`` was computed from the same ``x_obs``, its
        information is counted twice. Use this head with a predictive that
        depends on other covariates only, or with a population prior.
    """

    def __init__(
        self,
        forward_model: Callable[[Tensor, Tensor | None], Tensor],
        *,
        scatter_init: float = 0.0,
        learn_scatter: bool = False,
        out_dim: int | None = None,
        pass_noise: bool | None = None,
    ) -> None:
        super().__init__()
        self.forward_model = forward_model
        if pass_noise is None:
            pass_noise = hasattr(forward_model, "parallel_fraction")
        self.pass_noise = pass_noise
        k = 1 if out_dim is None else out_dim
        raw = _inv_softplus(scatter_init) if scatter_init > 0 else -30.0
        self.raw_scatter = nn.Parameter(torch.full((k,), raw), requires_grad=learn_scatter)

    def log_prob(self, observed, latent, *, mask, noise_std=None, context=None):
        b, q, d = latent.shape
        ctx = None if context is None else context.repeat_interleave(q, dim=0)
        if noise_std is not None:
            noise_std = torch.where(mask, noise_std, torch.ones_like(noise_std))
        flat = latent.reshape(b * q, d)
        if self.pass_noise and noise_std is not None:
            metric = noise_std.repeat_interleave(q, dim=0)
            pred = cast(Any, self.forward_model)(flat, ctx, noise_std=metric)
        else:
            pred = self.forward_model(flat, ctx)
        pred = pred.reshape(b, q, -1)
        var = F.softplus(self.raw_scatter).square().expand_as(observed)
        if noise_std is not None:
            var = var + noise_std.square()
        var = var.clamp_min(1e-24).unsqueeze(1)
        resid = torch.nan_to_num(observed).unsqueeze(1) - pred
        lp = -0.5 * resid.square() / var - 0.5 * var.log() - 0.5 * _LOG_2PI
        return torch.where(mask.unsqueeze(1), lp, torch.zeros_like(lp)).sum(-1)
