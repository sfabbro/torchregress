r"""Distributional labels: sources that report a distribution for ``y`` instead of a value.

A source may report, per object, a probability density for the label (a
photometric-redshift PDF on a grid, posterior samples from a fit, a few
quantiles, a Gaussian mixture). Every format is stored as a Gaussian mixture
(:class:`ReportedDistribution`), which keeps the likelihood closed-form.

If the reported density ``r_i(y)`` is a posterior computed under an *interim
prior* ``pi_s(y)``, its information about ``y`` is the likelihood
``r_i(y) / pi_s(y)``; using ``r_i`` directly counts the source's prior once per
object (Hogg, Myers & Bovy 2010; Malz & Hogg 2022). :class:`ReportedMeasurement`
divides by a Gaussian interim prior exactly, component by component, before
adding the source's calibration nuisances:

.. math::

    L_s(y) \propto \sum_k \omega_k\,
        \mathcal N\!\big(\mu_k;\; a\,y + b,\; \sigma_k^2 + \tau^2\big),

where ``(omega_k, mu_k, sigma_k)`` are the components after the division,
``b`` a bias, ``a`` a slope and ``tau`` an extra width (the reported densities
are too narrow). For a single component this is exactly
:class:`~torchregress.experimental.latent.GaussianMeasurement` with ``observed = mu`` and
``noise_std = sigma``.

This treats a reported distribution as *uncertainty about a scalar true
label*. When the target itself is a distribution (a distribution-valued
response), use distribution-on-distribution regression instead.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .measurement import _LocationScaleMeasurement

__all__ = [
    "ReportedDistribution",
    "ReportedMeasurement",
    "report_from_gaussian",
    "report_from_mixture",
    "report_from_samples",
    "report_from_grid",
    "report_from_quantiles",
]

_LOG_2PI = math.log(2 * math.pi)


def _device_of(args: tuple, kwargs: dict, default: torch.device) -> torch.device:
    """Device named by ``Tensor.to``-style arguments (positional or keyword), else ``default``."""
    if "device" in kwargs and kwargs["device"] is not None:
        return torch.device(kwargs["device"])
    for a in args:
        if isinstance(a, Tensor):
            return a.device
        if isinstance(a, (str, torch.device)):
            return torch.device(a)
    return default


def _floor(t: Tensor) -> Tensor:
    """Clamp at the smallest normal number of ``t``'s dtype (1e-300 is 0 in float32)."""
    return t.clamp_min(torch.finfo(t.dtype).tiny)


@dataclass(frozen=True)
class ReportedDistribution:
    """Per-row Gaussian mixtures: ``weights``, ``means``, ``stds`` ``[B, K]``; ``observed`` ``[B]``.

    Rows with ``observed == False`` carry no report (their mixture is ignored).
    Weights are normalised per observed row; zero-weight components are allowed.
    """

    weights: Tensor
    means: Tensor
    stds: Tensor
    observed: Tensor

    def __post_init__(self) -> None:
        if (
            not (self.weights.shape == self.means.shape == self.stds.shape)
            or self.weights.dim() != 2
        ):
            raise ValueError("weights, means and stds must share shape [B, K]")
        if self.observed.shape != self.weights.shape[:1]:
            raise ValueError("observed must have shape [B]")

    @property
    def shape(self) -> torch.Size:
        return self.weights.shape

    def __getitem__(self, index) -> ReportedDistribution:
        return ReportedDistribution(
            self.weights[index], self.means[index], self.stds[index], self.observed[index]
        )

    def to(self, *args, **kwargs) -> ReportedDistribution:
        return ReportedDistribution(
            self.weights.to(*args, **kwargs),
            self.means.to(*args, **kwargs),
            self.stds.to(*args, **kwargs),
            self.observed.to(device=_device_of(args, kwargs, self.observed.device)),
        )

    def mean_value(self) -> Tensor:
        """Mixture means ``[B, 1]`` (``nan`` where not observed)."""
        m = (self.weights * self.means).sum(-1)
        return torch.where(self.observed, m, torch.full_like(m, math.nan)).unsqueeze(-1)

    def variance(self) -> Tensor:
        """Mixture variances ``[B]``."""
        m = (self.weights * self.means).sum(-1, keepdim=True)
        return (self.weights * (self.stds.square() + (self.means - m).square())).sum(-1)

    def log_prob(self, y: Tensor) -> Tensor:
        """Mixture log-density at ``y [B, Q]``; returns ``[B, Q]``."""
        z = (y.unsqueeze(-1) - self.means.unsqueeze(1)) / self.stds.unsqueeze(1)
        comp = -0.5 * z.square() - self.stds.log().unsqueeze(1) - 0.5 * _LOG_2PI
        return torch.logsumexp(comp + _log(self.weights).unsqueeze(1), dim=-1)

    def modes(self, count: int = 2, *, prominence: float = 0.5) -> tuple[Tensor, Tensor, Tensor]:
        """Mass, mean and variance ``[B, count]`` of the ``count`` heaviest modes.

        Components are sorted by mean and the density is evaluated at each
        component mean and at the midpoints between neighbours. A local minimum
        of that sequence splits two modes when it is below ``prominence``
        times the highest density on both of its sides. Each mode's moments
        are those of the components whose means fall in it. Rows with fewer
        modes repeat their heaviest one (with zero mass).
        """
        return self._modes(count, prominence)[:3]

    def mode_assignment(self, count: int = 2, *, prominence: float = 0.5) -> Tensor:
        """Mode rank ``[B, K]`` of each component: ``0`` for the heaviest mode, ...,
        ``count - 1``, and ``count`` for components in lighter modes (see :meth:`modes`)."""
        return self._modes(count, prominence)[3]

    def _modes(self, count: int, prominence: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        order = self.means.argsort(dim=-1)
        mu, w, sd = (t.gather(-1, order) for t in (self.means, self.weights, self.stds))
        b, k = mu.shape
        if k == 1:
            return w, mu, sd.square(), torch.zeros_like(order)
        mids = 0.5 * (mu[:, 1:] + mu[:, :-1])
        cand = torch.stack([mu[:, :-1], mids], -1).reshape(b, -1)
        cand = torch.cat([cand, mu[:, -1:]], -1)  # [B, 2K-1]: mu_0, mid_0, mu_1, ...
        dens = ReportedDistribution(w, mu, sd, self.observed).log_prob(cand).exp()
        left = torch.cummax(dens, -1).values
        right = torch.cummax(dens.flip(-1), -1).values.flip(-1)
        pad = torch.full_like(dens[:, :1], math.inf)
        lower_than_left = dens <= torch.cat([pad, dens[:, :-1]], -1)
        lower_than_right = dens <= torch.cat([dens[:, 1:], pad], -1)
        split = (
            lower_than_left & lower_than_right & (dens < prominence * torch.minimum(left, right))
        )
        # basin of component k = number of splits strictly before its candidate index 2k
        n_before = torch.cumsum(split.to(torch.long), -1)
        n_before = torch.cat([torch.zeros_like(n_before[:, :1]), n_before[:, :-1]], -1)
        basin = n_before[:, 0::2]  # [B, K]
        mass = torch.zeros_like(w).scatter_add_(-1, basin, w)
        m1 = torch.zeros_like(w).scatter_add_(-1, basin, w * mu)
        m2 = torch.zeros_like(w).scatter_add_(-1, basin, w * (mu.square() + sd.square()))
        top = mass.topk(min(count, k), dim=-1)
        sel_mass = top.values
        safe = _floor(sel_mass)
        mean = m1.gather(-1, top.indices) / safe
        var = (m2.gather(-1, top.indices) / safe - mean.square()).clamp_min(1e-30)
        empty = sel_mass <= 0
        mean = torch.where(empty, mean[:, :1].expand_as(mean), mean)
        var = torch.where(empty, var[:, :1].expand_as(var), var)
        rank_of_basin = torch.full_like(order, min(count, k))
        rank_of_basin.scatter_(
            -1,
            top.indices,
            torch.arange(top.indices.shape[-1], device=order.device).expand_as(top.indices),
        )
        rank = rank_of_basin.gather(-1, basin)
        rank = torch.where(rank >= min(count, k), torch.full_like(rank, count), rank)
        assignment = torch.empty_like(order).scatter_(-1, order, rank)
        if count > k:
            extra = count - k
            sel_mass = torch.cat(
                [sel_mass, torch.zeros_like(sel_mass[:, :1]).expand(-1, extra)], -1
            )
            mean = torch.cat([mean, mean[:, :1].expand(-1, extra)], -1)
            var = torch.cat([var, var[:, :1].expand(-1, extra)], -1)
        return sel_mass, mean, var, assignment

    def pruned(self, tol: float = 1e-12) -> ReportedDistribution:
        """Drop the lightest components holding at most ``tol`` of each observed row's mass.

        Keeps the same number of components in every row (the most any
        observed row needs) and renormalises; the density changes by at most
        ``tol`` in total variation. Grid PDFs with long empty tails shrink a lot.
        """
        w, order = self.weights.sort(-1, descending=True)
        tail = w.flip(-1).cumsum(-1).flip(-1)  # mass from position j to the end
        need = ((tail > tol) & self.observed.unsqueeze(-1)).sum(-1)
        keep = max(int(need.max()) if need.numel() else 1, 1)
        idx = order[:, :keep]
        w = w[:, :keep]
        w = w / _floor(w.sum(-1, keepdim=True))
        return ReportedDistribution(
            w, self.means.gather(-1, idx), self.stds.gather(-1, idx), self.observed
        )

    def cdf(self, y: Tensor) -> Tensor:
        """Mixture CDF at ``y [B, Q]``; returns ``[B, Q]``."""
        z = (y.unsqueeze(-1) - self.means.unsqueeze(1)) / self.stds.unsqueeze(1)
        return (self.weights.unsqueeze(1) * torch.special.ndtr(z)).sum(-1)


_EMPTY = -1e30  # log-likelihood of a node whose report piece is empty


def _log(w: Tensor) -> Tensor:
    return torch.where(w > 0, _floor(w).log(), torch.full_like(w, -math.inf))


def _finish(
    weights: Tensor, means: Tensor, stds: Tensor, observed: Tensor | None
) -> ReportedDistribution:
    if observed is None:
        observed = (
            torch.isfinite(means).all(-1) & torch.isfinite(weights).all(-1) & (weights.sum(-1) > 0)
        )
    observed = observed.to(torch.bool)
    ok = observed.unsqueeze(-1)
    weights = torch.where(ok, torch.nan_to_num(weights).clamp_min(0), torch.ones_like(weights))
    weights = weights / _floor(weights.sum(-1, keepdim=True))
    means = torch.where(ok, torch.nan_to_num(means), torch.zeros_like(means))
    stds = torch.where(ok, torch.nan_to_num(stds, nan=1.0), torch.ones_like(stds)).clamp_min(1e-12)
    return ReportedDistribution(weights, means, stds, observed)


def report_from_gaussian(mean: Tensor, std: Tensor) -> ReportedDistribution:
    """One Gaussian per row (``nan`` mean = no report)."""
    return _finish(torch.ones_like(mean).unsqueeze(-1), mean.unsqueeze(-1), std.unsqueeze(-1), None)


def report_from_mixture(
    weights: Tensor, means: Tensor, stds: Tensor, observed: Tensor | None = None
) -> ReportedDistribution:
    """Gaussian mixtures given as ``[B, K]`` weights, means and standard deviations."""
    return _finish(weights, means, stds, observed)


def report_from_samples(
    samples: Tensor,
    bandwidth: Tensor | float | None = None,
    observed: Tensor | None = None,
    *,
    max_components: int = 128,
) -> ReportedDistribution:
    """Gaussian kernel density of ``[B, S]`` samples (``nan`` samples are dropped).

    The default bandwidth is Silverman's rule per row,
    ``0.9 min(sd, IQR / 1.34) S^(-1/5)``. Kernel smoothing widens each report
    by the bandwidth; a learned ``tau`` absorbs the rest. With more than
    ``max_components`` samples, sorted samples are pooled into equal-count
    blocks (block mean, block variance plus the bandwidth squared), which
    keeps every evaluation ``O(max_components)`` and preserves the mixture's
    mean and variance.
    """
    finite = torch.isfinite(samples)
    n = finite.sum(-1).clamp_min(1)
    if bandwidth is None:
        x = torch.where(finite, samples, torch.zeros_like(samples))
        mean = x.sum(-1, keepdim=True) / n.unsqueeze(-1)
        sd = (
            torch.where(finite, samples - mean, torch.zeros_like(samples)).square().sum(-1)
            / (n - 1).clamp_min(1)
        ).sqrt()
        q = torch.nanquantile(
            samples, torch.tensor([0.25, 0.75], dtype=samples.dtype, device=samples.device), dim=-1
        )
        iqr = torch.nan_to_num(q[1] - q[0]) / 1.34
        spread = torch.where(iqr > 0, torch.minimum(sd, iqr), sd)
        bandwidth = (0.9 * spread * n.to(samples.dtype).pow(-0.2)).clamp_min(1e-12)
    bw = torch.as_tensor(bandwidth, dtype=samples.dtype, device=samples.device)
    stds = bw.reshape(-1, 1).expand_as(samples) if bw.dim() else bw.expand_as(samples)
    weights = finite.to(samples.dtype)
    if observed is None:
        observed = finite.any(-1)
    values = torch.where(finite, samples, torch.zeros_like(samples))
    if samples.shape[-1] > max_components:
        # sort (non-finite last), pool into blocks of equal size
        key = torch.where(finite, samples, torch.full_like(samples, math.inf))
        order = key.argsort(-1)
        values, weights = values.gather(-1, order), weights.gather(-1, order)
        var_k = stds.gather(-1, order).square()
        s_count = samples.shape[-1]
        size = -(-s_count // max_components)
        pad = size * max_components - s_count
        if pad:
            values = F.pad(values, (0, pad))
            weights = F.pad(weights, (0, pad))
            var_k = F.pad(var_k, (0, pad), value=1.0)
        shape = (samples.shape[0], max_components, size)
        v, wt, vk = values.reshape(shape), weights.reshape(shape), var_k.reshape(shape)
        mass = wt.sum(-1)
        safe = _floor(mass)
        mean = (wt * v).sum(-1) / safe
        var = (wt * (vk + (v - mean.unsqueeze(-1)).square())).sum(-1) / safe
        return _finish(mass, mean, var.sqrt(), observed)
    return _finish(weights, values, stds, observed)


def report_from_grid(
    centres: Tensor,
    density: Tensor,
    observed: Tensor | None = None,
    *,
    smoothing: float = 0.7,
    prune: float | None = 1e-12,
) -> ReportedDistribution:
    """A density tabulated on bin ``centres [G]`` (``density [B, G]``, any normalisation).

    Each bin becomes a Gaussian of standard deviation ``smoothing * width`` at
    its centre, which adds ``(smoothing * width)**2`` to the variance. The
    mixture ripples with relative amplitude ``2 exp(-2 pi**2 smoothing**2)``:
    1.4 % at ``0.5``, 0.013 % at the default ``0.7``. Bins holding at most
    ``prune`` of a row's mass in total are dropped (see
    :meth:`ReportedDistribution.pruned`); every likelihood evaluation costs in
    proportion to the number of components kept.
    """
    if centres.dim() != 1 or density.shape[-1] != centres.shape[0]:
        raise ValueError("centres must be [G] and density [B, G]")
    width = torch.empty_like(centres)
    width[1:-1] = 0.5 * (centres[2:] - centres[:-2])
    width[0], width[-1] = centres[1] - centres[0], centres[-1] - centres[-2]
    weights = density * width
    b = density.shape[0]
    rep = _finish(weights, centres.expand(b, -1), (smoothing * width).expand(b, -1), observed)
    return rep if prune is None else rep.pruned(prune)


def report_from_quantiles(
    levels: Tensor, values: Tensor, observed: Tensor | None = None
) -> ReportedDistribution:
    """Quantile reports: ``values [B, L]`` at increasing ``levels [L]`` in ``(0, 1)``.

    The mass between consecutive quantiles becomes a Gaussian matching the mean
    and variance of a uniform on that interval; each tail mass becomes a
    Gaussian one interval-width beyond the outermost quantile. This is a
    coarse but monotone-consistent reconstruction (its CDF passes close to the
    reported quantiles).
    """
    if levels.dim() != 1 or values.shape[-1] != levels.shape[0] or levels.numel() < 2:
        raise ValueError("levels must be [L] with L >= 2 and values [B, L]")
    lv = levels.to(values)
    gaps = values[:, 1:] - values[:, :-1]
    if bool((gaps[torch.isfinite(gaps)] < 0).any()):
        raise ValueError("quantile values must be non-decreasing")
    gaps = gaps.clamp_min(1e-12)
    mid = 0.5 * (values[:, 1:] + values[:, :-1])
    inner_w = (lv[1:] - lv[:-1]).expand_as(mid)
    lo_w, hi_w = lv[0].expand(values.shape[0], 1), (1 - lv[-1]).expand(values.shape[0], 1)
    lo_m, hi_m = values[:, :1] - 0.5 * gaps[:, :1], values[:, -1:] + 0.5 * gaps[:, -1:]
    weights = torch.cat([lo_w, inner_w, hi_w], -1)
    means = torch.cat([lo_m, mid, hi_m], -1)
    stds = torch.cat([gaps[:, :1], gaps / math.sqrt(12), gaps[:, -1:]], -1)
    return _finish(weights, means, stds, observed)


def divide_gaussian_prior(
    report: ReportedDistribution, mean: float | Tensor, std: float | Tensor
) -> ReportedDistribution:
    """Exact ``report / N(mean, std**2)`` per component (needs every ``stds < std``).

    The product of Gaussians rule gives component precision
    ``1/s'^2 = 1/s^2 - 1/std^2`` and a reweighting by the ratio of normalisers.
    """
    m0 = torch.as_tensor(mean, dtype=report.means.dtype, device=report.means.device)
    v0 = torch.as_tensor(std, dtype=report.means.dtype, device=report.means.device).square()
    v = report.stds.square()
    if bool((report.observed.unsqueeze(-1) & (v >= v0)).any()):
        raise ValueError(
            "a reported component is at least as wide as the interim prior; "
            "it cannot be divided out"
        )
    # Unobserved rows carry placeholder components (often std 1) that may be wider than
    # the prior; give them a safe finite division so no NaN reaches a backward pass
    # through the masked log-probabilities.
    obs = report.observed.unsqueeze(-1)
    v = torch.where(obs, v, 0.5 * v0.expand_as(v))
    means = torch.where(obs, report.means, m0.expand_as(report.means))
    prec = 1 / v - 1 / v0
    v_new = 1 / prec
    m_new = v_new * (means / v - m0 / v0)
    # log of N(y;m,v)/N(y;m0,v0) / N(y;m_new,v_new), evaluated at y = m_new
    log_k = (
        -0.5 * (m_new - means).square() / v
        - 0.5 * v.log()
        + 0.5 * (m_new - m0).square() / v0
        + 0.5 * v0.log()
        + 0.5 * v_new.log()
    )
    log_w = _log(report.weights) + log_k
    log_w = torch.where(report.observed.unsqueeze(-1), log_w, torch.zeros_like(log_w))
    weights = torch.softmax(log_w, dim=-1)
    return ReportedDistribution(weights, m_new, v_new.sqrt(), report.observed)


class ReportedMeasurement(_LocationScaleMeasurement):
    """Measurement head for a source that reports a distribution for one latent component.

    Args:
        dim: Latent label dimension ``D``.
        observed_dim: The latent component the reports describe.
        interim_prior: ``(mean, std)`` of a Gaussian prior the reports were
            computed under (divided out exactly), or a callable
            ``log_prior(values [B, Q]) -> [B, Q]`` (divided out after the
            ``tau`` convolution, which is exact only for ``tau = 0``), or ``None``
            when the reports are likelihoods already.
        learn_bias / learn_slope / learn_scatter / scatter_init: As in
            :class:`~torchregress.experimental.latent.GaussianMeasurement`; ``tau`` widens
            every component (reports that are too narrow).

    Observations for this head are :class:`ReportedDistribution` objects; pass
    no ``noise_std`` for it.
    """

    def __init__(
        self,
        dim: int = 1,
        *,
        observed_dim: int = 0,
        interim_prior: tuple[float, float] | Callable[[Tensor], Tensor] | None = None,
        learn_bias: bool = True,
        learn_slope: bool = False,
        learn_scatter: bool = True,
        scatter_init: float = 0.05,
        bias_net=None,
        latent_net=None,
    ) -> None:
        super().__init__(
            dim,
            observed_dims=[observed_dim],
            learn_bias=learn_bias,
            learn_slope=learn_slope,
            learn_scatter=learn_scatter,
            scatter_init=scatter_init,
            bias_net=bias_net,
            latent_net=latent_net,
        )
        self.interim_prior = interim_prior

    def likelihood_components(self, report: ReportedDistribution) -> ReportedDistribution:
        """The report with a Gaussian interim prior divided out (unchanged otherwise)."""
        if isinstance(self.interim_prior, tuple):
            return divide_gaussian_prior(report, *self.interim_prior)
        return report

    def log_prob(
        self, observed, latent, *, mask, noise_std=None, context=None, component_mask=None
    ):
        """Log-likelihood ``[B, Q]`` of the reports; ``component_mask [B, Q, K]`` keeps only
        some components at each node (one piece of the report, see :meth:`pieces`)."""
        if not isinstance(observed, ReportedDistribution):
            raise TypeError("ReportedMeasurement expects a ReportedDistribution observation")
        if noise_std is not None:
            raise ValueError(
                "a reported distribution carries its own uncertainty; pass no noise_std"
            )
        rep = self.likelihood_components(observed)
        loc, tau2 = self.location_and_scatter(latent, context)  # [B,Q,1]
        var = rep.stds.square().unsqueeze(1) + tau2  # [B,Q,K]
        z2 = (rep.means.unsqueeze(1) - loc).square() / var
        comp = -0.5 * z2 - 0.5 * var.log() - 0.5 * _LOG_2PI + _log(rep.weights).unsqueeze(1)
        if component_mask is not None:
            # a finite floor keeps gradients finite when a node's piece is empty
            comp = torch.where(component_mask, comp, torch.full_like(comp, _EMPTY))
        lp = torch.logsumexp(comp, dim=-1)
        prior = self.interim_prior
        if prior is not None and not isinstance(prior, tuple):
            lp = lp - prior(loc[..., 0])
        rows = mask.any(-1).unsqueeze(1)
        return torch.where(rows, lp, torch.zeros_like(lp))

    def gaussian_summary(self, report: ReportedDistribution) -> tuple[Tensor, Tensor]:
        """Moment-matched ``(mean, variance)``, each ``[B, 1]``, of the likelihood."""
        rep = self.likelihood_components(report)
        mean = (rep.weights * rep.means).sum(-1, keepdim=True)
        var = (rep.weights * (rep.stds.square() + (rep.means - mean).square())).sum(
            -1, keepdim=True
        )
        return mean, var + self.scatter.square()

    def mode_components(
        self, report: ReportedDistribution, count: int
    ) -> list[tuple[Tensor, Tensor]]:
        """The ``count`` heaviest likelihood modes as ``(mean, variance)`` ``[B, 1]`` pairs."""
        rep = self.likelihood_components(report)
        _, mean, var = rep.modes(count)
        var = var + self.scatter.square()
        return [(mean[:, j : j + 1], var[:, j : j + 1]) for j in range(mean.shape[-1])]

    @torch.no_grad()
    def pieces(
        self, report: ReportedDistribution, count: int
    ) -> tuple[Tensor, list[tuple[int, tuple[Tensor, Tensor]]]]:
        """Split the likelihood into unimodal pieces for exact quadrature.

        Returns the piece of each component ``[B, K]`` (``0..count - 1`` for
        the heaviest modes, ``count`` for the rest) and each non-empty piece's
        moment-matched ``(mean, variance)`` ``[B, 1]`` in report units (with
        ``tau**2``) as ``(piece, (mean, variance))`` pairs. Pieces empty in every observed row are
        left out; in other rows an empty piece repeats piece ``0``. Since the
        likelihood is a sum over components, integrating each piece with its
        own nodes and adding is exact for any assignment.
        """
        rep = self.likelihood_components(report)
        assign = rep.mode_assignment(count)
        slots = count + 1
        w = rep.weights
        mass = torch.zeros(*w.shape[:-1], slots, dtype=w.dtype, device=w.device)
        m1, m2 = torch.zeros_like(mass), torch.zeros_like(mass)
        mass.scatter_add_(-1, assign, w)
        m1.scatter_add_(-1, assign, w * rep.means)
        m2.scatter_add_(-1, assign, w * (rep.means.square() + rep.stds.square()))
        safe = _floor(mass)
        mean = m1 / safe
        var = (m2 / safe - mean.square()).clamp_min(1e-30) + self.scatter.square().to(w)
        empty = mass <= 0
        mean = torch.where(empty, mean[:, :1].expand_as(mean), mean)
        var = torch.where(empty, var[:, :1].expand_as(var), var)
        used = (~empty & rep.observed.unsqueeze(-1)).any(0)
        used[0] = True
        out = {j: (mean[:, j : j + 1], var[:, j : j + 1]) for j in range(slots) if bool(used[j])}
        return assign, list(out.items())
