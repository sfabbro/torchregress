r"""Distribution measurements for latent-label models.

Two kinds of quantity, kept apart on purpose:

* **Proper scores of the labels a source gave** (noisy values or reported
  distributions): the predictive is pushed through that source's measurement
  head and scored against what the source reported (:func:`label_scores`:
  log score, PIT, CRPS). These are the numbers to compare models with,
  because a better predictive of the true label gives a better expected score
  for every source whose measurement head is right.
* **Descriptive comparisons of two distributions** (:func:`distribution_distances`:
  moment differences, Wasserstein-1/2, Hellinger, KL both ways, energy
  distance) and moments (:func:`node_moments`, :func:`mixture_moments`,
  :func:`stacked_moments`). Comparing a predictive with a *reported* density
  this way is descriptive only: the report contains the source's noise and
  prior, so a perfect predictive does not minimise these distances.
"""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor

from .likelihood import LatentLabelNLL
from .measurement import GaussianMeasurement, MeasurementHead, OutlierMixtureMeasurement
from .nodes import LatentNodes, gaussian_nodes
from .reports import ReportedDistribution, ReportedMeasurement

__all__ = [
    "mixture_moments",
    "node_moments",
    "stacked_moments",
    "gaussian_mixture_crps",
    "label_scores",
    "distribution_distances",
]

_SQRT_2PI = math.sqrt(2 * math.pi)


def _floor(t: Tensor) -> Tensor:
    """Clamp at the smallest normal number of ``t``'s dtype (1e-300 is 0 in float32)."""
    return t.clamp_min(torch.finfo(t.dtype).tiny)


def mixture_moments(weights: Tensor, means: Tensor, variances: Tensor) -> dict[str, Tensor]:
    """Mean, variance, skewness and excess kurtosis of Gaussian mixtures over the last axis.

    Point masses are components with zero variance. Weights are renormalised.
    Skewness and excess kurtosis are ``nan`` for a row with zero total variance
    (undefined for a point mass), in every dtype.
    """
    w = weights / _floor(weights.sum(-1, keepdim=True))
    m1 = (w * means).sum(-1)
    d = means - m1.unsqueeze(-1)
    v = variances
    c2 = (w * (d.square() + v)).sum(-1)
    c3 = (w * (d.pow(3) + 3 * d * v)).sum(-1)
    c4 = (w * (d.pow(4) + 6 * d.square() * v + 3 * v.square())).sum(-1)
    degenerate = c2 <= torch.finfo(c2.dtype).tiny
    safe = torch.where(degenerate, torch.ones_like(c2), c2)
    nan = torch.full_like(c2, math.nan)
    return {
        "mean": m1,
        "variance": c2,
        "skewness": torch.where(degenerate, nan, c3 / safe.pow(1.5)),
        "excess_kurtosis": torch.where(degenerate, nan, c4 / safe.square() - 3),
    }


def node_moments(nodes: LatentNodes) -> dict[str, Tensor]:
    """Per-row moments ``[B, D]`` of a predictive or posterior given as nodes."""
    w = torch.softmax(nodes.log_weights, dim=1).unsqueeze(-1).expand_as(nodes.values)
    values = nodes.values.transpose(1, 2)  # [B, D, Q]
    return mixture_moments(w.transpose(1, 2), values, torch.zeros_like(values))


def stacked_moments(
    source: LatentNodes | ReportedDistribution, row_weights: Tensor | None = None
) -> dict[str, Tensor]:
    """Moments of the population mixture ``(1/B) sum_i p_i`` (an ``n(y)``), per latent dimension.

    ``source`` is nodes (predictive or posterior) or reported distributions
    (unobserved rows are skipped). ``row_weights`` ``[B]`` reweights rows.
    """
    if isinstance(source, ReportedDistribution):
        rw = source.observed.to(source.weights.dtype)
        if row_weights is not None:
            rw = rw * row_weights
        w = (source.weights * rw.unsqueeze(-1)).reshape(1, -1)
        return {
            k: v[0]
            for k, v in mixture_moments(
                w, source.means.reshape(1, -1), source.stds.square().reshape(1, -1)
            ).items()
        }
    w = torch.softmax(source.log_weights, dim=1)
    if row_weights is not None:
        w = w * row_weights.unsqueeze(-1)
    b, q, d = source.values.shape
    flat_w = w.reshape(1, b * q).expand(d, -1)
    flat_v = source.values.reshape(b * q, d).T
    return mixture_moments(flat_w, flat_v, torch.zeros_like(flat_v))


def _abs_moment(mu: Tensor, var: Tensor) -> Tensor:
    """``E|X|`` for ``X ~ N(mu, var)``."""
    sd = _floor(var).sqrt()
    z = mu / sd
    return 2 * sd * torch.exp(-0.5 * z.square()) / _SQRT_2PI + mu * (2 * torch.special.ndtr(z) - 1)


def gaussian_mixture_crps(weights: Tensor, means: Tensor, stds: Tensor, y: Tensor) -> Tensor:
    """Closed-form CRPS of ``[B, K]`` Gaussian mixtures at ``y [B]`` (Grimit et al. 2006).

    ``CRPS = E|X - y| - E|X - X'| / 2``; cost ``O(K**2)`` per row.
    """
    w = weights / _floor(weights.sum(-1, keepdim=True))
    v = stds.square()
    term1 = (w * _abs_moment(y.unsqueeze(-1) - means, v)).sum(-1)
    pair = _abs_moment(means.unsqueeze(-1) - means.unsqueeze(-2), v.unsqueeze(-1) + v.unsqueeze(-2))
    term2 = (w.unsqueeze(-1) * w.unsqueeze(-2) * pair).sum((-1, -2))
    return term1 - 0.5 * term2


def label_scores(
    head: MeasurementHead,
    observed: Tensor | ReportedDistribution,
    *,
    nodes: LatentNodes | None = None,
    mean: Tensor | None = None,
    std: Tensor | None = None,
    noise_std: Tensor | None = None,
    context: Tensor | None = None,
    order: int = 16,
) -> dict[str, Tensor]:
    """Proper scores of one source's labels under the predictive pushed through its head.

    The predictive is given as ``nodes`` or as a Gaussian ``(mean, std)``
    (then adaptive nodes are built for this source). Returns per-row tensors
    (``nan`` where the source gave no label):

    * ``log_score``: ``-log int p(y|x) p_s(label | y) dy`` (any head; for a
      reported distribution, the marginal likelihood of the report);
    * ``pit``: CDF of the predicted label at the label;
    * ``crps``: CRPS of the predicted label;
    * ``z``: standardised residual of the label against the predicted label's
      mean and standard deviation.

    The log score uses adaptive nodes (focused on each label). PIT, CRPS and
    ``z`` integrate smooth functions of ``y``, for which focused nodes are the
    wrong rule, so they use the predicted label distribution directly: with a
    Gaussian ``(mean, std)`` and a head that is affine in ``y`` (no
    ``latent_net``) it is the exact Gaussian ``N(a m + b, a^2 s^2 + tau^2 +
    sigma^2)``; otherwise a 64-node Gauss-Hermite rule on the predictive, or
    the ``nodes`` you pass (pass broad nodes such as :func:`gaussian_nodes` or
    :func:`sample_nodes` then). They include the failure density for
    :class:`OutlierMixtureMeasurement` around a Gaussian base (CRPS ``nan``
    for a uniform failure density), and for a
    :class:`~torchregress.experimental.latent.ReportedMeasurement` score the report mean
    with the report's moment-matched width (a Gaussian approximation; the log
    score stays exact).
    """
    single = LatentLabelNLL({"s": head}, require_anchor=False, reduction="none")
    obs = {"s": observed}
    sig = None if noise_std is None else {"s": noise_std}
    base = head.base if isinstance(head, OutlierMixtureMeasurement) else head
    spread = None  # [B] extra predicted-label variance a^2 s^2 for the closed form
    if nodes is None:
        if mean is None or std is None:
            raise ValueError("pass nodes, or a Gaussian predictive mean and std")
        nodes = single.adaptive_nodes(mean, std, obs, noise_std=sig, context=context, order=order)
        m2, s2 = mean.reshape(mean.shape[0], -1), std.reshape(std.shape[0], -1)
        affine = isinstance(base, (GaussianMeasurement, ReportedMeasurement))
        if affine and getattr(base, "latent_net", None) is None:
            dims = base.observed_dims
            smooth = LatentNodes(m2.unsqueeze(1), torch.zeros_like(m2[:, :1]))
            spread = (base.log_slope.detach().exp().to(s2) * s2[:, dims]).square()[:, 0]
        else:
            smooth = gaussian_nodes(m2, s2, max(order, 64))
    else:
        smooth = nodes
    with torch.no_grad():
        log_score = -single.log_marginal(nodes, obs, noise_std=sig, context=context)
    log_w = torch.log_softmax(smooth.log_weights.detach(), dim=1)
    latent = smooth.values.detach()
    nan = torch.full_like(log_score, math.nan)
    if isinstance(base, ReportedMeasurement):
        rep = cast(ReportedDistribution, observed)
        label, var_r = base.gaussian_summary(rep.to(dtype=latent.dtype, device=latent.device))
        labelled = rep.observed
        label, var_r = label[:, 0], var_r[:, 0]
        loc, tau2 = base.location_and_scatter(latent, context)
        comp_mean, comp_var = loc[..., 0], tau2[..., 0] * 0 + var_r.unsqueeze(1)
        # gaussian_summary already includes tau^2
    elif isinstance(base, GaussianMeasurement):
        obs_t = observed if isinstance(observed, Tensor) else None
        assert obs_t is not None
        obs_t = obs_t.reshape(obs_t.shape[0], -1).to(latent)
        if obs_t.shape[-1] != 1:
            raise ValueError("label_scores PIT/CRPS need a scalar label per row")
        labelled = torch.isfinite(obs_t[:, 0])
        label = torch.nan_to_num(obs_t[:, 0])
        loc, tau2 = base.location_and_scatter(latent, context)
        comp_mean, comp_var = loc[..., 0], tau2[..., 0]
        if noise_std is not None:
            ns = torch.nan_to_num(noise_std.reshape(-1).to(latent), nan=1.0)
            comp_var = comp_var + ns.square().unsqueeze(1)
    else:
        return {"log_score": log_score, "pit": nan, "crps": nan, "z": nan}
    with torch.no_grad():
        comp_mean, comp_var = comp_mean.detach(), comp_var.detach()
        if spread is not None:
            comp_var = comp_var + spread.unsqueeze(1)
        w = log_w.exp()
        sd = _floor(comp_var).sqrt()
        cdf = (w * torch.special.ndtr((label.unsqueeze(1) - comp_mean) / sd)).sum(1)
        crps = gaussian_mixture_crps(w, comp_mean, sd, label)
        mom = mixture_moments(w, comp_mean, comp_var)
        if isinstance(head, OutlierMixtureMeasurement):
            # Per-row failure rate, including the context-dependent part of rate_net.
            eta = head._log_rate(label.shape[0], context, label)[0].exp().detach()
            if head.uniform:
                lo, hi = head.get_buffer("low")[0].to(label), head.get_buffer("high")[0].to(label)
                out_cdf = ((label - lo) / (hi - lo)).clamp(0, 1)
                crps = nan
                out_mean, out_var = (lo + hi) / 2, (hi - lo).square() / 12
            else:
                loc_o, sc_o = (
                    head.out_loc.detach()[0].to(label),
                    head.out_log_scale.detach()[0].exp().to(label),
                )
                out_cdf = torch.special.ndtr((label - loc_o) / sc_o)
                ws = torch.cat([(1 - eta.unsqueeze(1)) * w, eta.unsqueeze(1)], 1)
                crps = gaussian_mixture_crps(
                    ws,
                    torch.cat([comp_mean, loc_o.expand(w.shape[0], 1)], 1),
                    torch.cat([sd, sc_o.expand(w.shape[0], 1)], 1),
                    label,
                )
                out_mean, out_var = loc_o, sc_o.square()
            cdf = (1 - eta) * cdf + eta * out_cdf
            m_all = (1 - eta) * mom["mean"] + eta * out_mean
            v_all = (
                (1 - eta) * (mom["variance"] + mom["mean"].square())
                + eta * (out_var + out_mean**2)
                - m_all.square()
            )
            mom = {"mean": m_all, "variance": v_all}
        z = (label - mom["mean"]) / _floor(mom["variance"]).sqrt()
    keep = labelled.to(torch.bool)
    out = {"log_score": log_score, "pit": cdf, "crps": crps, "z": z}
    return {k: torch.where(keep, v, nan) for k, v in out.items()}


def _grid(p: ReportedDistribution, q: ReportedDistribution, size: int) -> Tensor:
    lo = torch.minimum(
        (p.means - 8 * p.stds).masked_fill(p.weights <= 0, math.inf).amin(-1),
        (q.means - 8 * q.stds).masked_fill(q.weights <= 0, math.inf).amin(-1),
    )
    hi = torch.maximum(
        (p.means + 8 * p.stds).masked_fill(p.weights <= 0, -math.inf).amax(-1),
        (q.means + 8 * q.stds).masked_fill(q.weights <= 0, -math.inf).amax(-1),
    )
    u = torch.linspace(0, 1, size, dtype=p.means.dtype, device=p.means.device)
    uniform = lo.unsqueeze(-1) + (hi - lo).unsqueeze(-1) * u
    t = torch.linspace(-6, 6, 25, dtype=p.means.dtype, device=p.means.device)
    local = [
        (r.means.unsqueeze(-1) + r.stds.unsqueeze(-1) * t).flatten(1) for r in (p, q)
    ]  # resolve narrow components
    return torch.cat([uniform, *local], -1).sort(-1).values


def distribution_distances(
    p: ReportedDistribution, q: ReportedDistribution, *, grid_size: int = 512
) -> dict[str, Tensor]:
    """Per-row descriptive distances between two sets of 1-D Gaussian mixtures.

    Returns ``[B]`` tensors: ``wasserstein1`` (``int |F_p - F_q|``),
    ``wasserstein2`` (from the quantile functions), ``hellinger``
    (``sqrt(1 - int sqrt(pq))``), ``kl_pq`` and ``kl_qp`` (floored at
    ``1e-300``), ``energy`` (closed form, ``2E|X-Y| - E|X-X'| - E|Y-Y'|``)
    and differences of mean, standard deviation, skewness and excess
    kurtosis (``p`` minus ``q``). Integrals use a per-row grid that adds
    25 points around every component, so narrow components are resolved.
    Use :func:`~torchregress.experimental.latent.report_from_gaussian` or
    :func:`~torchregress.experimental.latent.report_from_mixture` to wrap a predictive.
    """
    y = _grid(p, q, grid_size)
    dy = y[:, 1:] - y[:, :-1]

    def trap(f: Tensor) -> Tensor:
        return (0.5 * (f[:, 1:] + f[:, :-1]) * dy).sum(-1)

    lp, lq = p.log_prob(y), q.log_prob(y)
    fp, fq = lp.exp(), lq.exp()
    cp, cq = p.cdf(y), q.cdf(y)
    w1 = trap((cp - cq).abs())
    bc = trap((0.5 * (lp + lq)).exp()).clamp(max=1.0)
    hell = (1 - bc).clamp_min(0).sqrt()
    floor = math.log(1e-300)
    kl_pq = trap(fp * (lp - lq.clamp_min(floor)))
    kl_qp = trap(fq * (lq - lp.clamp_min(floor)))
    levels = (
        torch.linspace(0.0005, 0.9995, 2000, dtype=y.dtype, device=y.device)
        .expand(y.shape[0], -1)
        .contiguous()
    )

    def quantile(c: Tensor) -> Tensor:
        c = torch.cummax(c, -1).values
        idx = torch.searchsorted(c.contiguous(), levels).clamp(1, y.shape[-1] - 1)
        c0, c1 = c.gather(-1, idx - 1), c.gather(-1, idx)
        y0, y1 = y.gather(-1, idx - 1), y.gather(-1, idx)
        t = ((levels - c0) / _floor(c1 - c0)).clamp(0, 1)
        return y0 + t * (y1 - y0)

    w2 = (quantile(cp) - quantile(cq)).square().mean(-1).sqrt()

    def cross(a: ReportedDistribution, b: ReportedDistribution) -> Tensor:
        pair = _abs_moment(
            a.means.unsqueeze(-1) - b.means.unsqueeze(-2),
            a.stds.square().unsqueeze(-1) + b.stds.square().unsqueeze(-2),
        )
        return (a.weights.unsqueeze(-1) * b.weights.unsqueeze(-2) * pair).sum((-1, -2))

    energy = 2 * cross(p, q) - cross(p, p) - cross(q, q)
    mp = mixture_moments(p.weights, p.means, p.stds.square())
    mq = mixture_moments(q.weights, q.means, q.stds.square())
    out = {
        "wasserstein1": w1,
        "wasserstein2": w2,
        "hellinger": hell,
        "kl_pq": kl_pq,
        "kl_qp": kl_qp,
        "energy": energy,
        "mean_diff": mp["mean"] - mq["mean"],
        "std_diff": mp["variance"].sqrt() - mq["variance"].sqrt(),
        "skewness_diff": mp["skewness"] - mq["skewness"],
        "kurtosis_diff": mp["excess_kurtosis"] - mq["excess_kurtosis"],
    }
    both = p.observed & q.observed
    nan = torch.full_like(w1, math.nan)
    return {k: torch.where(both, v, nan) for k, v in out.items()}
