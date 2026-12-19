r"""Scores for probabilistic predictions.

Every function takes the prediction first and the truth second,
``score(pred, y_true, *, mask=None, weights=None, reduction="mean")``, where
``pred`` is a :class:`torch.distributions.Distribution`. Draws, quantile sets and
binned densities are distributions too: wrap them in
:class:`~torchregress.distributions.Empirical`,
:class:`~torchregress.distributions.QuantileDistribution` or
:class:`~torchregress.distributions.Histogram`.

``y_true`` has shape ``pred.batch_shape + pred.event_shape``. Scores that are
exact for a type use the exact form; a type without one needs ``n_samples`` and
is then scored on that many draws. Nothing falls back silently.

Masks (``True`` = scored) and weights follow the losses: ``"mean"`` divides the
weighted sum by the total effective weight, ``"none"`` returns the zero-filled
weighted scores. Every function returns a tensor.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.distributions import (
    Categorical,
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
)
from torchmetrics import Metric

from torchregress.distributions import Empirical, Histogram, QuantileDistribution
from torchregress.distributions.crps import crps as _crps
from torchregress.distributions.masking import match_target, observed_log_prob
from torchregress.distributions.pytree import _reference_tensor
from torchregress.metrics.utils import metric_state_tensor, reduce_scores, score_parts

__all__ = [
    "ContinuousRankedProbabilityScore",
    "DawidSebastianiScore",
    "EnergyScore",
    "NLLScore",
    "PinballScore",
    "VariogramScore",
    "conditional_density_estimation_loss",
    "crps",
    "dawid_sebastiani",
    "distribution_metrics_report",
    "energy_score",
    "ensemble_mixture",
    "hpd_coverage",
    "hpd_level",
    "kolmogorov_smirnov_uniform_statistic",
    "nll",
    "pinball",
    "pit",
    "variogram_score",
    "wasserstein2",
]

Pred = Distribution


def _dist(pred: Any, what: str) -> Distribution:
    if isinstance(pred, Distribution):
        return pred
    raise TypeError(
        f"{what} needs a torch.distributions.Distribution, got {type(pred).__name__}. "
        "Wrap draws in Empirical(samples), quantiles in QuantileDistribution(levels, "
        "values), a Gaussian head in Normal(mean, std)."
    )


def _target(dist: Distribution, y_true: Any) -> Tensor:
    y = torch.as_tensor(y_true)
    ref = dist.samples if isinstance(dist, Empirical) else _reference_tensor(dist)
    if not y.is_floating_point() or y.dtype != ref.dtype:
        y = y.to(ref.dtype)
    return match_target(dist, y.to(ref.device))


def _draws(dist: Distribution, n_samples: Optional[int], what: str) -> Tensor:
    """Draws ``[S, *batch, *event]`` of ``dist``: its own for Empirical, else sampled."""
    if isinstance(dist, Empirical):
        return dist.samples
    if n_samples is None:
        raise NotImplementedError(
            f"{what} of {type(dist).__name__} is estimated from draws; pass n_samples= "
            "or score an Empirical"
        )
    sample = dist.rsample if dist.has_rsample else dist.sample
    return sample(torch.Size([n_samples]))


def _event_rows(dist: Distribution, draws: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
    """Give draws and target a trailing event axis of length ``D`` (``1`` when univariate)."""
    if len(dist.event_shape) == 0:
        return draws.unsqueeze(-1), y.unsqueeze(-1)
    if len(dist.event_shape) != 1:
        raise ValueError("multivariate scores need event_shape [D]")
    return draws, y


# ---------------------------------------------------------------------------
# Log score
# ---------------------------------------------------------------------------


def nll(
    pred: Pred,
    y_true: Any,
    *,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Negative log score ``-log p(y)``.

    A partially masked row of a vector event is scored by the exact marginal of
    its observed entries (independent dimensions, Gaussians, Gaussian mixtures,
    :class:`~torchregress.distributions.StudentTMixture`), as in the losses.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import nll
        >>> nll(Normal(torch.zeros(3), torch.ones(3)), torch.zeros(3))
        tensor(0.9189)
    """
    dist = _dist(pred, "nll")
    y = _target(dist, y_true)
    row_weights = weights
    if mask is not None:
        mask = torch.as_tensor(mask, device=y.device).to(torch.bool)
        y = torch.where(mask, y, torch.zeros_like(y)) if mask.shape == y.shape else y
    log_prob, row_mask = observed_log_prob(dist, y, mask)
    if (
        weights is not None
        and mask is not None
        and row_mask is not None
        and len(dist.event_shape) == 1
        and torch.as_tensor(weights).shape == mask.shape
    ):
        w = torch.as_tensor(weights, device=y.device).to(log_prob.dtype)
        w = torch.where(mask, w, torch.zeros_like(w))
        row_weights = w.sum(-1) / mask.sum(-1).clamp_min(1).to(w.dtype)
    return reduce_scores(-log_prob, mask=row_mask, weights=row_weights, reduction=reduction)


def ensemble_mixture(
    means: Any,
    variances: Any,
    *,
    dim: int = 0,
    weights: Any = None,
) -> MixtureSameFamily:
    r"""Equal-weight (or ``weights``-weighted) Gaussian mixture of ensemble members.

    ``means`` and ``variances`` hold the members along ``dim``; the mixture has
    the remaining shape as its batch shape. Score it with :func:`nll`,
    :func:`crps` (closed form) or :func:`pit`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import ensemble_mixture, nll
        >>> means = torch.tensor([[0.0, 1.0], [0.2, 1.2]])  # [members, N]
        >>> mix = ensemble_mixture(means, torch.ones(2, 2))
        >>> mix.batch_shape
        torch.Size([2])
    """
    mu = torch.as_tensor(means)
    if not mu.is_floating_point():
        mu = mu.to(torch.get_default_dtype())
    var = torch.as_tensor(variances, dtype=mu.dtype, device=mu.device)
    mu, var = torch.broadcast_tensors(mu, var)
    mu, var = mu.movedim(dim, -1), var.movedim(dim, -1)
    if weights is None:
        logits = torch.zeros_like(mu)
    else:
        w = torch.as_tensor(weights, dtype=mu.dtype, device=mu.device)
        logits = torch.log(w).expand_as(mu)
    return MixtureSameFamily(
        Categorical(logits=logits, validate_args=False),
        Normal(mu, var.clamp_min(torch.finfo(mu.dtype).tiny).sqrt(), validate_args=False),
        validate_args=False,
    )


# ---------------------------------------------------------------------------
# CRPS, energy and variogram scores
# ---------------------------------------------------------------------------


def crps(
    pred: Pred,
    y_true: Any,
    *,
    n_samples: Optional[int] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Continuous ranked probability score of a univariate prediction.

    .. math:: \mathrm{CRPS}(F, y) = \int (F(t) - \mathbf 1\{y \le t\})^2\,dt
       = \mathbb E|X - y| - \tfrac12 \mathbb E|X - X'|.

    Exact for Normal, Laplace, Student-t (``df > 1``), Normal mixtures,
    :class:`~torchregress.distributions.Empirical` (fair estimator),
    :class:`~torchregress.distributions.QuantileDistribution` and
    :class:`~torchregress.distributions.Histogram` (piecewise-linear CDF), and any
    type registered with :func:`torchregress.distributions.register_crps`. Other
    types need ``n_samples`` (fair estimator on that many draws).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import crps
        >>> crps(Normal(torch.zeros(2), torch.ones(2)), torch.zeros(2))
        tensor(0.2337)
        >>> crps(Empirical(torch.tensor([[0.0], [1.0]])), torch.tensor([0.0]))
        tensor(0.)
    """
    dist = _dist(pred, "crps")
    if len(dist.event_shape) and not isinstance(dist, Independent):
        raise ValueError("crps is univariate; use energy_score for vector events")
    y = _target(dist, y_true)
    if mask is not None:
        y = torch.where(
            torch.as_tensor(mask, device=y.device).to(torch.bool), y, torch.zeros_like(y)
        )
    score = _crps(dist, y, n_samples)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def _energy(draws: Tensor, y: Tensor, beta: float) -> Tensor:
    """Fair energy score of draws ``[S, ..., D]`` at ``y [..., D]``."""
    s = draws.shape[0]
    norms = torch.linalg.vector_norm(draws - y, dim=-1)
    term1 = (norms if beta == 1.0 else norms.pow(beta)).mean(dim=0)
    if s < 2:
        return term1
    flat = draws.reshape(s, -1, draws.shape[-1]).transpose(0, 1)  # [B, S, D]
    # Direct differences: the matmul path of cdist cancels in float32 for offset data.
    pair = torch.cdist(flat, flat, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    if beta != 1.0:
        pair = pair.pow(beta)
    term2 = pair.sum(dim=(1, 2)) / (2.0 * s * (s - 1))
    return term1 - term2.reshape(term1.shape)


def energy_score(
    pred: Pred,
    y_true: Any,
    *,
    beta: float = 1.0,
    n_samples: Optional[int] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Energy score ``E||X - y||^beta - E||X - X'||^beta / 2`` (fair estimator).

    ``pred`` is an :class:`~torchregress.distributions.Empirical` (``event_dims=1``
    scores rows jointly; ``event_dims=0`` scores each entry, which is the CRPS at
    ``beta=1``) or any distribution with ``n_samples`` draws. ``beta`` lies in
    ``(0, 2)``. ``mask`` drops whole rows (shape ``batch_shape``).

    The vario score of Zamo & Naveau is ``-energy_score(Empirical(s), y, beta=rho)``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import energy_score
        >>> _ = torch.manual_seed(0)
        >>> y = torch.zeros(100, 2)
        >>> good = Empirical(torch.randn(500, 100, 2), event_dims=1)  # draws [S, N, D]
        >>> biased = Empirical(torch.randn(500, 100, 2) + 1.0, event_dims=1)
        >>> bool(energy_score(good, y) < energy_score(biased, y))
        True
    """
    if not 0.0 < beta < 2.0:
        raise ValueError(f"beta must lie in (0, 2), got {beta}")
    dist = _dist(pred, "energy_score")
    y = _target(dist, y_true)
    draws, y_rows = _event_rows(dist, _draws(dist, n_samples, "energy_score"), y)
    score = _energy(draws, y_rows, beta)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def _variogram_from_moments(dist: Distribution, y: Tensor, p: float) -> Optional[Tensor]:
    """Exact variogram score of a Gaussian for ``p`` in {1, 2}."""
    if p not in (1.0, 2.0):
        return None
    cov: Tensor
    if isinstance(dist, (MultivariateNormal, LowRankMultivariateNormal)):
        mean, cov = dist.mean, dist.covariance_matrix
    elif isinstance(dist, Independent) and isinstance(dist.base_dist, Normal):
        marg_var = dist.variance
        mean = dist.mean
        cov = torch.diag_embed(marg_var).to(device=marg_var.device, dtype=marg_var.dtype)
    else:
        return None
    dm = mean.unsqueeze(-1) - mean.unsqueeze(-2)
    var = torch.diagonal(cov, dim1=-2, dim2=-1)
    dv = (var.unsqueeze(-1) + var.unsqueeze(-2) - 2.0 * cov).clamp_min(0.0)
    if p == 2.0:
        expected = dm.square() + dv
    else:
        sd = dv.sqrt().clamp_min(torch.finfo(dv.dtype).tiny)
        z = dm / sd
        expected = dm * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * sd * torch.exp(
            -0.5 * z * z
        ) / math.sqrt(2.0 * math.pi)
    observed = (y.unsqueeze(-1) - y.unsqueeze(-2)).abs().pow(p)
    gap = (observed - expected).square()
    return torch.triu(gap, diagonal=1).sum(dim=(-1, -2))


def variogram_score(
    pred: Pred,
    y_true: Any,
    *,
    p: float = 0.5,
    n_samples: Optional[int] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Variogram score of order ``p`` (Scheuerer & Hamill, 2015).

    .. math:: \mathrm{VS}_p(F, y) = \sum_{i<j} \big(|y_i - y_j|^p - \mathbb E_F|X_i - X_j|^p\big)^2

    It sees the dependence between the targets, which the energy score barely
    does. ``pred`` has event shape ``[D]``. Exact for
    :class:`~torchregress.distributions.Empirical` (``event_dims=1``) and, for
    ``p`` = 1 or 2, for Gaussians (``MultivariateNormal``,
    ``LowRankMultivariateNormal``, ``Independent(Normal)``); otherwise it needs
    ``n_samples``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import variogram_score
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(300, 2)
        >>> y = torch.stack([z[:, 0], 0.9 * z[:, 0] + 0.44 * z[:, 1]], -1)  # correlated targets
        >>> e = torch.randn(500, 300, 2)
        >>> right = torch.stack([e[..., 0], 0.9 * e[..., 0] + 0.44 * e[..., 1]], -1)
        >>> independent = torch.randn(500, 300, 2)  # right marginals, no dependence
        >>> vs = lambda s: variogram_score(Empirical(s, event_dims=1), y)
        >>> bool(vs(right) < vs(independent))
        True
    """
    dist = _dist(pred, "variogram_score")
    if len(dist.event_shape) != 1:
        raise ValueError("variogram_score needs a vector event (event_shape [D])")
    y = _target(dist, y_true)
    score = None if isinstance(dist, Empirical) else _variogram_from_moments(dist, y, p)
    if score is None:
        draws = _draws(dist, n_samples, "variogram_score")
        expected = (draws.unsqueeze(-1) - draws.unsqueeze(-2)).abs().pow(p).mean(dim=0)
        observed = (y.unsqueeze(-1) - y.unsqueeze(-2)).abs().pow(p)
        score = torch.triu((observed - expected).square(), diagonal=1).sum(dim=(-1, -2))
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


# ---------------------------------------------------------------------------
# Moment, quantile and density scores
# ---------------------------------------------------------------------------


def dawid_sebastiani(
    pred: Pred,
    y_true: Any,
    *,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Dawid-Sebastiani score from the predictive mean and (co)variance.

    Univariate: :math:`(y - \mu)^2 / \sigma^2 + \log \sigma^2`. Vector events
    (``MultivariateNormal``, ``Empirical`` with ``event_dims=1``, ...):
    :math:`\log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu)`.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import dawid_sebastiani
        >>> dawid_sebastiani(Normal(torch.zeros(2), torch.ones(2)), torch.ones(2))
        tensor(1.)
    """
    dist = _dist(pred, "dawid_sebastiani")
    y = _target(dist, y_true)
    if len(dist.event_shape) == 0:
        var = dist.variance
        score = (y - dist.mean).square() / var + torch.log(var)
    else:
        cov = dist.covariance_matrix
        chol = torch.linalg.cholesky(cov)
        r = torch.linalg.solve_triangular(chol, (y - dist.mean).unsqueeze(-1), upper=False)
        logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        score = logdet + r.squeeze(-1).square().sum(-1)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def pinball(
    pred: Pred,
    y_true: Any,
    *,
    levels: Optional[Union[Sequence[float], Tensor]] = None,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Mean pinball (quantile) loss over ``levels``.

    For a :class:`~torchregress.distributions.QuantileDistribution` the levels
    default to its own; any other type needs ``levels`` and an ``icdf``. The
    score per entry is the average over levels of
    :math:`\max(\tau (y - q_\tau), (\tau - 1)(y - q_\tau))`.

    Example:
        >>> import torch
        >>> from torchregress.distributions import QuantileDistribution
        >>> from torchregress.metrics import pinball
        >>> q = QuantileDistribution([0.1, 0.5, 0.9], torch.tensor([[-1.0, 0.0, 1.0]]))
        >>> pinball(q, torch.tensor([0.0]))
        tensor(0.0667)
    """
    dist = _dist(pred, "pinball")
    y = _target(dist, y_true)
    if levels is None:
        if not isinstance(dist, QuantileDistribution):
            raise ValueError("pinball needs levels= unless pred is a QuantileDistribution")
        tau, q = dist.levels, dist.values
    else:
        tau = torch.as_tensor(levels, dtype=y.dtype, device=y.device).reshape(-1)
        q = torch.stack([dist.icdf(torch.full_like(y, float(t))) for t in tau], dim=-1)
    diff = y.unsqueeze(-1) - q
    score = torch.maximum(tau * diff, (tau - 1.0) * diff).mean(dim=-1)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def conditional_density_estimation_loss(
    pred: Pred,
    y_true: Any,
    *,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> Tensor:
    r"""CDE loss :math:`\int \hat f(t)^2\,dt - 2 \hat f(y)` of a
    :class:`~torchregress.distributions.Histogram` (exact for its piecewise-constant
    density; Izbicki & Lee 2017).

    Examples:
        >>> import torch
        >>> from torchregress.distributions import Histogram
        >>> from torchregress.metrics import conditional_density_estimation_loss
        >>> pred = Histogram(torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[0.5, 0.5]]))
        >>> conditional_density_estimation_loss(pred, torch.tensor([0.5]))  # 0.5 - 2 * 0.5
        tensor(-0.5000)
    """
    dist = _dist(pred, "conditional_density_estimation_loss")
    if not isinstance(dist, Histogram):
        raise TypeError("conditional_density_estimation_loss needs a Histogram")
    y = _target(dist, y_true)
    integral = (dist.probs.square() / dist.widths).sum(-1)
    score = integral - 2.0 * dist.log_prob(y).exp()
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


# ---------------------------------------------------------------------------
# Calibration: PIT and highest-density levels
# ---------------------------------------------------------------------------


_PIT_TAIL_SEED = 0


def pit(pred: Pred, y_true: Any, *, generator: Optional[torch.Generator] = None) -> Tensor:
    r"""Probability integral transform :math:`F(y)`, unreduced (shape ``batch_shape``).

    For a calibrated prediction the values are uniform on ``[0, 1]``. A
    :class:`~torchregress.distributions.QuantileDistribution` says nothing about
    its tails, so a target below the lowest quantile :math:`q_1` gets
    :math:`U \tau_1` and one above the highest gets
    :math:`\tau_K + U (1 - \tau_K)`, with :math:`U \sim \mathrm{Uniform}(0, 1)`
    drawn from ``generator`` (default: a fixed seed). That randomised PIT is
    exactly uniform for a calibrated forecast, where the CDF of the linear tails
    would pile targets on 0 and 1.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import pit
        >>> pit(Normal(torch.zeros(2), torch.ones(2)), torch.tensor([0.0, 1.0]))
        tensor([0.5000, 0.8413])
    """
    dist = _dist(pred, "pit")
    if len(dist.event_shape):
        raise ValueError("pit is univariate; use hpd_level for vector events")
    y = _target(dist, y_true)
    value = dist.cdf(y).clamp(0.0, 1.0)
    if isinstance(dist, QuantileDistribution):
        if generator is None:
            generator = torch.Generator().manual_seed(_PIT_TAIL_SEED)
        u = torch.rand(value.shape, generator=generator, dtype=value.dtype).to(value.device)
        lo, hi = dist.values[..., 0], dist.values[..., -1]
        tau_lo, tau_hi = dist.levels[..., 0], dist.levels[..., -1]
        value = torch.where(y < lo, u * tau_lo, value)
        value = torch.where(y > hi, tau_hi + u * (1.0 - tau_hi), value)
    return value


def kolmogorov_smirnov_uniform_statistic(pit_values: Any) -> Tensor:
    """Kolmogorov-Smirnov distance of PIT values from Uniform(0, 1).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import kolmogorov_smirnov_uniform_statistic
        >>> kolmogorov_smirnov_uniform_statistic(torch.tensor([0.1, 0.4, 0.6, 0.9]))
        tensor(0.1500)
    """
    values = torch.as_tensor(pit_values).flatten()
    if values.numel() == 0:
        raise ValueError("pit_values must contain at least one value")
    if not values.is_floating_point():
        values = values.to(torch.get_default_dtype())
    values = torch.sort(values.clamp(0.0, 1.0))[0]
    n = values.numel()
    ranks = torch.arange(1, n + 1, device=values.device, dtype=values.dtype)
    return torch.maximum(torch.max(ranks / n - values), torch.max(values - (ranks - 1) / n))


def _rank_level(log_prob_target: Tensor, log_prob_draws: Tensor) -> Tensor:
    """Fraction of draws denser than the target (ties count half); draws on axis 0."""
    if not (torch.isfinite(log_prob_target).all() and torch.isfinite(log_prob_draws).all()):
        raise ValueError("log-densities must be finite")
    ref = log_prob_target.unsqueeze(0).to(log_prob_draws.dtype)
    above = (log_prob_draws > ref).to(log_prob_draws.dtype).mean(dim=0)
    ties = (log_prob_draws == ref).to(log_prob_draws.dtype).mean(dim=0)
    return above + 0.5 * ties


def _exact_hpd_level(dist: Distribution, y: Tensor) -> Optional[Tensor]:
    if isinstance(dist, Histogram):
        dens = dist.density
        d_y = dist.log_prob(y).exp().unsqueeze(-1)
        probs = dist.probs.expand(d_y.shape[:-1] + dist.probs.shape[-1:])
        dens = dens.expand_as(probs)
        level = (probs * (dens > d_y)).sum(-1) + 0.5 * (probs * (dens == d_y)).sum(-1)
        return level.clamp(0.0, 1.0)
    if type(dist) is Normal:
        z = (y - dist.loc) / dist.scale
        return torch.special.erf(z.abs() / math.sqrt(2.0))
    gauss = isinstance(dist, (MultivariateNormal, LowRankMultivariateNormal)) or (
        isinstance(dist, Independent)
        and type(dist.base_dist) is Normal
        and dist.reinterpreted_batch_ndims == 1
    )
    if gauss:
        if isinstance(dist, Independent):
            m2 = ((y - dist.mean) / dist.stddev).square().sum(-1)
        else:
            chol = torch.linalg.cholesky(dist.covariance_matrix)
            r = torch.linalg.solve_triangular(chol, (y - dist.mean).unsqueeze(-1), upper=False)
            m2 = r.squeeze(-1).square().sum(-1)
        d = dist.event_shape[-1]
        return torch.special.gammainc(torch.full_like(m2, d / 2.0), m2 / 2.0)
    return None


def hpd_level(pred: Pred, y_true: Any, *, n_samples: Optional[int] = None) -> Tensor:
    r"""Mass of the smallest highest-density region that contains ``y``.

    Uniform on ``[0, 1]`` for a calibrated prediction, in any dimension:
    over-confident predictions pile up near 1, under-confident ones near 0.
    Exact for :class:`~torchregress.distributions.Histogram`, ``Normal``,
    ``MultivariateNormal``, ``LowRankMultivariateNormal`` and
    ``Independent(Normal)`` (chi-square of the Mahalanobis distance). Other types
    need ``n_samples``: the level is then the fraction of draws with a higher
    density than ``y`` (ties count half), which needs ``log_prob``.

    Returns the unreduced levels, shape ``batch_shape``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.metrics import hpd_level
        >>> dist = MultivariateNormal(torch.zeros(3, 2), torch.eye(2))
        >>> y = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        >>> hpd_level(dist, y)  # 1 - exp(-|y|^2 / 2)
        tensor([0.0000, 0.6321, 0.9817])
    """
    dist = _dist(pred, "hpd_level")
    y = _target(dist, y_true)
    level = _exact_hpd_level(dist, y)
    if level is not None:
        return level
    if isinstance(dist, Empirical):
        raise NotImplementedError("hpd_level needs a density; Empirical draws have none")
    if n_samples is None:
        raise NotImplementedError(f"no exact HPD level for {type(dist).__name__}; pass n_samples=")
    with torch.no_grad():
        draws = dist.sample(torch.Size([n_samples]))
        return _rank_level(dist.log_prob(y), dist.log_prob(draws))


def hpd_coverage(
    pred: Pred,
    y_true: Any,
    *,
    credibility: Union[float, Sequence[float], Tensor] = (0.5, 0.68, 0.9, 0.95),
    n_samples: Optional[int] = None,
    mask: Any = None,
    weights: Any = None,
) -> Tensor:
    r"""Empirical coverage of the highest-density regions of mass ``credibility``.

    ``credibility`` is the nominal mass (``0.9`` is a 90% region), not a
    miscoverage rate. Returns one coverage per level, shape ``[L]``.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import hpd_coverage
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(5000)
        >>> hpd_coverage(Normal(torch.zeros(5000), torch.ones(5000)), y, credibility=[0.5, 0.9])
        tensor([0.5064, 0.9026])
    """
    level = hpd_level(pred, y_true, n_samples=n_samples).detach()
    nominal = torch.as_tensor(credibility, dtype=level.dtype, device=level.device).reshape(-1)
    if bool(((nominal < 0) | (nominal > 1)).any()):
        raise ValueError("credibility levels must lie in [0, 1]")
    inside = (level.unsqueeze(-1) <= nominal).to(level.dtype)  # [..., L]
    return torch.stack(
        [reduce_scores(inside[..., i], mask=mask, weights=weights) for i in range(nominal.numel())]
    )


# ---------------------------------------------------------------------------
# Distances between distributions
# ---------------------------------------------------------------------------


def _gaussian_moments(d: Distribution) -> Tuple[Tensor, Tensor, bool]:
    """Mean, (co)variance and whether the event is a vector."""
    if isinstance(d, Normal):
        return d.mean, d.variance, False
    if isinstance(d, Independent) and isinstance(d.base_dist, Normal):
        var = d.variance
        return d.mean, torch.diag_embed(var).to(device=var.device, dtype=var.dtype), True
    if isinstance(d, (MultivariateNormal, LowRankMultivariateNormal)):
        return d.mean, d.covariance_matrix, True
    raise TypeError(f"wasserstein2 needs Gaussians, got {type(d).__name__}")


def _psd_sqrt(m: Tensor) -> Tensor:
    ev, vec = torch.linalg.eigh(m)
    return (vec * ev.clamp_min(0.0).sqrt().unsqueeze(-2)) @ vec.transpose(-1, -2)


def wasserstein2(p: Pred, q: Pred, *, reduction: str = "mean") -> Tensor:
    r"""Exact 2-Wasserstein distance between two Gaussians.

    ``Normal`` pairs are compared entry by entry,
    :math:`\sqrt{(m_1 - m_2)^2 + (\sigma_1 - \sigma_2)^2}`; vector events
    (``MultivariateNormal``, ``LowRankMultivariateNormal``, ``Independent(Normal)``)
    row by row with the Bures term. A point target ``y`` is
    ``Normal(y, torch.zeros_like(y), validate_args=False)``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import wasserstein2
        >>> p = Normal(torch.zeros(1), torch.ones(1))
        >>> wasserstein2(p, Normal(torch.ones(1), torch.ones(1)))
        tensor(1.)
    """
    m1, c1, vec1 = _gaussian_moments(_dist(p, "wasserstein2"))
    m2, c2, vec2 = _gaussian_moments(_dist(q, "wasserstein2"))
    if vec1 != vec2:
        raise ValueError("wasserstein2 compares two univariate or two vector Gaussians")
    if not vec1:
        dist = torch.sqrt((m1 - m2).square() + (c1.sqrt() - c2.sqrt()).square())
    else:
        r1 = _psd_sqrt(c1)
        cross = torch.linalg.eigvalsh(r1 @ c2 @ r1).clamp_min(0.0).sqrt().sum(-1)
        tr = torch.diagonal(c1 + c2, dim1=-2, dim2=-1).sum(-1)
        w2 = (m1 - m2).square().sum(-1) + tr - 2.0 * cross
        dist = w2.clamp_min(0.0).sqrt()
    return reduce_scores(dist, reduction=reduction)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def distribution_metrics_report(
    pred: Pred,
    y_true: Any,
    *,
    n_samples: Optional[int] = None,
    alpha: float = 0.1,
) -> Dict[str, float]:
    """Summary scores of a probabilistic prediction, as JSON-ready floats.

    Includes every score that ``pred`` supports without extra arguments (or with
    ``n_samples`` draws): ``nll``, ``crps``, ``energy_score`` (vector events),
    ``pit_ks``, ``coverage`` and ``interval_width`` of the central ``1 - alpha``
    interval, and ``hpd_ks``.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import distribution_metrics_report
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(500)
        >>> report = distribution_metrics_report(Normal(torch.zeros(500), torch.ones(500)), y)
        >>> sorted(report)
        ['coverage', 'crps', 'hpd_ks', 'interval_width', 'nll', 'pit_ks']
    """
    from torchregress.metrics.interval import coverage, interval_width

    dist = _dist(pred, "distribution_metrics_report")
    out: Dict[str, float] = {}

    def _try(name: str, fn: Any) -> None:
        try:
            out[name] = float(fn())
        except (NotImplementedError, TypeError, ValueError):
            pass

    with torch.no_grad():
        _try("nll", lambda: nll(dist, y_true))
        if len(dist.event_shape) == 0:
            _try("crps", lambda: crps(dist, y_true, n_samples=n_samples))
            _try("pit_ks", lambda: kolmogorov_smirnov_uniform_statistic(pit(dist, y_true)))
            _try("coverage", lambda: coverage(dist, y_true, alpha=alpha))
            _try("interval_width", lambda: interval_width(dist, alpha=alpha))
        else:
            _try("energy_score", lambda: energy_score(dist, y_true, n_samples=n_samples))
        _try(
            "hpd_ks",
            lambda: kolmogorov_smirnov_uniform_statistic(
                hpd_level(dist, y_true, n_samples=n_samples)
            ),
        )
    return out


# ---------------------------------------------------------------------------
# torchmetrics classes
# ---------------------------------------------------------------------------


class _ScoreMetric(Metric):
    """Accumulates a weighted mean of a score over batches: ``update(pred, y_true)``.

    ``proper`` says whether the score is a proper scoring rule, as for losses
    (:class:`torchregress.losses.BaseLoss`); ``None`` for summaries that do not score
    a prediction against the target (coverage, width).
    """

    proper: Optional[bool] = None
    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.add_state("score_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("weight_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        raise NotImplementedError

    def update(self, pred: Any, y_true: Any, mask: Any = None, weights: Any = None) -> None:
        """Add the scores of one batch."""
        with torch.no_grad():
            scored, eff = score_parts(self._score(pred, y_true), mask, weights)
        state = metric_state_tensor(self.score_sum)
        state.add_(scored.sum().to(state))
        metric_state_tensor(self.weight_sum).add_(eff.sum().to(state))

    def compute(self) -> Tensor:
        """Weighted mean score."""
        return metric_state_tensor(self.score_sum) / metric_state_tensor(self.weight_sum)


class NLLScore(_ScoreMetric):
    """Mean negative log score, :func:`nll`.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import NLLScore
        >>> metric = NLLScore()
        >>> for _ in range(2):
        ...     metric.update(Normal(torch.zeros(4), torch.ones(4)), torch.zeros(4))
        ...
        >>> round(float(metric.compute()), 4)  # 0.5 * log(2 pi)
        0.9189
    """

    proper = True

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return nll(pred, y_true, reduction="none")


class ContinuousRankedProbabilityScore(_ScoreMetric):
    """Mean CRPS, :func:`crps`.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import ContinuousRankedProbabilityScore
        >>> metric = ContinuousRankedProbabilityScore()
        >>> metric.update(Normal(torch.zeros(2), torch.ones(2)), torch.zeros(2))
        >>> metric.compute()
        tensor(0.2337)
    """

    proper = True

    def __init__(self, n_samples: Optional[int] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n_samples = n_samples

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return crps(pred, y_true, n_samples=self.n_samples, reduction="none")


class EnergyScore(_ScoreMetric):
    """Mean energy score, :func:`energy_score`.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import EnergyScore
        >>> _ = torch.manual_seed(0)
        >>> metric = EnergyScore()
        >>> metric.update(Empirical(torch.randn(200, 50, 3), event_dims=1), torch.zeros(50, 3))
        >>> metric.compute().shape
        torch.Size([])
    """

    proper = True

    def __init__(self, beta: float = 1.0, n_samples: Optional[int] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.beta = beta
        self.n_samples = n_samples

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return energy_score(
            pred, y_true, beta=self.beta, n_samples=self.n_samples, reduction="none"
        )


class VariogramScore(_ScoreMetric):
    """Mean variogram score, :func:`variogram_score`.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import VariogramScore
        >>> _ = torch.manual_seed(0)
        >>> metric = VariogramScore()
        >>> metric.update(Empirical(torch.randn(200, 8, 3), event_dims=1), torch.zeros(8, 3))
        >>> metric.compute().shape
        torch.Size([])
    """

    proper = True  # proper, not strictly

    def __init__(self, p: float = 0.5, n_samples: Optional[int] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.p = p
        self.n_samples = n_samples

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return variogram_score(pred, y_true, p=self.p, n_samples=self.n_samples, reduction="none")


class DawidSebastianiScore(_ScoreMetric):
    """Mean Dawid-Sebastiani score, :func:`dawid_sebastiani`.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import DawidSebastianiScore
        >>> metric = DawidSebastianiScore()
        >>> metric.update(Normal(torch.zeros(4), torch.ones(4)), torch.zeros(4))
        >>> metric.compute()
        tensor(0.)
    """

    proper = True  # proper, not strictly: it sees the first two moments

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return dawid_sebastiani(pred, y_true, reduction="none")


class PinballScore(_ScoreMetric):
    """Mean pinball loss, :func:`pinball`.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import QuantileDistribution
        >>> from torchregress.metrics import PinballScore
        >>> pred = QuantileDistribution([0.1, 0.5, 0.9], torch.tensor([[-1.0, 0.0, 1.0]]))
        >>> metric = PinballScore()
        >>> metric.update(pred, torch.tensor([0.0]))
        >>> metric.compute().shape
        torch.Size([])
    """

    proper = True

    def __init__(
        self, levels: Optional[Union[Sequence[float], Tensor]] = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.levels = levels

    def _score(self, pred: Any, y_true: Any) -> Tensor:
        return pinball(pred, y_true, levels=self.levels, reduction="none")
