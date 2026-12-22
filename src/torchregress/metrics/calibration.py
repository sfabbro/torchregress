r"""Calibration of predictive distributions.

Three functions map a prediction and its target to a *level* that is uniform on
``[0, 1]`` when the predictions are calibrated: :func:`pit` (one target, from the CDF),
:func:`hpd_level` (any dimension, from the density) and :func:`tarp_level` (any
dimension, from draws). :func:`pit_ks` and :func:`pit_cvm` measure how far a set of
levels is from uniform, and :func:`calibration_error` and :func:`hpd_coverage` compare
the share of levels below nominal values with those values.

Simulation-based inference checks a posterior the same way on simulated data whose true
parameters are known: :func:`sbc_ranks` and :func:`sbc_pvalues` for each parameter,
:func:`tarp_level` for all of them jointly.

References:
- Gneiting, Balabdaoui & Raftery (2007), JRSS B 69, 243-268 (probabilistic and marginal
  calibration).
- Talts et al. (2018), arXiv:1804.06788 (simulation-based calibration).
- Lemos et al. (2023), ICML, arXiv:2302.03026 (TARP).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Union

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
)

from torchregress.distributions import Empirical, Histogram, QuantileDistribution
from torchregress.distributions.operators import _cdf

from ._common import as_dist, as_float, as_target, draws_of, reduce_scores

__all__ = [
    "calibration_error",
    "hpd_coverage",
    "hpd_level",
    "marginal_calibration_error",
    "pit",
    "pit_cvm",
    "pit_ks",
    "sbc_pvalues",
    "sbc_ranks",
    "tarp_level",
]

_PIT_TAIL_SEED = 0

Levels = Union[Sequence[float], Tensor]


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------


def pit(pred: Distribution, y_true: Any, *, generator: Optional[torch.Generator] = None) -> Tensor:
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
    dist = as_dist(pred, "pit")
    if len(dist.event_shape):
        raise ValueError("pit is univariate; use hpd_level or tarp_level for vector events")
    y = as_target(dist, y_true)
    value = _cdf(dist, y).clamp(0.0, 1.0)
    if isinstance(dist, QuantileDistribution):
        if generator is None:
            generator = torch.Generator().manual_seed(_PIT_TAIL_SEED)
        u = torch.rand(value.shape, generator=generator, dtype=value.dtype).to(value.device)
        lo, hi = dist.values[..., 0], dist.values[..., -1]
        tau_lo, tau_hi = dist.levels[..., 0], dist.levels[..., -1]
        value = torch.where(y < lo, u * tau_lo, value)
        value = torch.where(y > hi, tau_hi + u * (1.0 - tau_hi), value)
    return value


def _rank_level(value: Tensor, draws: Tensor) -> Tensor:
    """Fraction of draws (axis 0) above ``value``; ties count half."""
    if not (torch.isfinite(value).all() and torch.isfinite(draws).all()):
        raise ValueError("log-densities must be finite")
    above = (draws > value).to(draws.dtype).mean(dim=0)
    ties = (draws == value).to(draws.dtype).mean(dim=0)
    return above + 0.5 * ties


def _exact_hpd_level(dist: Distribution, y: Tensor) -> Optional[Tensor]:
    if isinstance(dist, Histogram):
        d_y = dist.log_prob(y).exp().unsqueeze(-1)
        probs = dist.probs.expand(d_y.shape[:-1] + dist.probs.shape[-1:])
        dens = dist.density.expand_as(probs)
        level = (probs * (dens > d_y)).sum(-1) + 0.5 * (probs * (dens == d_y)).sum(-1)
        return level.clamp(0.0, 1.0)
    if type(dist) is Normal:
        return torch.special.erf(((y - dist.loc) / dist.scale).abs() / math.sqrt(2.0))
    if (
        isinstance(dist, Independent)
        and type(dist.base_dist) is Normal
        and dist.reinterpreted_batch_ndims == 1
    ):
        m2 = ((y - dist.mean) / dist.stddev).square().sum(-1)
    elif isinstance(dist, (MultivariateNormal, LowRankMultivariateNormal)):
        chol = torch.linalg.cholesky(dist.covariance_matrix)
        r = torch.linalg.solve_triangular(chol, (y - dist.mean).unsqueeze(-1), upper=False)
        m2 = r.squeeze(-1).square().sum(-1)
    else:
        return None
    return torch.special.gammainc(torch.full_like(m2, dist.event_shape[-1] / 2.0), m2 / 2.0)


def hpd_level(pred: Distribution, y_true: Any, *, n_samples: Optional[int] = None) -> Tensor:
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
    dist = as_dist(pred, "hpd_level")
    y = as_target(dist, y_true)
    level = _exact_hpd_level(dist, y)
    if level is not None:
        return level
    if isinstance(dist, Empirical):
        raise NotImplementedError(
            "hpd_level needs a density and Empirical draws have none; use tarp_level"
        )
    if n_samples is None:
        raise NotImplementedError(f"no exact HPD level for {type(dist).__name__}; pass n_samples=")
    with torch.no_grad():
        return _rank_level(dist.log_prob(y), dist.log_prob(dist.sample(torch.Size([n_samples]))))


def tarp_level(
    pred: Distribution, y_true: Any, reference: Any, *, n_samples: Optional[int] = None
) -> Tensor:
    r"""Mass of the ball around ``reference`` whose surface passes through ``y`` (TARP).

    The fraction of draws closer to the reference point than the target is (ties count
    half). Uniform on ``[0, 1]`` for a calibrated prediction, whatever the reference, as
    long as it does not depend on the target: draw it from the prior, or permute the
    targets of the other rows. It needs draws only, no density, and it sees errors in the
    joint distribution that the marginals hide. Distances are Euclidean, so put the
    targets in comparable units first.

    Args:
        pred: Prediction with event shape ``[D]``: an
            :class:`~torchregress.distributions.Empirical` (``event_dims=1``), or any
            distribution with ``n_samples`` draws.
        y_true: Targets ``[N, D]``.
        reference: Reference points, ``[N, D]`` or one ``[D]`` for every row.
        n_samples: Number of draws for a distribution that is not an ``Empirical``.

    Returns:
        The unreduced levels, shape ``batch_shape``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import pit_ks, tarp_level
        >>> _ = torch.manual_seed(0)
        >>> y, reference = torch.randn(500, 2), torch.randn(500, 2)
        >>> draws = torch.randn(200, 500, 2)
        >>> right = tarp_level(Empirical(draws, event_dims=1), y, reference)
        >>> narrow = tarp_level(Empirical(0.3 * draws, event_dims=1), y, reference)
        >>> bool(pit_ks(right) < 0.1 < pit_ks(narrow))
        True
    """
    dist = as_dist(pred, "tarp_level")
    if len(dist.event_shape) != 1:
        raise ValueError("tarp_level needs a vector event (event_shape [D])")
    y = as_target(dist, y_true)
    draws = draws_of(dist, n_samples, "tarp_level")
    ref = torch.as_tensor(reference).to(y)
    distance = torch.linalg.vector_norm(y - ref, dim=-1)
    # The draws nearer to the reference are the ones above ``-distance``.
    return _rank_level(-distance, -torch.linalg.vector_norm(draws - ref, dim=-1))


# ---------------------------------------------------------------------------
# Distance of levels from uniform
# ---------------------------------------------------------------------------


def _sorted_levels(levels: Any) -> Tensor:
    u = as_float(levels).reshape(-1)
    if u.numel() == 0 or not bool(((u >= 0) & (u <= 1)).all()):
        raise ValueError("levels must be a nonempty set of values in [0, 1]")
    return torch.sort(u).values


def pit_ks(levels: Any) -> Tensor:
    r"""Kolmogorov-Smirnov distance of levels from uniform, :math:`\max_u |\hat F(u) - u|`.

    ``levels`` come from :func:`pit`, :func:`hpd_level` or :func:`tarp_level`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import pit_ks
        >>> pit_ks(torch.tensor([0.1, 0.4, 0.6, 0.9]))
        tensor(0.1500)
    """
    u = _sorted_levels(levels)
    n = u.numel()
    rank = torch.arange(1, n + 1, device=u.device, dtype=u.dtype)
    return torch.maximum((rank / n - u).max(), (u - (rank - 1) / n).max())


def pit_cvm(levels: Any) -> Tensor:
    r"""Cramér-von Mises distance of levels from uniform, :math:`\int_0^1 (\hat F(u) - u)^2 du`.

    Its mean for ``n`` calibrated rows is :math:`1 / (6 n)`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import pit_cvm
        >>> pit_cvm(torch.tensor([0.1, 0.4, 0.6, 0.9]))
        tensor(0.0058)
    """
    u = _sorted_levels(levels)
    n = u.numel()
    middle = (torch.arange(n, device=u.device, dtype=u.dtype) + 0.5) / n
    return (u - middle).square().mean() + 1.0 / (12.0 * n * n)


# ---------------------------------------------------------------------------
# Nominal against empirical
# ---------------------------------------------------------------------------


def calibration_error(
    pred: Distribution,
    y_true: Any,
    *,
    levels: Optional[Levels] = None,
    mask: Any = None,
    weights: Any = None,
) -> Tensor:
    r"""Mean gap between nominal levels and the share of targets below those quantiles.

    .. math:: \frac1K \sum_{k=1}^{K} \Bigl| \tfrac1N \#\{i : F_i(y_i) \le \tau_k\} - \tau_k \Bigr|

    ``levels`` default to those of a
    :class:`~torchregress.distributions.QuantileDistribution`, else to 0.05, 0.1, ...,
    0.95.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import calibration_error
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(2000)
        >>> right, narrow = Normal(torch.zeros(2000), 1.0), Normal(torch.zeros(2000), 0.5)
        >>> bool(calibration_error(right, y) < 0.02 < calibration_error(narrow, y))
        True
    """
    value = pit(pred, y_true)
    if levels is None:
        shared = isinstance(pred, QuantileDistribution) and pred.levels.dim() == 1
        levels = pred.levels if shared else torch.linspace(0.05, 0.95, 19)
    tau = _levels(levels, value)
    return (_share_below(value, tau, mask, weights) - tau).abs().mean()


def marginal_calibration_error(
    pred: Distribution, y_true: Any, *, levels: Optional[Levels] = None
) -> Tensor:
    r"""Mean gap between the average predictive CDF and the distribution of the targets.

    .. math:: \frac1K \sum_{k=1}^{K} \Bigl| \tfrac1N \sum_i F_i(q_k) - \hat G(q_k) \Bigr|

    with :math:`\hat G` the empirical CDF of the targets and :math:`q_k` its quantiles at
    ``levels`` (default 0.05, 0.1, ..., 0.95). It asks whether the stacked predictions
    reproduce the overall distribution of ``y``, such as a redshift distribution from
    individual photometric-redshift densities, which predictions that are calibrated row
    by row do too.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import marginal_calibration_error
        >>> _ = torch.manual_seed(0)
        >>> mean = torch.randn(2000)
        >>> y = mean + 0.5 * torch.randn(2000)
        >>> right, narrow = Normal(mean, 0.5), Normal(mean, 0.01)
        >>> bool(marginal_calibration_error(right, y) < marginal_calibration_error(narrow, y))
        True
    """
    dist = as_dist(pred, "marginal_calibration_error")
    if len(dist.event_shape):
        raise ValueError("marginal_calibration_error is univariate")
    y = as_target(dist, y_true)
    flat = torch.sort(y.reshape(-1)).values
    tau = _levels(torch.linspace(0.05, 0.95, 19) if levels is None else levels, y)
    at = flat[(tau * flat.numel()).ceil().long().clamp(1, flat.numel()) - 1]
    share = torch.searchsorted(flat, at, right=True).to(y.dtype) / flat.numel()
    stacked = torch.stack([_cdf(dist, torch.full_like(y, float(q))).mean() for q in at])
    return (stacked - share).abs().mean()


def hpd_coverage(
    pred: Distribution,
    y_true: Any,
    *,
    credibility: Union[float, Levels] = (0.5, 0.68, 0.9, 0.95),
    n_samples: Optional[int] = None,
    mask: Any = None,
    weights: Any = None,
) -> Tensor:
    r"""Empirical coverage of the highest-density regions of mass ``credibility``.

    ``credibility`` is the nominal mass (``0.9`` is a 90% region), not a
    miscoverage rate. Returns one coverage per level, shape ``[L]``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import hpd_coverage
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(5000)
        >>> hpd_coverage(Normal(torch.zeros(5000), torch.ones(5000)), y, credibility=[0.5, 0.9])
        tensor([0.5064, 0.9026])
    """
    level = hpd_level(pred, y_true, n_samples=n_samples).detach()
    return _share_below(level, _levels(credibility, level), mask, weights)


def _levels(levels: Any, like: Tensor) -> Tensor:
    tau = torch.as_tensor(levels).to(like).reshape(-1)
    if bool(((tau < 0) | (tau > 1)).any()):
        raise ValueError("levels must lie in [0, 1]")
    return tau


def _share_below(value: Tensor, tau: Tensor, mask: Any, weights: Any) -> Tensor:
    """Weighted share of ``value`` at or below each ``tau``, shape ``[len(tau)]``."""
    return torch.stack(
        [reduce_scores((value <= t).to(value.dtype), mask=mask, weights=weights) for t in tau]
    )


# ---------------------------------------------------------------------------
# Simulation-based calibration
# ---------------------------------------------------------------------------


def sbc_ranks(pred: Distribution, y_true: Any, *, n_samples: Optional[int] = None) -> Tensor:
    r"""Rank of each true parameter among its posterior draws.

    :math:`\#\{s : \theta_s < \theta^\star\} + \tfrac12 \#\{s : \theta_s = \theta^\star\}`,
    for every row and parameter. Draw the true parameters from the prior and simulate one
    data set from each: if the posteriors are right, the ranks are uniform on
    :math:`\{0, \dots, S\}` (test them with :func:`sbc_pvalues`). A U-shaped histogram
    means over-confident posteriors, a hump under-confident ones, a slope a bias. Each
    parameter is checked on its own; :func:`tarp_level` checks them jointly. The draws
    must be independent: thin an MCMC chain first.

    Args:
        pred: Posterior: an :class:`~torchregress.distributions.Empirical` of draws
            ``[S, N, D]`` or ``[S, N]``, or any distribution with ``n_samples`` draws.
        y_true: True parameters, ``[N, D]`` or ``[N]``.
        n_samples: Number of draws for a distribution that is not an ``Empirical``.

    Returns:
        Ranks in ``[0, S]``, shaped like ``y_true``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import sbc_ranks
        >>> draws = torch.tensor([[0.0], [1.0], [2.0]])  # 3 draws for one row
        >>> sbc_ranks(Empirical(draws), torch.tensor([1.5]))
        tensor([2.])
    """
    dist = as_dist(pred, "sbc_ranks")
    y = as_target(dist, y_true)
    draws = draws_of(dist, n_samples, "sbc_ranks")
    return (draws < y).sum(0).to(draws.dtype) + 0.5 * (draws == y).sum(0).to(draws.dtype)


def sbc_pvalues(ranks: Any, n_samples: int, *, n_bins: Optional[int] = None) -> Tensor:
    r"""P-value of a chi-square test that the ranks of each parameter are uniform.

    The :math:`S + 1` possible ranks are grouped in ``n_bins`` bins of nearly equal width
    and the counts are compared with their expectation :math:`N w_b / (S + 1)`, where
    :math:`w_b` is the number of ranks in bin :math:`b`. Few bins see broad departures
    best. With several parameters, compare the smallest p-value with the significance
    level divided by their number (Bonferroni).

    Args:
        ranks: Ranks from :func:`sbc_ranks`, ``[N]`` or ``[N, D]``.
        n_samples: Number of posterior draws :math:`S` behind each rank.
        n_bins: Number of bins, at least 2. Default: one for every 10 rows, at most 20.

    Returns:
        One p-value per parameter, shape ``[]`` or ``[D]``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import sbc_pvalues
        >>> _ = torch.manual_seed(0)
        >>> uniform = torch.randint(0, 100, (1000,))
        >>> bool(sbc_pvalues(uniform, 99) > 0.01), bool(sbc_pvalues(uniform // 2, 99) < 0.01)
        (True, True)
    """
    r = as_float(ranks)
    if r.dim() not in (1, 2) or r.numel() == 0:
        raise ValueError("ranks must have shape [N] or [N, D]")
    if not bool(((r >= 0) & (r <= n_samples)).all()):
        raise ValueError(f"ranks must lie in [0, n_samples={n_samples}]")
    n, values = r.shape[0], n_samples + 1
    if n_bins is None:
        n_bins = max(2, min(20, values, n // 10))
    if not 2 <= n_bins <= values:
        raise ValueError(f"n_bins must lie in [2, n_samples + 1 = {values}], got {n_bins}")
    edges = torch.arange(n_bins + 1, device=r.device) * values // n_bins
    expected = n * edges.diff().to(torch.float64) / values
    if float(expected.min()) < 5.0:
        raise ValueError(
            f"{n} ranks in {n_bins} bins leave {float(expected.min()):.2g} expected ranks in a "
            "bin; the test needs 5: use fewer bins or more simulations"
        )
    index = torch.bucketize(r.contiguous(), edges.to(r.dtype), right=True) - 1
    counts = torch.nn.functional.one_hot(index, n_bins).sum(0).to(torch.float64)  # [(D,) n_bins]
    chi2 = ((counts - expected).square() / expected).sum(-1)
    dof = torch.full_like(chi2, (n_bins - 1) / 2.0)
    return torch.special.gammaincc(dof, chi2 / 2.0).to(r.dtype)
