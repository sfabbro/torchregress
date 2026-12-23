"""Log density of the observed part of a target (exact marginals under masks)."""

from __future__ import annotations

import math
from typing import Any, Optional, cast

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Transform,
    TransformedDistribution,
)

from ..utils.numerics import safe_cholesky, solve_root
from ..utils.validation import _values_checked, match_shape
from ._special import _lower_factor
from ._support import (
    Density,
    density,
    elementwise,
    into_support,
    pooled,
    stacked,
    support_point,
    within,
)
from .empirical import Empirical
from .operators import Mixture
from .pytree import _reference_tensor

__all__ = ["match_target", "observed_log_prob"]

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def match_target(dist: Distribution, target: Any) -> Tensor:
    """``target`` in the dtype, on the device and in the shape that ``dist`` scores.

    The shape is ``dist.batch_shape + dist.event_shape``. A trailing singleton axis is added
    or dropped when that is the only difference (see
    :func:`~torchregress.utils.validation.match_shape`), and a single parameter set (batch of
    one) scores targets of any batch shape.
    """
    ref = dist.samples if isinstance(dist, Empirical) else _reference_tensor(dist)
    target = torch.as_tensor(target, device=ref.device, dtype=ref.dtype)
    try:
        return match_shape(target, dist.batch_shape + dist.event_shape)
    except ValueError:
        event = target.shape[target.dim() - len(dist.event_shape) :]
        if math.prod(dist.batch_shape) == 1 and event == dist.event_shape:
            return target  # one parameter set scored on many targets (log_prob broadcasts)
        raise


def fill_masked(dist: Distribution, target: Tensor, mask: Tensor) -> Tensor:
    """``target`` with its masked entries replaced by a point of the support.

    Masked entries may hold NaN placeholders. Zeroing their score is not enough: the
    gradient of a NaN score is NaN even when it is multiplied by 0.
    """
    fill = support_point(dist, target)
    if fill.dim():
        fill = fill.reshape(fill.shape + (1,) * (target.dim() - fill.dim()))
    return torch.where(mask, target, fill)


def _decoupled_gaussian(
    dist: MultivariateNormal | LowRankMultivariateNormal, target: Tensor, mask: Tensor
) -> Tensor:
    """Exact marginal of the observed dimensions of a Gaussian.

    Masked dimensions get unit variance, no covariance with the rest and a zero
    residual, so the Cholesky gives ``log det Sigma_oo`` and the observed
    quadratic form; the ``-1/2 log 2 pi`` of each masked dimension is removed.
    """
    m = mask.to(target.dtype)
    target = torch.where(mask, target, dist.loc)
    masked: Distribution
    if isinstance(dist, LowRankMultivariateNormal):
        factor, diag = dist.cov_factor * m.unsqueeze(-1), dist.cov_diag * m + (1.0 - m)
        masked = LowRankMultivariateNormal(dist.loc, factor, diag, validate_args=False)
    else:
        # Sigma' = [M L | I - M] [M L | I - M]^T; its lower factor comes from a QR of the
        # transposed root (no Cholesky of a near-singular submatrix).
        root = dist.scale_tril * m.unsqueeze(-1)
        root = torch.cat([root, torch.diag_embed(1.0 - m).expand_as(root)], dim=-1)
        masked = MultivariateNormal(dist.loc, scale_tril=_lower_factor(root), validate_args=False)
    return masked.log_prob(target) + (1.0 - m).sum(-1) * _HALF_LOG_2PI


def masked_quadratic(resid: Tensor, covariance: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    r"""``r_O^T Sigma_OO^{-1} r_O`` over the observed entries ``O`` of each row, and ``|O|``.

    ``resid`` is ``[*S, *batch, D]`` (candidates of a row share its covariance and mask),
    ``covariance`` ``[*batch, D, D]`` and ``mask`` ``[*batch, D]`` (``True`` = observed); both
    results have the shape of ``resid`` without its last axis.
    """
    seen = mask.to(covariance.dtype)
    # A masked target gets unit variance, no covariance with the rest and no residual.
    decoupled = covariance * seen.unsqueeze(-1) * seen.unsqueeze(-2) + torch.diag_embed(1.0 - seen)
    z = solve_root(safe_cholesky(decoupled), torch.where(mask, resid, 0.0))
    quad = z.square().sum(-1)
    return quad, seen.sum(-1).expand_as(quad)


def observed_log_prob(
    dist: Distribution, target: Tensor, mask: Optional[Tensor] = None, *, strict: bool = True
) -> tuple[Tensor, Optional[Tensor]]:
    """Log density of the observed entries of ``target``.

    Args:
        dist: Predictive distribution; ``target`` matches its
            ``batch_shape + event_shape`` (see :func:`match_target`).
        target: Observations.
        mask: Optional boolean mask of the shape of ``target`` (``True`` =
            observed), or of ``dist.batch_shape``.
        strict: Raise ``ValueError`` for a target outside the support, as a loss must;
            otherwise its log density is minus infinity.

    Returns:
        ``(log_prob, mask)``: ``log_prob`` has shape ``dist.batch_shape``. For a
        scalar event the mask is returned unchanged and masked entries are left
        for the reduction to zero-fill. For a vector event, a partially observed
        row is scored by its exact marginal (independent dimensions, Gaussians,
        mixtures of those, :class:`StudentTMixture`, joint predictives with
        ``exact_marginals``, and any of these after transforms of one target at a
        time) and the returned mask marks rows with at least one observed entry.
        Other vector-event types raise ``ValueError`` on a partially observed row.
    """
    target = match_target(dist, target)
    if mask is None:
        return _checked(dist, density(dist, target), strict), None
    mask = mask.to(dtype=torch.bool, device=target.device)
    n_event = len(dist.event_shape)
    if n_event == 0:
        mask = match_shape(mask, target.shape) if mask.dim() >= target.dim() else mask
    if n_event == 0 or mask.dim() == len(dist.batch_shape):
        entries = mask.reshape(mask.shape + (1,) * (target.dim() - mask.dim()))
        return _checked(dist, density(dist, fill_masked(dist, target, entries)), strict), mask
    if mask.shape != target.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match target {tuple(target.shape)} "
            f"or the batch shape {tuple(dist.batch_shape)}"
        )
    if n_event != 1:
        raise ValueError("partial masks are supported for vector events only")
    row = mask.any(-1)
    target = fill_masked(dist, target, mask)
    if bool((row == mask.all(-1)).all()):  # only whole rows are missing
        return _checked(dist, density(dist, target), strict), row
    return _checked(dist, _observed(dist, target, mask), strict), row


def _checked(dist: Distribution, found: Density, strict: bool) -> Tensor:
    """The log density, with every target in the support if ``strict``."""
    lp, inside = found
    if inside is None:
        return lp
    if strict and _values_checked() and not bool(inside.all()):
        while isinstance(dist, Independent):
            dist = dist.base_dist
        raise ValueError(
            f"{int((~inside).sum())} of {inside.numel()} rows have a target outside the support "
            f"of {type(dist).__name__}, where its density is zero"
        )
    return within(lp, inside)


def exact_marginals(dist: Distribution) -> bool:
    """Whether :func:`observed_log_prob` can integrate out some targets of a row."""
    if getattr(dist, "exact_marginals", False):  # it takes mask= itself
        return True
    if isinstance(dist, Independent):
        return dist.reinterpreted_batch_ndims == 1
    if isinstance(dist, (MultivariateNormal, LowRankMultivariateNormal)):
        return True
    if isinstance(dist, MixtureSameFamily):
        return exact_marginals(dist.component_distribution)
    if isinstance(dist, Mixture):
        return all(exact_marginals(c) for c in dist.components)
    if isinstance(dist, TransformedDistribution):
        return elementwise(dist) is not None and exact_marginals(dist.base_dist)
    return False


def _observed(dist: Any, target: Tensor, mask: Tensor) -> Density:
    """:func:`~._support.density` of the observed entries of ``target [*S, *batch, D]``, whose
    masked entries hold any point of the support. ``mask`` is ``[*batch, D]``."""
    if not exact_marginals(dist):
        raise ValueError(
            f"{type(dist).__name__} has no exact marginal for partially observed rows; "
            "mask whole rows or use a type with one (Independent, MultivariateNormal, "
            "LowRankMultivariateNormal, StudentTMixture, mixtures of those)"
        )
    if getattr(dist, "exact_marginals", False):
        if hasattr(dist, "_density"):
            return dist._density(target, mask)
        return dist.log_prob(target, mask=mask), None
    if isinstance(dist, Independent):
        lp, inside = density(dist.base_dist, target)
        inside = None if inside is None else (inside | ~mask).all(-1)
        return torch.where(mask, lp, 0.0).sum(-1), inside
    if isinstance(dist, (MultivariateNormal, LowRankMultivariateNormal)):
        return _decoupled_gaussian(dist, target, mask), None
    if isinstance(dist, MixtureSameFamily):
        lp, inside = _observed(
            dist.component_distribution, target.unsqueeze(-2), mask.unsqueeze(-2)
        )
        log_w = torch.log_softmax(dist.mixture_distribution.logits, dim=-1)
        return pooled(log_w + lp, inside, -1)
    if isinstance(dist, Mixture):
        lp, inside = stacked([_observed(c, target, mask) for c in dist.components])
        return pooled(dist.logits + lp, inside, -1)
    log_jacobian, ok = torch.zeros_like(target), torch.ones_like(mask)
    for t in reversed(cast(list[Transform], elementwise(dist))):
        target, side = into_support(t.codomain, target)
        ok = ok if side is None else ok & (side == 0)
        before = t.inv(target)
        log_jacobian = log_jacobian + t.log_abs_det_jacobian(before, target)
        target = before
    lp, inside = _observed(dist.base_dist, target, mask)
    ok = (ok | ~mask).all(-1)
    lp = lp - torch.where(mask, log_jacobian, 0.0).sum(-1)
    return lp, ok if inside is None else ok & inside
