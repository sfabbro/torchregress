"""Log density of the observed part of a target (exact marginals under masks)."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
)

from .student_t_mixture import StudentTMixture

__all__ = ["match_target", "observed_log_prob"]

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def match_target(dist: Distribution, target: Tensor) -> Tensor:
    """Return ``target`` shaped as ``dist.batch_shape + dist.event_shape``.

    A trailing singleton axis is added or dropped when that is the only
    difference (``[B]`` targets for ``[B, 1]`` predictions and vice versa), and
    a single parameter set (batch of one) scores targets of any batch shape;
    any other mismatch raises ``ValueError``.
    """
    expected = dist.batch_shape + dist.event_shape
    if target.shape == expected:
        return target
    if target.shape == expected + (1,):
        return target.squeeze(-1)
    if len(expected) and expected[-1] == 1 and target.shape == expected[:-1]:
        return target.unsqueeze(-1)
    if dist.batch_shape.numel() == 1 and target.shape[target.dim() - len(dist.event_shape) :] == (
        dist.event_shape
    ):
        return target  # one parameter set scored on many targets (log_prob broadcasts)
    raise ValueError(
        f"target shape {tuple(target.shape)} does not match the prediction: "
        f"batch_shape {tuple(dist.batch_shape)} + event_shape {tuple(dist.event_shape)}"
    )


def lower_factor(root: Tensor) -> Tensor:
    """Lower-triangular ``L`` with ``L L^T = root root^T`` and a positive diagonal (via QR)."""
    r = torch.linalg.qr(root.transpose(-1, -2), mode="r").R
    sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return (r * sign.unsqueeze(-1)).transpose(-1, -2)


def _decoupled_gaussian(dist: Distribution, target: Tensor, mask: Tensor) -> Tensor:
    """Exact marginal of the observed dimensions of a Gaussian.

    Masked dimensions get unit variance, no covariance with the rest and a zero
    residual, so the Cholesky gives ``log det Sigma_oo`` and the observed
    quadratic form; the ``-1/2 log 2 pi`` of each masked dimension is removed.
    """
    m = mask.to(target.dtype)
    loc = torch.where(mask, dist.loc, target)
    if isinstance(dist, LowRankMultivariateNormal):
        factor = dist.cov_factor * m.unsqueeze(-1)
        diag = dist.cov_diag * m + (1.0 - m)
        lp = LowRankMultivariateNormal(loc, factor, diag, validate_args=False).log_prob(target)
    else:
        # Sigma' = [M L | I - M] [M L | I - M]^T; its lower factor comes from a QR of the
        # transposed root (no Cholesky of a near-singular submatrix).
        root = torch.cat(
            [
                dist.scale_tril * m.unsqueeze(-1),
                torch.diag_embed(1.0 - m).to(device=m.device, dtype=m.dtype),
            ],
            dim=-1,
        )
        lp = MultivariateNormal(loc, scale_tril=lower_factor(root), validate_args=False).log_prob(
            target
        )
    return lp + (1.0 - m).sum(-1) * _HALF_LOG_2PI


def observed_log_prob(
    dist: Distribution, target: Tensor, mask: Optional[Tensor] = None
) -> tuple[Tensor, Optional[Tensor]]:
    """Log density of the observed entries of ``target``.

    Args:
        dist: Predictive distribution; ``target`` matches its
            ``batch_shape + event_shape`` (see :func:`match_target`).
        target: Observations.
        mask: Optional boolean mask of the shape of ``target`` (``True`` =
            observed), or of ``dist.batch_shape``.

    Returns:
        ``(log_prob, mask)``: ``log_prob`` has shape ``dist.batch_shape``. For a
        scalar event the mask is returned unchanged and masked entries are left
        for the reduction to zero-fill. For a vector event, a partially observed
        row is scored by its exact marginal (independent dimensions, Gaussians,
        mixtures of those and :class:`StudentTMixture`) and the returned mask
        marks rows with at least one observed entry. Other vector-event types
        raise ``ValueError`` on a partially observed row.
    """
    target = match_target(dist, target)
    if mask is None:
        return dist.log_prob(target), None
    mask = mask.to(dtype=torch.bool, device=target.device)
    n_event = len(dist.event_shape)
    if n_event == 0 or mask.dim() == len(dist.batch_shape):
        return dist.log_prob(target), mask
    if mask.shape != target.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match target {tuple(target.shape)} "
            f"or the batch shape {tuple(dist.batch_shape)}"
        )
    if n_event != 1:
        raise ValueError("partial masks are supported for vector events only")
    row = mask.any(-1)
    if bool(mask.all()):
        return dist.log_prob(target), row
    # Keep masked entries finite: they may hold NaN placeholders.
    safe = torch.where(mask, target, torch.zeros_like(target))
    return _observed(dist, safe, mask), row


def _observed(dist: Distribution, target: Tensor, mask: Tensor) -> Tensor:
    if isinstance(dist, Independent) and dist.reinterpreted_batch_ndims == 1:
        base = dist.base_dist
        safe = torch.where(mask, target, base.mean.expand_as(target).detach())
        lp = base.log_prob(safe)
        return torch.where(mask, lp, torch.zeros_like(lp)).sum(-1)
    if isinstance(dist, (MultivariateNormal, LowRankMultivariateNormal)):
        return _decoupled_gaussian(dist, target, mask)
    if isinstance(dist, StudentTMixture):
        return dist.log_prob(target, mask=mask)
    if isinstance(dist, MixtureSameFamily):
        comp = dist.component_distribution
        lp = _observed(
            comp,
            target.unsqueeze(-2).expand(comp.batch_shape + comp.event_shape),
            mask.unsqueeze(-2).expand(comp.batch_shape + comp.event_shape),
        )
        log_w = torch.log_softmax(dist.mixture_distribution.logits, dim=-1)
        return torch.logsumexp(log_w + lp, dim=-1)
    raise ValueError(
        f"{type(dist).__name__} has no exact marginal for partially observed rows; "
        "mask whole rows or use a type with one (Independent, MultivariateNormal, "
        "LowRankMultivariateNormal, MixtureSameFamily of those, StudentTMixture)"
    )
