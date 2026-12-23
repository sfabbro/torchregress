"""Distance between a predicted Gaussian and a given one."""

from __future__ import annotations

from typing import Any, Optional, cast

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
)

from .base import BaseLoss

__all__ = ["GaussianWassersteinBoundLoss"]

_EPS = 1e-12  # smallest eigenvalue kept, relative to the largest
_DENSE = (MultivariateNormal, LowRankMultivariateNormal)


class _SymmetricSqrt(torch.autograd.Function):
    r"""Square root :math:`S` of a covariance, with gradients that stay finite.

    The backward pass solves :math:`S X + X S = G` in the eigenbasis, whose kernel is
    :math:`1 / (s_i + s_j)`. Differentiating the eigendecomposition instead divides by
    :math:`\lambda_i - \lambda_j`, and fails when eigenvalues repeat.
    """

    @staticmethod
    def forward(ctx: Any, covariance: Tensor) -> Tensor:
        values, vectors = torch.linalg.eigh(covariance)
        root = values.clamp_min(0).maximum(_EPS * values[..., -1:]).sqrt()
        ctx.save_for_backward(vectors, root)
        return (vectors * root.unsqueeze(-2)) @ vectors.mT

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: Tensor) -> Tensor:
        vectors, root = ctx.saved_tensors
        inner = vectors.mT @ (0.5 * (grad + grad.mT)) @ vectors
        return vectors @ (inner / (root.unsqueeze(-1) + root.unsqueeze(-2))) @ vectors.mT


def _square_root(dist: Distribution) -> Tensor:
    """Symmetric square root of the covariance of a Gaussian over ``D`` targets."""
    if isinstance(dist, _DENSE):
        return cast(Tensor, _SymmetricSqrt.apply(dist.covariance_matrix))
    return torch.diag_embed(dist.stddev)


class GaussianWassersteinBoundLoss(BaseLoss):
    r"""Distance between a predicted and a given Gaussian, for targets that are distributions.

    .. math::

        \ell = w_\mu \lVert \hat\mu - \mu \rVert^2
            + w_\Sigma \lVert \hat\Sigma^{1/2} - \Sigma^{1/2} \rVert_F^2

    With unit weights this is an upper bound on the squared 2-Wasserstein distance between
    the two, and equals it when the covariances commute, as diagonal ones do. Unlike the
    Kullback-Leibler divergence it stays finite when a covariance degenerates.

    Args:
        mean_weight: Weight :math:`w_\mu` of the means.
        covariance_weight: Weight :math:`w_\Sigma` of the covariances.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` and ``target`` are both ``Normal`` (one loss per entry), or both over
        vectors: ``Independent(Normal)``, ``MultivariateNormal`` or
        ``LowRankMultivariateNormal`` (one loss per row).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.losses import GaussianWassersteinBoundLoss
        >>> student, teacher = Normal(torch.zeros(4), 1.0), Normal(torch.ones(4), 3.0)
        >>> GaussianWassersteinBoundLoss()(student, teacher)
        tensor(5.)

    Reference:
        Dowson & Landau (1982), "The Fréchet distance between multivariate normal
        distributions", Journal of Multivariate Analysis 12, 450-455.
    """

    def __init__(
        self, *, mean_weight: float = 1.0, covariance_weight: float = 1.0, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        self.mean_weight = float(mean_weight)
        self.covariance_weight = float(covariance_weight)

    def forward(  # type: ignore[override]
        self,
        y_pred: Distribution,
        target: Distribution,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        for dist in (y_pred, target):
            base = dist.base_dist if isinstance(dist, Independent) else dist
            if not isinstance(base, (Normal, *_DENSE)):
                raise TypeError(f"expected Gaussian distributions, got {type(dist).__name__}")
        if y_pred.event_shape != target.event_shape:
            raise ValueError(
                f"the event shapes differ: {y_pred.event_shape} and {target.event_shape}"
            )
        mean = (y_pred.mean - target.mean).square()
        if isinstance(y_pred, _DENSE) or isinstance(target, _DENSE):
            spread = (_square_root(y_pred) - _square_root(target)).square().sum(-1)
        else:
            spread = (y_pred.stddev - target.stddev).square()
        loss = self.mean_weight * mean + self.covariance_weight * spread
        return self._reduce(loss.sum(-1) if y_pred.event_shape else loss, mask, weights)
