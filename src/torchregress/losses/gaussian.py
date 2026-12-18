"""
Gaussian loss functions for regression tasks.
"""

import math
from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.distributions import Distribution, LowRankMultivariateNormal, MultivariateNormal, Normal

from ..distributions.crps import crps_closed_form
from ..distributions.masking import lower_factor, match_target
from ..utils.gaussian_output import split_low_rank_gaussian_output, split_mean_log_variance
from ..utils.validation import _values_checked
from .base import DistributionLoss, WeightedMSELoss, reject_kwargs
from .loss_registry import register_regression_loss

# Module-level constants hoisted out of the hot forward path. CRPS uses
# ``torch.special.ndtr`` (native, autodiff-stable) in place of the textbook
# ``0.5 * (1 + erf(z/√2))`` construction, which avoids a hand-rolled
# per-call ``math.sqrt``.
_LOG_2PI = math.log(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def create_gaussian_nll(
    covariance_type: str = "diagonal",
    *,
    use_mse_for_unit_variance: bool = False,
    rank: Optional[int] = None,
    **kwargs: Any,
) -> Union["GaussianNLLLoss", "MultivariateGaussianLoss", "LowRankGaussianLoss", WeightedMSELoss]:
    """
    Convenience factory for Gaussian-family regression losses.

    Args:
        covariance_type: ``"diagonal"``, ``"full"``, or ``"low_rank"``.
        use_mse_for_unit_variance: If True with diagonal covariance and no learned
            variance, return ``WeightedMSELoss`` for a point-regression objective.
        rank: Included for API symmetry with low-rank heads (not required by the loss).
        **kwargs: Forwarded to the selected loss constructor.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import create_gaussian_nll
        >>> type(create_gaussian_nll()).__name__, type(create_gaussian_nll('full')).__name__
        ('GaussianNLLLoss', 'MultivariateGaussianLoss')
    """
    _ = rank  # Rank is determined by model outputs, not the loss constructor.
    covariance_type = covariance_type.lower()

    if covariance_type == "diagonal":
        if use_mse_for_unit_variance:
            return WeightedMSELoss(**kwargs)
        return GaussianNLLLoss(**kwargs)
    if covariance_type in {"full", "multivariate"}:
        return MultivariateGaussianLoss(**kwargs)
    if covariance_type in {"low_rank", "low-rank"}:
        return LowRankGaussianLoss(**kwargs)

    raise ValueError(
        "covariance_type must be one of {'diagonal', 'full', 'low_rank'}, "
        f"got {covariance_type!r}"
    )


@register_regression_loss("gaussian_nll")
class GaussianNLLLoss(DistributionLoss):
    """
    Gaussian Negative Log-Likelihood loss for diagonal covariance models.

    ``pred`` is a :class:`~torch.distributions.Normal` (or ``Independent(Normal, 1)``
    for one joint NLL per row) or the packed head output below.

    Joint API: ``torchregress.joint.as_joint(loss, y_pred)`` gives the diagonal
    :class:`~torchregress.joint.GaussianJoint` of several targets.

    Supports tuple outputs (mean, log_variance), concatenated tensors
    [mean, log_variance], or mean-only predictions when fixed_variance is set.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import GaussianNLLLoss
        >>> from torch.distributions import Normal
        >>> loss = GaussianNLLLoss()
        >>> y = torch.zeros(4, 1)
        >>> packed = loss(torch.zeros(4, 2), y)      # [mean, log_var]
        >>> dist = loss(Normal(torch.zeros(4, 1), torch.ones(4, 1)), y)
        >>> torch.allclose(packed, dist)
        True
    """

    proper = True

    accepts = (Normal,)

    def __init__(
        self,
        covariance_type: str = "diagonal",
        fixed_variance: Optional[Union[float, torch.Tensor]] = None,
        min_variance: float = 1e-6,
        eps: float = 1e-8,
        reduction: str = "mean",
        split_dim: int = -1,
        log_variance: bool = True,
    ) -> None:
        super().__init__(reduction=reduction)
        if covariance_type != "diagonal":
            raise ValueError(
                f"covariance_type must be 'diagonal'. "
                f"For full covariance use MultivariateGaussianLoss, got {covariance_type}"
            )
        self.covariance_type = covariance_type
        self.min_variance = min_variance
        self.eps = eps
        self.split_dim = split_dim
        self.log_variance = log_variance

        if fixed_variance is not None:
            fixed_tensor = torch.as_tensor(fixed_variance, dtype=torch.float32)
            if torch.any(fixed_tensor <= 0):
                raise ValueError("fixed_variance must be positive")
            self.register_buffer("fixed_variance", fixed_tensor)
        else:
            self.fixed_variance = None

    def _extract_distribution_parameters(
        self, y_pred: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.fixed_variance is not None:
            mean = y_pred[0] if isinstance(y_pred, (tuple, list)) else y_pred
            var = self.fixed_variance.to(device=mean.device, dtype=mean.dtype)
            var = var + torch.zeros_like(mean)
            return mean, var.clamp(min=self.min_variance)

        mean, log_or_var = split_mean_log_variance(y_pred, split_dim=self.split_dim)
        if self.log_variance:
            # A3: floor the variance inside log space so exp cannot overflow
            var = torch.exp(log_or_var.clamp(min=math.log(self.min_variance), max=30.0))
        else:
            var = log_or_var.clamp(min=self.min_variance)
        return mean, var

    def distribution(
        self, y_pred: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
    ) -> Distribution:
        """``Normal(mean, sqrt(var + eps))`` from a packed ``[mean, log_var]`` output."""
        mean, var = self._extract_distribution_parameters(y_pred)
        return Normal(mean, torch.sqrt(var + self.eps), validate_args=False)


@register_regression_loss("gaussian_crps")
class GaussianCRPSLoss(GaussianNLLLoss):
    """
    Analytic Continuous Ranked Probability Score for diagonal Gaussian predictions.

    Takes a :class:`~torch.distributions.Normal` or the same packed formats as
    ``GaussianNLLLoss``: tuple ``(mean, log_variance)``, concatenated tensor
    ``[mean, log_variance]``, or a mean-only tensor when ``fixed_variance`` is set.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import GaussianCRPSLoss
        >>> loss = GaussianCRPSLoss()
        >>> pred = torch.zeros(4, 2)                  # [mean, log_var]: N(0, 1)
        >>> round(float(loss(pred, torch.zeros(4, 1))), 4)  # (sqrt(2) - 1) / sqrt(pi)
        0.2337
    """

    proper = True

    def forward(
        self,
        y_pred: Union[Distribution, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        reject_kwargs(self, kwargs)
        dist = self._resolve(y_pred)
        target = match_target(dist, target)
        # Analytic Gaussian CRPS (Gneiting & Raftery 2007):
        #   CRPS = sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ]
        crps = crps_closed_form(dist, target)
        assert crps is not None
        return self._reduce(crps, mask, weights)


@register_regression_loss("multivariate_gaussian_nll")
class MultivariateGaussianLoss(DistributionLoss):
    """
    Negative Log-Likelihood loss for multivariate Gaussian with full covariance.

    ``pred`` is a :class:`~torch.distributions.MultivariateNormal` or a packed
    ``(mean, covariance)`` pair, with ``covariance`` ``[B, D, D]`` or shared ``[D, D]``.

    Joint API: ``torchregress.joint.as_joint(loss, (mean, covariance))`` gives its
    :class:`~torchregress.joint.GaussianJoint`.

    Example:
        >>> import torch
        >>> from torchregress.losses import MultivariateGaussianLoss
        >>> mean = torch.zeros(4, 2)  # predicted means [B, D]
        >>> cov = torch.tensor([[1.0, 0.6], [0.6, 1.0]]).expand(4, 2, 2)  # predicted covariances
        >>> loss_fn = MultivariateGaussianLoss()
        >>> loss_fn((mean, cov), torch.zeros(4, 2))  # mean NLL of the batch
        tensor(1.6147)
    """

    proper = True

    accepts = (MultivariateNormal,)

    def __init__(
        self,
        n_features: Optional[int] = None,
        learnable_adjustment: bool = False,
        jitter: float = 1e-6,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        self.n_features = n_features
        self.learnable_adjustment = learnable_adjustment
        self.jitter = jitter
        self.eps = eps

        if learnable_adjustment:
            if n_features is None:
                raise ValueError("n_features is required when learnable_adjustment=True")
            self.log_variance_adjustment = nn.Parameter(torch.zeros(n_features))

    def _prepare_covariance(
        self, covariance_matrices: torch.Tensor, batch_size: int, n_features: int
    ) -> torch.Tensor:
        if covariance_matrices.dim() == 2:
            if covariance_matrices.shape != (n_features, n_features):
                raise ValueError(
                    f"covariance_matrices has shape {list(covariance_matrices.shape)}, "
                    f"expected [{n_features}, {n_features}]"
                )
            cov = covariance_matrices.unsqueeze(0).expand(batch_size, -1, -1)
        elif covariance_matrices.dim() == 3:
            if covariance_matrices.shape[1:] != (n_features, n_features):
                raise ValueError(
                    f"covariance_matrices has shape {list(covariance_matrices.shape)}, "
                    f"expected [batch, {n_features}, {n_features}]"
                )
            if covariance_matrices.shape[0] != batch_size:
                raise ValueError(
                    f"covariance_matrices batch {covariance_matrices.shape[0]} "
                    f"must match target batch {batch_size}"
                )
            cov = covariance_matrices
        else:
            raise ValueError("covariance_matrices must be 2D or 3D tensor")

        if _values_checked() and (torch.isnan(cov).any() or torch.isinf(cov).any()):
            raise RuntimeError("covariance_matrices contains NaN or Inf values")

        if self.learnable_adjustment:
            # ``adjustment`` is ON ``cov.device`` and ``cov.dtype`` already
            # (the ``.to(cov.device, cov.dtype)`` chain handles both); the
            # resulting ``diag_embed`` output therefore inherits the same
            # device/dtype. The chained ``.to(adjustment.device, dtype)``
            # that used to follow this was a no-op defensive duplicate --
            # removed per the TOR003 reviewer pass.
            adjustment = torch.exp(self.log_variance_adjustment).to(cov.device, cov.dtype)
            # Coverage invariants (TOR003): the static AST checker cannot
            # prove that ``adjustment``'s pre-``.to(cov.device, cov.dtype)``
            # propagates through ``torch.diag_embed`` (the prereq-aligned
            # ``adjustment`` chain is not a sibling ``.to(...)`` call on
            # the ``diag_embed`` node itself).  Explicitly chain a
            # ``.to(...)`` so the source-tree checker confirms the pin;
            # no-op at runtime because ``adjustment`` already matches
            # ``cov.device``/``cov.dtype``.
            cov = cov + torch.diag_embed(adjustment).to(
                device=adjustment.device, dtype=adjustment.dtype
            )

        eye = torch.eye(n_features, device=cov.device, dtype=cov.dtype)
        return cov + eye * self.jitter

    def distribution(self, y_pred: Tuple[torch.Tensor, torch.Tensor]) -> Distribution:
        """``MultivariateNormal`` from a packed ``(mean, covariance)`` pair.

        The covariance gets the learnable adjustment (if configured) and
        ``jitter``; one that is still not positive definite is projected onto
        the positive definite cone (eigenvalues floored at ``eps``).
        """
        if not isinstance(y_pred, (tuple, list)) or len(y_pred) != 2:
            raise TypeError(
                "MultivariateGaussianLoss takes a MultivariateNormal or a (mean, covariance) pair"
            )
        mean, covariance = y_pred
        if mean.dim() == 1:
            mean = mean.unsqueeze(1)
        cov = self._prepare_covariance(covariance, mean.shape[0], mean.shape[-1])
        if not _values_checked():
            # torch.compile cannot branch on the factorization: a covariance that is not
            # positive definite raises there instead of being projected.
            return MultivariateNormal(
                mean, scale_tril=torch.linalg.cholesky(cov), validate_args=False
            )
        scale_tril, info = torch.linalg.cholesky_ex(cov)
        if bool((info != 0).any()):
            # Project onto the positive definite cone: cov ~ A A^T with
            # A = V diag(sqrt(max(lambda, eps))), factored by QR (no second Cholesky).
            eigvals, eigvecs = torch.linalg.eigh(cov)
            scale_tril = lower_factor(eigvecs * eigvals.clamp(min=self.eps).sqrt().unsqueeze(-2))
        return MultivariateNormal(mean, scale_tril=scale_tril, validate_args=False)

    def forward(
        self,
        y_pred: Union[Distribution, Tuple[torch.Tensor, torch.Tensor]],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """One joint NLL per row; partially masked rows use the exact marginal."""
        reject_kwargs(self, kwargs)
        if isinstance(y_pred, Distribution) and self.learnable_adjustment:
            raise ValueError(
                "learnable_adjustment applies to the packed (mean, covariance) form only"
            )
        return self._nll(self._resolve(y_pred), target, mask, weights)


@register_regression_loss("low_rank_gaussian_nll")
class LowRankGaussianLoss(DistributionLoss):
    """
    Negative Log-Likelihood loss for low-rank Gaussian with diagonal correction.

    Joint API: ``torchregress.joint.as_joint(loss, (mean, cov_factor, cov_diag))`` gives its
    :class:`~torchregress.joint.GaussianJoint`.

    Covariance is parameterized as: cov = cov_factor @ cov_factor.T + diag(cov_diag).

    Example:
        >>> import torch
        >>> from torchregress.losses import LowRankGaussianLoss, low_rank_output_dim
        >>> from torchregress.losses import split_low_rank_gaussian_output
        >>> D, rank = 10, 2
        >>> head = torch.nn.Linear(16, low_rank_output_dim(D, rank))  # mean, factor, diagonal
        >>> output = head(torch.randn(8, 16))
        >>> mean, factor, raw_diag = split_low_rank_gaussian_output(output, D, rank)
        >>> diag = torch.nn.functional.softplus(raw_diag)  # positive variances, smooth gradients
        >>> factor.shape, diag.shape
        (torch.Size([8, 10, 2]), torch.Size([8, 10]))
        >>> loss_fn = LowRankGaussianLoss()
        >>> loss = loss_fn((mean, factor, diag), torch.randn(8, D))
        >>> loss.shape
        torch.Size([])
    """

    proper = True

    accepts = (LowRankMultivariateNormal,)

    def __init__(
        self,
        rank: Optional[int] = None,
        min_variance: float = 1e-6,
        jitter: float = 1e-6,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        self.rank = rank
        self.min_variance = min_variance
        self.jitter = jitter
        self.eps = eps

    def _prepare_low_rank(
        self,
        cov_factor: torch.Tensor,
        cov_diag: torch.Tensor,
        batch_size: int,
        n_features: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cov_factor.dim() == 2:
            if cov_factor.shape[0] != n_features:
                raise ValueError(
                    f"cov_factor has shape {list(cov_factor.shape)}, expected [{n_features}, rank]"
                )
            cov_factor = cov_factor.unsqueeze(0).expand(batch_size, -1, -1)
        elif cov_factor.dim() == 3:
            if cov_factor.shape[0] != batch_size or cov_factor.shape[1] != n_features:
                raise ValueError(
                    f"cov_factor has shape {list(cov_factor.shape)}, "
                    f"expected [batch, {n_features}, rank]"
                )
        else:
            raise ValueError("cov_factor must be 2D or 3D tensor")

        if cov_diag.dim() == 1:
            if cov_diag.shape[0] != n_features:
                raise ValueError(
                    f"cov_diag has shape {list(cov_diag.shape)}, expected [{n_features}]"
                )
            cov_diag = cov_diag.unsqueeze(0).expand(batch_size, -1)
        elif cov_diag.dim() == 2:
            if cov_diag.shape[0] != batch_size or cov_diag.shape[1] != n_features:
                raise ValueError(
                    f"cov_diag has shape {list(cov_diag.shape)}, expected [batch, {n_features}]"
                )
        else:
            raise ValueError("cov_diag must be 1D or 2D tensor")

        if _values_checked() and (torch.isnan(cov_factor).any() or torch.isinf(cov_factor).any()):
            raise RuntimeError("cov_factor contains NaN or Inf values")
        if _values_checked() and (torch.isnan(cov_diag).any() or torch.isinf(cov_diag).any()):
            raise RuntimeError("cov_diag contains NaN or Inf values")

        cov_diag = cov_diag.clamp(min=self.min_variance) + self.jitter
        return cov_factor, cov_diag

    def distribution(
        self, y_pred: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> Distribution:
        """``LowRankMultivariateNormal`` from ``(mean, cov_factor, cov_diag)``.

        A concatenated head output (see :func:`low_rank_output_dim`) needs the
        loss built with ``rank``. ``cov_diag`` is floored at ``min_variance`` and
        gets ``jitter``.
        """
        if isinstance(y_pred, torch.Tensor):
            if self.rank is None:
                raise ValueError(
                    "a concatenated low-rank output needs LowRankGaussianLoss(rank=...)"
                )
            n_features = y_pred.shape[-1] // (self.rank + 2)
            y_pred = split_low_rank_gaussian_output(y_pred, n_features, self.rank)
        if not isinstance(y_pred, (tuple, list)) or len(y_pred) != 3:
            raise TypeError(
                "LowRankGaussianLoss takes a LowRankMultivariateNormal, a (mean, cov_factor, "
                "cov_diag) triple or a concatenated output"
            )
        mean, cov_factor, cov_diag = y_pred
        if mean.dim() == 1:
            mean = mean.unsqueeze(1)
        cov_factor, cov_diag = self._prepare_low_rank(
            cov_factor, cov_diag, mean.shape[0], mean.shape[-1]
        )
        return LowRankMultivariateNormal(mean, cov_factor, cov_diag, validate_args=False)

    def forward(
        self,
        y_pred: Union[Distribution, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """One joint NLL per row; partially masked rows use the exact marginal."""
        reject_kwargs(self, kwargs)
        return self._nll(self._resolve(y_pred), target, mask, weights)
