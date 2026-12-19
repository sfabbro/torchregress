"""
Poisson regression loss functions.

This module provides specialized loss functions for count data regression based on
the Poisson distribution and its variants, which are appropriate for modeling:
- Count data (non-negative integers)
- Rate data (events per unit time/space)
- Rare event occurrences

For standard Poisson Negative Log-Likelihood, use WeightedPoissonNLLLoss
from the base module instead.
"""

from typing import Any, Optional, Union

import torch
import torch.nn as nn
from torch.distributions import Distribution, NegativeBinomial, Poisson

from ..distributions.families import ZeroInflatedPoisson
from ..distributions.masking import match_target
from ..utils.validation import _values_checked
from .base import DistributionLoss, reject_kwargs
from .loss_registry import register_regression_loss


@register_regression_loss("poisson_deviance")
class PoissonDevianceLoss(DistributionLoss):
    """
    Poisson Deviance loss function, also known as G-statistic.

    The deviance is a measure of goodness-of-fit for Poisson regression models,
    defined as the difference between the log-likelihood of a saturated model
    and the current model.

    Args:
        log_input: If True, input is log(λ) rather than λ. Default: True
        eps: Small constant for numerical stability. Default: 1e-8
        reduction: Specifies the reduction: 'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> loss_fn = PoissonDevianceLoss()
        >>> y_pred = torch.log(torch.tensor([1.0, 2.0, 3.0]))  # log(lambda)
        >>> target = torch.tensor([0.0, 1.0, 4.0])  # counts
        >>> loss_fn(y_pred, target)
        tensor(0.4859)
    """

    proper = True

    accepts = (Poisson,)

    def __init__(
        self,
        log_input: bool = True,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        self.log_input = log_input
        self.eps = eps

    def distribution(self, y_pred: torch.Tensor) -> Distribution:
        """``Poisson(rate)``, with ``rate = exp(y_pred)`` when ``log_input``."""
        # A3: clamp in log space before exponentiation to avoid overflow
        rate = torch.exp(y_pred.clamp(max=30.0)) if self.log_input else y_pred
        return Poisson(rate, validate_args=False)

    def forward(
        self,
        y_pred: Union[torch.Tensor, Distribution],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate Poisson deviance loss.

        Args:
            y_pred: A :class:`~torch.distributions.Poisson`, or predicted rates
                λ (log λ when ``log_input``) [batch_size, n_features]
            target: Ground truth count values [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional weights [batch_size, n_features]

        Returns:
            Poisson deviance loss value
        """
        reject_kwargs(self, kwargs)
        dist = self._resolve(y_pred)
        target = match_target(dist, target)
        if _values_checked() and torch.any(target < 0):
            raise ValueError("Target values must be non-negative for Poisson regression")
        rate = dist.rate
        # Poisson deviance: λ - y + y log(y/λ), with y log(y/λ) = 0 at y = 0.
        target_safe = torch.where(target > 0, target, torch.ones_like(target))
        term = target * torch.log(target_safe / (rate + self.eps))
        loss = rate - target + torch.where(target > 0, term, 0.0)
        return self._reduce(loss, mask, weights)


@register_regression_loss("poisson_likelihood_ratio")
class PoissonLikelihoodRatioLoss(DistributionLoss):
    """
    Poisson Likelihood Ratio Loss for binned data, also known as Baker-Cousins Loss.

    This implements the likelihood ratio test statistic for Poisson binned data
    as defined in the PDG Review of Statistics:

    -2ln(λ) = 2∑[λᵢ - nᵢ + nᵢln(nᵢ/λᵢ)]

    Where:
    - nᵢ are the observed counts (target)
    - λᵢ are the expected counts (predictions)
    - For nᵢ = 0, the term nᵢln(nᵢ/λᵢ) = 0, so the contribution is just 2λᵢ

    This loss is useful for:
    - Histogram fitting in physics
    - Maximum likelihood estimation with binned data
    - Goodness-of-fit testing for count data

    Args:
        log_input: If True, input is log(λ) rather than λ. Default: True
        eps: Small constant for numerical stability. Default: 1e-8
        reduction: Specifies the reduction: 'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> # For binned histogram data
        >>> loss_fn = PoissonLikelihoodRatioLoss(log_input=False)
        >>> y_pred = torch.tensor([10.0, 20.0, 15.0])  # expected counts
        >>> target = torch.tensor([12.0, 18.0, 14.0])  # observed counts
        >>> loss_fn(y_pred, target)
        tensor(0.2170)

    References
    ----------
    .. [1] Baker, S., & Cousins, R. D. (1984). Clarification of the use of chi-square
       and likelihood functions in fits to histograms.
       In *Nuclear Instruments and Methods in Physics Research*, 221(2), 437-442.
       https://doi.org/10.1016/0167-5087(84)90016-4
    """

    proper = True

    accepts = (Poisson,)

    def __init__(self, log_input: bool = True, eps: float = 1e-8, reduction: str = "mean") -> None:
        super().__init__(reduction=reduction)
        self.log_input = log_input
        self.eps = eps

    def distribution(self, y_pred: torch.Tensor) -> Distribution:
        """``Poisson(expected)``, with ``expected = exp(y_pred)`` when ``log_input``."""
        expected = torch.exp(y_pred.clamp(max=30.0)) if self.log_input else y_pred
        return Poisson(expected, validate_args=False)

    def forward(
        self,
        y_pred: Union[torch.Tensor, Distribution],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate Poisson likelihood ratio loss.

        Args:
            y_pred: A :class:`~torch.distributions.Poisson`, or expected counts
                λᵢ (log λᵢ when ``log_input``) [batch_size, n_features]
            target: Observed counts nᵢ [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional weights [batch_size, n_features]

        Returns:
            Poisson likelihood ratio statistic value
        """
        reject_kwargs(self, kwargs)
        dist = self._resolve(y_pred)
        target = match_target(dist, target)
        if _values_checked() and torch.any(target < 0):
            raise ValueError("Observed counts must be non-negative for Poisson statistics")
        expected = dist.rate + self.eps
        # 2 [λ - n + n log(n/λ)], with n log(n/λ) = 0 at n = 0.
        target_safe = torch.where(target > 0, target, torch.ones_like(target))
        term = 2.0 * target * torch.log(target_safe / expected)
        loss = 2.0 * (expected - target) + torch.where(target > 0, term, 0.0)
        return self._reduce(loss, mask, weights)


@register_regression_loss("zip")
class ZeroInflatedPoissonNLLLoss(DistributionLoss):
    """
    Zero-Inflated Poisson Negative Log-Likelihood.

    This loss is suitable for count data with excess zeros beyond what would
    be expected under a standard Poisson distribution.

    Args:
        log_input: If True, input is log(λ) rather than λ. Default: True
        eps: Small constant for numerical stability. Default: 1e-8
        reduction: Specifies the reduction: 'none' | 'mean' | 'sum'. Default: 'mean'

    ``pred`` is a :class:`~torchregress.distributions.ZeroInflatedPoisson` or a
    ``(rate, pi_logits)`` pair (zero-inflation logits, same shape as the target).

    Example:
        >>> loss_fn = ZeroInflatedPoissonNLLLoss()
        >>> y_pred = torch.tensor([1.0, 2.0, 3.0])  # lambda values
        >>> pi_logits = torch.tensor([-1.0, 0.0, 1.0])  # zero-inflation logits
        >>> target = torch.tensor([0.0, 0.0, 3.0])  # counts
        >>> loss_fn((y_pred, pi_logits), target)
        tensor(5.3438)

    References
    ----------
    .. [1] Lambert, D. (1992). Zero-Inflated Poisson Regression, with an
       Application to Defects in Manufacturing. Technometrics, 34(1), 1-14.
    """

    proper = True

    accepts = (ZeroInflatedPoisson,)

    def __init__(
        self,
        log_input: bool = True,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        self.log_input = log_input
        self.eps = eps

    def distribution(self, y_pred: tuple[torch.Tensor, torch.Tensor]) -> Distribution:
        """``ZeroInflatedPoisson`` from a packed ``(rate, pi_logits)`` pair.

        ``rate`` is log λ when ``log_input`` (clamped at 30 before ``exp``).
        """
        if not isinstance(y_pred, (tuple, list)) or len(y_pred) != 2:
            raise TypeError(
                "ZeroInflatedPoissonNLLLoss takes a ZeroInflatedPoisson or a (rate, pi_logits) pair"
            )
        rate, pi_logits = y_pred
        if rate.shape != pi_logits.shape:
            raise ValueError(
                f"rate shape {tuple(rate.shape)} must match pi_logits shape "
                f"{tuple(pi_logits.shape)}"
            )
        rate = torch.exp(rate.clamp(max=30.0)) if self.log_input else rate + self.eps
        return ZeroInflatedPoisson(rate, pi_logits, validate_args=False)

    def forward(
        self,
        y_pred: Union[tuple[torch.Tensor, torch.Tensor], Distribution],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate Zero-Inflated Poisson NLL loss.

        Args:
            y_pred: A :class:`~torchregress.distributions.ZeroInflatedPoisson`,
                or a ``(rate, pi_logits)`` pair [batch_size, n_features] each.
            target: Ground truth count values [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional weights [batch_size, n_features]

        Returns:
            Zero-inflated Poisson NLL loss value
        """
        reject_kwargs(self, kwargs)
        dist = self._resolve(y_pred)
        target = match_target(dist, target)
        if _values_checked() and torch.any(target < 0):
            raise ValueError("Target values must be non-negative for Poisson regression")
        return self._nll(dist, target, mask, weights)


@register_regression_loss("nbinom")
class NegativeBinomialNLLLoss(DistributionLoss):
    """
    This loss is suitable for overdispersed count data where variance > mean.
    The negative binomial distribution has parameters μ (mean) and θ (dispersion).

    Args:
        learn_theta: Whether to learn the dispersion parameter θ. Default: False
        eps: Small constant for numerical stability. Default: 1e-8
        min_theta: Minimum value for θ parameter. Default: 1e-6
        reduction: Specifies the reduction: 'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> loss_fn = NegativeBinomialNLLLoss(learn_theta=True)
        >>> y_pred = torch.tensor([1.0, 2.0, 3.0])  # mean values
        >>> target = torch.tensor([0.0, 3.0, 5.0])  # counts
        >>> loss_fn(y_pred, target)
        tensor(1.9443, grad_fn=<MeanBackward0>)
    """

    proper = True

    accepts = (NegativeBinomial,)

    def __init__(
        self,
        learn_theta: bool = False,
        eps: float = 1e-8,
        min_theta: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        self.eps = eps
        self.min_theta = min_theta
        self.learn_theta = learn_theta

        if learn_theta:
            # Initialize θ as a learnable parameter (using log parameterization for positivity)
            self.log_theta = nn.Parameter(torch.zeros(1))

    def distribution(
        self, y_pred: Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
    ) -> Distribution:
        """``NegativeBinomial`` with mean μ and dispersion θ.

        ``y_pred`` is μ (θ learned when ``learn_theta``, else 1) or a ``(μ, θ)``
        pair. In torch's parameterisation ``total_count = θ`` and
        ``logits = log(μ / θ)``.
        """
        theta: Optional[torch.Tensor] = None
        if isinstance(y_pred, (tuple, list)):
            y_pred, theta = y_pred
        # θ follows the input dtype (A-LOSS-014).
        dtype = y_pred.dtype if y_pred.is_floating_point() else torch.get_default_dtype()
        if self.learn_theta:
            if theta is not None:
                raise ValueError("pass θ in y_pred or set learn_theta, not both")
            theta_value = torch.exp(self.log_theta.to(dtype)).clamp(min=self.min_theta)
        elif theta is not None:
            theta_value = torch.as_tensor(theta, dtype=dtype, device=y_pred.device)
            theta_value = theta_value.clamp(min=self.min_theta)
        else:
            theta_value = torch.tensor(1.0, device=y_pred.device, dtype=dtype)
        mu = torch.clamp(y_pred, min=self.eps)
        theta_value = theta_value.expand_as(mu)
        logits = torch.log(mu) - torch.log(theta_value)
        return NegativeBinomial(total_count=theta_value, logits=logits, validate_args=False)

    def forward(
        self,
        y_pred: Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor], Distribution],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate Negative Binomial NLL loss.

        Args:
            y_pred: A :class:`~torch.distributions.NegativeBinomial`, predicted
                means μ [batch_size, n_features], or a ``(μ, θ)`` pair.
            target: Ground truth count values [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional weights [batch_size, n_features]

        Returns:
            Negative Binomial NLL loss value
        """
        reject_kwargs(self, kwargs)
        dist = self._resolve(y_pred)
        target = match_target(dist, target)
        if _values_checked() and torch.any(target < 0):
            raise ValueError("Target values must be non-negative for count regression")
        return self._nll(dist, target, mask, weights)
