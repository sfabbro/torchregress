"""
Base loss functions and abstract classes for regression tasks.

This module provides the foundation classes for all loss functions
in the torchregress library. Each base class handles specific aspects
of regression losses:

- BaseLoss: Root base class defining common interfaces
- RegressionLoss: Standard regression loss functions
- DistributionLoss: Losses for probabilistic/distributional regression

All losses follow PyTorch conventions with forward methods expecting
inputs in the form of (y_pred, target, ...).
"""

import copy
from typing import Any, Callable, Optional, Tuple, Union, cast

import torch
import torch.nn as nn
from torch.distributions import Distribution, Independent

from ..distributions.crps import crps_closed_form, crps_from_draws
from ..distributions.masking import match_target, observed_log_prob
from ..utils.reduction import REDUCERS
from ..utils.validation import validate_reduction, validate_weights
from .loss_registry import register_regression_loss


def _broadcast_weights(weights: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Right-pad ``weights`` with singleton dims so it broadcasts to ``target_dim``."""
    if weights.dim() < target_dim:
        return weights.reshape(weights.shape + (1,) * (target_dim - weights.dim()))
    return weights


class BaseLoss(nn.Module):
    """
    Base class for all regression losses.

    This defines the common interface that all losses should implement,
    including reduction handling and weight application.

    Args:
        reduction: Specifies the reduction to apply to the output:
            'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> class MyLoss(BaseLoss):
        ...     def forward(self, y_pred, target, mask=None, weights=None):
        ...         return self._reduce(torch.abs(y_pred - target), mask, weights)
        >>> loss_fn = MyLoss(reduction='mean')
        >>> y_pred = torch.tensor([1.0, 2.0, 3.0])
        >>> target = torch.tensor([1.5, 1.5, 2.5])
        >>> loss_fn(y_pred, target)
        tensor(0.5000)

    Attributes:
        proper: Whether the loss is a proper scoring rule for what it predicts: ``True``
            when its expected value is minimised by the true predictive distribution
            (log score, CRPS) or, for a point or interval prediction, by the functional
            it targets (squared error for the mean, absolute error for the median,
            pinball loss for a quantile, interval score for a central interval); for a
            loss that detaches part of itself (:class:`BetaNLLLoss`), when the true
            distribution is where its gradient vanishes. ``False`` when that optimum is
            biased away from the target (weights that depend on the target value,
            smoothed targets, penalties on the predicted parameters); ``None`` when the
            loss targets no distribution or named functional (robust M-losses,
            penalties, representation and errors-in-variables objectives). A
            non-negative sum of proper losses is proper (Gneiting and Raftery 2007).
            The class attribute is the value at the default arguments; an instance
            reports its own.
    """

    proper: Optional[bool] = None

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    @property
    def reduction(self) -> str:
        return self._reduction

    @reduction.setter
    def reduction(self, value: str) -> None:
        self._reduction = validate_reduction(value)
        self._reducer: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor] = REDUCERS[
            self._reduction
        ]

    def forward(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Compute the loss.

        Args:
            y_pred: Predicted values
            target: Target values
            mask: Optional boolean mask for indicating valid values
            weights: Optional sample weights
            **kwargs: Additional arguments

        Returns:
            Loss value
        """
        raise NotImplementedError("Subclasses must implement forward method")

    def _reduce(
        self,
        loss: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply reduction to the loss tensor with support for masking and weighting.

        Parameters
        ----------
        loss : torch.Tensor
            Elementwise (e.g. ``[B, D]``) or per-sample (``[B]``) loss.
        mask : torch.Tensor, optional
            Boolean validity mask. A mask with more dims than ``loss`` is
            collapsed with ``all`` over the trailing dims (a partially masked
            row of a per-sample loss is dropped); a mask with fewer dims is
            broadcast over the trailing dims of ``loss``.
        weights : torch.Tensor, optional
            Non-negative weights. Weights with more dims than ``loss`` are
            averaged over the trailing dims (over the unmasked entries only
            when ``mask`` has the same shape as ``weights``); weights with
            fewer dims (e.g. per-sample ``[B]`` on a ``[B, D]`` loss) are
            broadcast over the trailing dims.

        Returns
        -------
        torch.Tensor
            ``loss`` reduced according to ``self.reduction``. Masked entries
            contribute exactly zero; ``'mean'`` divides by the number of
            unmasked elements, or by the sum of the (broadcast, masked)
            weights when ``weights`` is given.
        """
        feature_mask = mask
        # Collapse extra dims on mask when loss is lower-dimensional
        if mask is not None and mask.dim() > loss.dim():
            for _ in range(mask.dim() - loss.dim()):
                # ponytail: rows collapse via all(dim=-1); partial masks gate whole rows
                mask = mask.all(dim=-1)

        # Unified ZERO-FILL mask policy (A9): masked entries contribute exactly
        # zero, the tensor keeps its original shape under ``reduction='none'``,
        # and ``mean``/``sum`` divide by the number of unmasked elements
        mask_full: Optional[torch.Tensor] = None
        if mask is not None:
            mask_bool = mask.to(dtype=torch.bool, device=loss.device)
            pad_dims = (1,) * (loss.dim() - mask_bool.dim())
            mask_full = mask_bool.reshape(mask_bool.shape + pad_dims).expand(loss.shape)
            # torch.where (not ``* mask``): masked entries may hold NaN/Inf
            # from upstream math and 0 * NaN would propagate.
            loss = torch.where(mask_full, loss, torch.zeros_like(loss))

        if weights is not None:
            # Collapse weights that carry more dims than the loss (e.g. [B, D]
            # weights on a per-sample [B] loss) by AVERAGING over the trailing
            # dims -- over the unmasked entries when the original mask resolves
            # them (A9). Rows gated off by the mask are zeroed below anyway.
            if weights.dim() > loss.dim():
                trailing = tuple(range(loss.dim(), weights.dim()))
                if feature_mask is not None and feature_mask.shape == weights.shape:
                    valid = feature_mask.to(dtype=torch.bool, device=weights.device)
                    w_valid = torch.where(valid, weights, torch.zeros_like(weights))
                    count = valid.sum(dim=trailing).to(weights.dtype).clamp_min(1)
                    weights = w_valid.sum(dim=trailing) / count
                else:
                    weights = weights.mean(dim=trailing)
            weights = _broadcast_weights(weights, loss.dim())
            if mask_full is not None:
                # Broadcast lower-rank weights (e.g. per-sample [B] on a
                # [B, D] loss) to the loss shape BEFORE masking, so masked
                # elements drop out of the weight sum used by 'mean'.
                weights = torch.where(
                    mask_full, weights, torch.zeros((), dtype=weights.dtype, device=weights.device)
                )

        if self._reduction == "none":
            return loss * weights if weights is not None else loss

        total = (loss * weights).sum() if weights is not None else loss.sum()
        if self._reduction == "sum":
            return total

        # 'mean'
        if weights is not None:
            # TR-COR-01: sample weights broadcast over trailing dims, so the
            # denominator must count every weighted element (all-ones weights
            # must never change the scale vs. the unweighted mean).
            w_sum = weights.expand_as(loss).sum()
            denom = torch.where(w_sum > 0, w_sum, torch.ones_like(w_sum))
        elif mask_full is not None:
            count = mask_full.sum().to(loss.dtype)
            denom = torch.where(count > 0, count, torch.ones_like(count))
        else:
            return loss.mean()
        return total / denom

    def _validate_inputs(
        self, y_pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> None:
        """Validate that y_pred, target, and mask shapes are compatible."""
        if target.shape != y_pred.shape:
            raise ValueError(f"target shape {target.shape} must match y_pred shape {y_pred.shape}")
        if mask is not None and mask.shape != target.shape:
            raise ValueError(f"Mask shape {mask.shape} must match target shape {target.shape}")


class RegressionLoss(BaseLoss):
    """
    Base class for regression losses.

    This extends BaseLoss with additional functionality specific
    to regression tasks. All implementations should override forward()
    with the PyTorch standard parameter ordering (y_pred, target).

    Args:
        reduction: Specifies the reduction to apply to the output:
            'none' | 'mean' | 'sum'. Default: 'mean'

    Example:
        >>> class L1Loss(RegressionLoss):
        ...     def forward(self, y_pred, target, mask=None, weights=None):
        ...         self._validate_inputs(y_pred, target, mask)
        ...         loss = torch.abs(y_pred - target)
        ...         return self._reduce(loss, mask, weights)
        >>> loss_fn = L1Loss()
        >>> y_pred = torch.tensor([1.0, 2.0, 3.0])
        >>> target = torch.tensor([0.0, 2.0, 3.0])
        >>> loss_fn(y_pred, target)
        tensor(0.3333)
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__(reduction)

    def forward(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate regression loss.

        Args:
            y_pred: Predicted values
            target: Ground truth target values
            mask: Optional boolean mask for indicating valid values
            weights: Optional sample weights

        Returns:
            Loss value according to the specified reduction
        """
        raise NotImplementedError("Subclasses must implement this method")


def reject_kwargs(loss: Any, kwargs: dict) -> None:
    """Refuse extra keywords: distribution parameters travel in ``y_pred`` since 0.6."""
    if kwargs:
        raise TypeError(
            f"{type(loss).__name__}() got unexpected keyword argument(s) {sorted(kwargs)}; "
            "pass every distribution parameter in y_pred (a torch Distribution or the "
            "packed tuple, e.g. (mean, covariance))"
        )


class DistributionLoss(BaseLoss):
    """
    Base class for losses of predictive distributions.

    ``loss(pred, target, mask=None, weights=None)`` takes ``pred`` as either a
    :class:`torch.distributions.Distribution` or the loss's packed head output
    (a tensor or tuple). The packed form is turned into the same distribution by
    :meth:`distribution`, so both forms run one code path. Floors such as
    ``min_variance`` apply to the packed form only: a distribution you build is
    scored as given.

    Subclasses set ``accepts`` (the distribution types they score; empty means
    any type) and implement :meth:`distribution` for their packed form.

    Shapes: ``target`` matches ``dist.batch_shape + dist.event_shape`` and the
    unreduced loss has shape ``dist.batch_shape``. For a vector event (joint
    targets), a partially masked row is scored by the exact marginal of its
    observed entries; see :func:`torchregress.distributions.masking.observed_log_prob`.

    Args:
        reduction: ``'none'`` | ``'mean'`` | ``'sum'``. Default: ``'mean'``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.losses import GaussianNLLLoss
        >>> loss_fn = GaussianNLLLoss()
        >>> mean, log_var = torch.zeros(4), torch.zeros(4)
        >>> a = loss_fn((mean, log_var), torch.zeros(4))  # packed head output
        >>> b = loss_fn(Normal(mean, log_var.exp().sqrt()), torch.zeros(4))  # distribution
        >>> torch.allclose(a, b)
        True
    """

    accepts: Tuple[type, ...] = ()

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__(reduction)

    def distribution(self, y_pred: Any) -> Distribution:
        """The predictive distribution encoded by a packed head output ``y_pred``."""
        raise NotImplementedError(f"{type(self).__name__} has no packed form; pass a Distribution")

    def _resolve(self, pred: Any) -> Distribution:
        """``pred`` as a distribution: checked against ``accepts`` or built from packed output."""
        if isinstance(pred, Distribution):
            if self.accepts:
                base = pred.base_dist if isinstance(pred, Independent) else pred
                if not isinstance(base, self.accepts):
                    names = ", ".join(t.__name__ for t in self.accepts)
                    raise TypeError(
                        f"{type(self).__name__} scores {names} predictions, got "
                        f"{type(pred).__name__}; use DistributionNLLLoss for any distribution"
                    )
            return pred
        return self.distribution(pred)

    def _reduce_rows(
        self,
        loss: torch.Tensor,
        mask: Optional[torch.Tensor],
        row_mask: Optional[torch.Tensor],
        weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Reduce a per-row loss after a partial-mask marginal.

        ``[B, D]`` weights average over each row's observed entries.
        """
        if (
            weights is not None
            and mask is not None
            and row_mask is not None
            and weights.dim() > loss.dim()
            and weights.shape == mask.shape
        ):
            valid = mask.to(dtype=torch.bool, device=weights.device)
            w_valid = torch.where(valid, weights, torch.zeros_like(weights))
            weights = w_valid.sum(dim=-1) / valid.sum(dim=-1).clamp_min(1).to(weights.dtype)
        return self._reduce(loss, row_mask, weights)

    def _nll(
        self,
        dist: Distribution,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reduced negative log density of ``target`` under ``dist``."""
        log_prob, row_mask = observed_log_prob(dist, target, mask)
        return self._reduce_rows(-log_prob, mask, row_mask, weights)

    def forward(
        self,
        y_pred: Any,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Negative log-likelihood of ``target`` under ``y_pred``.

        Args:
            y_pred: A :class:`~torch.distributions.Distribution` or the packed head output.
            target: Observations, shaped ``batch_shape + event_shape``.
            mask: Optional boolean validity mask (``True`` = observed).
            weights: Optional non-negative per-sample or per-element weights.

        Returns:
            The loss, reduced according to ``reduction``.
        """
        reject_kwargs(self, kwargs)
        return self._nll(self._resolve(y_pred), target, mask, weights)


class DistributionNLLLoss(DistributionLoss):
    """
    Negative log-likelihood ``-dist.log_prob(target)`` of any distribution.

    Takes any :class:`torch.distributions.Distribution`, including mixtures,
    transformed distributions, those in :mod:`torchregress.distributions` and
    your own subclasses. Masks and weights follow :class:`DistributionLoss`.

    Example:
        >>> import torch
        >>> from torch.distributions import Categorical, MixtureSameFamily, Normal
        >>> from torchregress.losses import DistributionNLLLoss
        >>> comp = Normal(torch.tensor([[-1.0, 1.0]]).expand(3, 2), torch.ones(3, 2))
        >>> mix = MixtureSameFamily(Categorical(logits=torch.zeros(3, 2)), comp)
        >>> DistributionNLLLoss()(mix, torch.zeros(3))
        tensor(1.4189)
    """

    proper = True

    def distribution(self, y_pred: Any) -> Distribution:
        raise TypeError(
            f"DistributionNLLLoss needs a torch Distribution, got {type(y_pred).__name__}"
        )


@register_regression_loss("crps")
class CRPSLoss(DistributionLoss):
    """
    Continuous ranked probability score of a univariate predictive distribution.

    Uses the closed form registered for the distribution type
    (:func:`torchregress.distributions.register_crps`: Normal, Laplace,
    Student-t, Normal mixtures, :class:`~torchregress.distributions.Empirical`,
    :class:`~torchregress.distributions.QuantileDistribution`). Other types need
    ``n_samples``: the fair sample estimator on ``n_samples`` reparameterised
    draws. Without it they raise; there is no silent fallback.

    Args:
        n_samples: Draws for types without a closed form. Default ``None``.
        reduction: ``'none'`` | ``'mean'`` | ``'sum'``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.losses import CRPSLoss
        >>> CRPSLoss()(Normal(torch.zeros(2), torch.ones(2)), torch.zeros(2))
        tensor(0.2337)
    """

    proper = True

    def __init__(self, n_samples: Optional[int] = None, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.n_samples = n_samples

    def distribution(self, y_pred: Any) -> Distribution:
        raise TypeError(f"CRPSLoss needs a torch Distribution, got {type(y_pred).__name__}")

    def forward(
        self,
        y_pred: Any,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        reject_kwargs(self, kwargs)
        dist = self._resolve(y_pred)
        target = match_target(dist, target)
        if mask is not None:
            target = torch.where(mask.to(torch.bool), target, torch.zeros_like(target))
        score = crps_closed_form(dist, target)
        if score is None:
            if self.n_samples is None:
                raise NotImplementedError(
                    f"no closed-form CRPS for {type(dist).__name__}; pass n_samples="
                )
            score = crps_from_draws(dist, target, self.n_samples)
        return self._reduce(score, mask, weights)


class WeightedLossWrapper(BaseLoss):
    """
    Wrapper for PyTorch loss functions to add masking and weighting support.

    This allows standard PyTorch losses to be used with the same interfaces
    as TorchRegression losses, including mask and weight support.

    Args:
        loss_fn: PyTorch loss function class (nn.Module) or instance
        reduction: Specifies the reduction to apply to the output. Pass ``None``
            (default) to inherit the wrapped loss's currently-configured
            reduction; pass an explicit value (``'mean'`` | ``'sum'`` |
            ``'none'``) to override it. This restores
            previously-silently-dropped behavior for callers that constructed
            the torch loss with a non-default ``reduction`` (e.g.
            ``WeightedLossWrapper(nn.MSELoss(reduction='sum'))``).
        **kwargs: Additional arguments to pass to the loss function

    Example:
        >>> import torch.nn.functional as F
        >>> mse_loss = WeightedLossWrapper(nn.MSELoss)
        >>> y_pred = torch.tensor([1.0, 2.0, 3.0])
        >>> target = torch.tensor([0.0, 2.0, 4.0])
        >>> mse_loss(y_pred, target)
        tensor(0.6667)
    """

    proper = None  # wraps any loss

    def __init__(
        self,
        loss_fn: Union[Callable, nn.Module],
        reduction: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(reduction="none")  # We'll handle reduction ourselves

        # Capture the wrapped loss's already-configured reduction before we
        # mutate the inner tensor to ``"none"`` (necessary so the wrapper can
        # compute per-element weighted reductions). When the user passes a
        # class, there is no prior setting and we fall back to ``"mean"``.
        if isinstance(loss_fn, type):
            inferred_reduction: Optional[str] = "mean"
        else:
            inferred_reduction = getattr(loss_fn, "reduction", None)
            if not isinstance(inferred_reduction, str):
                inferred_reduction = "mean"

        # Handle both class and instance cases
        if isinstance(loss_fn, type):
            # It's a class, instantiate it with reduction='none'
            kwargs["reduction"] = "none"
            self.torch_loss = loss_fn(**kwargs)
        else:
            # It's already an instance. Deep-copy it (A9) so forcing the
            # internal ``reduction='none'`` never mutates the caller's object.
            self.torch_loss = copy.deepcopy(loss_fn)
            if hasattr(self.torch_loss, "reduction"):
                setattr(self.torch_loss, "reduction", "none")

        # Honour an explicit caller override; otherwise preserve the wrapped
        # loss's previously-configured reduction (e.g. ``nn.MSELoss(reduction='sum')``).
        # Previously this always fell back to ``"mean"``, silently dropping the
        # wrapper user's configured reduction.
        if reduction is None:
            self.reduction = validate_reduction(inferred_reduction or "mean")
        else:
            self.reduction = validate_reduction(reduction)

    def forward(
        self,
        y_pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate loss using the wrapped PyTorch loss function.

        Args:
            y_pred: Predicted values
            target: Ground truth target values
            mask: Optional boolean mask for indicating valid values
            weights: Optional sample weights

        Returns:
            Loss value according to the specified reduction
        """
        # Validate inputs
        self._validate_inputs(y_pred, target, mask)

        # Validate weights if provided
        if weights is not None:
            weights = validate_weights(weights, target.shape[0])

        # PyTorch losses already expect (y_pred, target) order
        loss = self.torch_loss(y_pred, target)

        # Handle weights and reduction with mask
        return self._reduce(loss, mask, weights)


class WeightedCrossEntropyLoss(BaseLoss):
    """
    Weighted wrapper for torch.nn.CrossEntropyLoss with mask support.

    This wrapper supports class-index targets and per-sample weights.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import WeightedCrossEntropyLoss
        >>> loss = WeightedCrossEntropyLoss()
        >>> loss(torch.randn(8, 3), torch.randint(0, 3, (8,)), weights=torch.ones(8)).shape
        torch.Size([])
    """

    proper = True

    def __init__(self, reduction: str = "mean", **kwargs: Any) -> None:
        super().__init__(reduction="none")
        base_kwargs = dict(kwargs)
        self.torch_loss = nn.CrossEntropyLoss(reduction="none", **base_kwargs)
        self._torch_loss_mean = nn.CrossEntropyLoss(reduction="mean", **base_kwargs)
        self._torch_loss_sum = nn.CrossEntropyLoss(reduction="sum", **base_kwargs)
        self.reduction = validate_reduction(reduction)

    def _validate_classification_inputs(
        self, y_pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> None:
        if y_pred.dim() < 2:
            raise ValueError("y_pred must have at least 2 dimensions for classification losses")

        expected_target_shape = (y_pred.shape[0], *y_pred.shape[2:])
        if target.shape != expected_target_shape:
            raise ValueError(
                f"target shape {target.shape} must match y_pred shape {expected_target_shape} "
                "for class-index targets"
            )

        if mask is not None and mask.shape != target.shape:
            raise ValueError(f"Mask shape {mask.shape} must match target shape {target.shape}")

    def forward(
        self,
        y_pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._validate_classification_inputs(y_pred, target, mask)

        if weights is not None:
            weights = validate_weights(weights, y_pred.shape[0])

        # Keep exact native semantics when no torchregress-specific mask/weight
        # behavior is requested.
        if mask is None and weights is None:
            if self.reduction == "mean":
                return cast(torch.Tensor, self._torch_loss_mean(y_pred, target))
            if self.reduction == "sum":
                return cast(torch.Tensor, self._torch_loss_sum(y_pred, target))

        loss = self.torch_loss(y_pred, target)
        return self._reduce(loss, mask, weights)


class WeightedNLLLoss(BaseLoss):
    """
    Weighted wrapper for torch.nn.NLLLoss with mask support.

    This wrapper supports class-index targets and per-sample weights.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import WeightedNLLLoss
        >>> loss = WeightedNLLLoss()
        >>> log_probs = torch.log_softmax(torch.randn(8, 3), dim=-1)
        >>> loss(log_probs, torch.randint(0, 3, (8,))).shape
        torch.Size([])
    """

    proper = True

    def __init__(self, reduction: str = "mean", **kwargs: Any) -> None:
        super().__init__(reduction="none")
        base_kwargs = dict(kwargs)
        self.torch_loss = nn.NLLLoss(reduction="none", **base_kwargs)
        self._torch_loss_mean = nn.NLLLoss(reduction="mean", **base_kwargs)
        self._torch_loss_sum = nn.NLLLoss(reduction="sum", **base_kwargs)
        self.reduction = validate_reduction(reduction)

    def _validate_classification_inputs(
        self, y_pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> None:
        if y_pred.dim() < 2:
            raise ValueError("y_pred must have at least 2 dimensions for classification losses")

        expected_target_shape = (y_pred.shape[0], *y_pred.shape[2:])
        if target.shape != expected_target_shape:
            raise ValueError(
                f"target shape {target.shape} must match y_pred shape {expected_target_shape} "
                "for class-index targets"
            )

        if mask is not None and mask.shape != target.shape:
            raise ValueError(f"Mask shape {mask.shape} must match target shape {target.shape}")

    def forward(
        self,
        y_pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        self._validate_classification_inputs(y_pred, target, mask)

        if weights is not None:
            weights = validate_weights(weights, y_pred.shape[0])

        # Keep exact native semantics when no torchregress-specific mask/weight
        # behavior is requested.
        if mask is None and weights is None:
            if self.reduction == "mean":
                return cast(torch.Tensor, self._torch_loss_mean(y_pred, target))
            if self.reduction == "sum":
                return cast(torch.Tensor, self._torch_loss_sum(y_pred, target))

        loss = self.torch_loss(y_pred, target)
        return self._reduce(loss, mask, weights)


# ponytail: thin wrappers kept for backward compat.
@register_regression_loss("mse")
class WeightedMSELoss(WeightedLossWrapper):
    proper = True

    def __init__(self, reduction: str = "mean", **kwargs: Any) -> None:
        super().__init__(nn.MSELoss, reduction=reduction, **kwargs)


@register_regression_loss("l1")
@register_regression_loss("mae")
class WeightedL1Loss(WeightedLossWrapper):
    proper = True

    def __init__(self, reduction: str = "mean", **kwargs: Any) -> None:
        super().__init__(nn.L1Loss, reduction=reduction, **kwargs)


@register_regression_loss("huber")
class WeightedHuberLoss(WeightedLossWrapper):
    proper = None  # a robust M-loss

    def __init__(self, reduction: str = "mean", **kwargs: Any) -> None:
        super().__init__(nn.HuberLoss, reduction=reduction, **kwargs)
