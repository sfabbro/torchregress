"""Transformed-target losses for skewed or heteroscedastic targets."""

from __future__ import annotations

from typing import Any, Literal

from torch import Tensor

from ..utils.transform import TargetTransform, make_target_transform
from .base import RegressionLoss
from .loss_registry import register_regression_loss
from .utils_robust import huber_elementwise

BasePointLoss = Literal["mse", "mae", "huber"]


def _pointwise_error(
    y_pred: Tensor,
    target: Tensor,
    *,
    base_loss: BasePointLoss,
    delta: float,
) -> Tensor:
    residual = y_pred - target
    if base_loss == "mse":
        return residual.square()
    if base_loss == "mae":
        return residual.abs()
    if base_loss == "huber":
        # A11: delegate to the shared robust helper (was a local copy)
        return huber_elementwise(residual, delta)
    raise ValueError(f"Unsupported base_loss {base_loss!r}")


@register_regression_loss("transformed_target")
class TransformedTargetLoss(RegressionLoss):
    """Apply a target-space transform before computing a pointwise loss.

    ``transform`` is a :class:`~torchregress.utils.TargetTransform` or the name
    of one (``"identity"``, ``"log"``, ``"sqrt"``, ``"boxcox"``,
    ``"yeojohnson"``); extra keyword arguments (``eps``, ``lam``) go to
    :func:`~torchregress.utils.make_target_transform`.

    Example:
        >>> import torch
        >>> from torchregress.losses import TransformedTargetLoss
        >>> loss = TransformedTargetLoss("log", eps=1e-6, base_loss="huber")
        >>> y = torch.tensor([1.0, 10.0, 100.0])
        >>> float(loss(y, y))
        0.0
    """

    proper = True  # for the transformed target; None with base_loss='huber'

    def __init__(
        self,
        transform: str | TargetTransform = "identity",
        *,
        base_loss: BasePointLoss = "mse",
        delta: float = 1.0,
        reduction: str = "mean",
        **transform_kwargs: float,
    ) -> None:
        super().__init__(reduction=reduction)
        if isinstance(transform, str):
            self.transform_name = transform
            self.transform = make_target_transform(transform, **transform_kwargs)
        else:
            self.transform_name = type(transform).__name__
            self.transform = transform
        self.base_loss = base_loss
        self.proper = True if base_loss in ("mse", "mae") else None
        self.delta = delta

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        self._validate_inputs(y_pred, target, mask)
        y_pred_t = self.transform.forward(y_pred)
        target_t = self.transform.forward(target)
        loss = _pointwise_error(y_pred_t, target_t, base_loss=self.base_loss, delta=self.delta)
        return self._reduce(loss, mask, weights)

    def inverse(self, y_transformed: Tensor) -> Tensor:
        """Map transformed predictions back to the original target scale."""
        return self.transform.inverse(y_transformed)


__all__ = [
    "TransformedTargetLoss",
]
