"""Conformal training loss: a regression loss that owns a conformal predictor."""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import torch
from torch import Tensor

from ..conformal.predictors import CQR, UACQR, ConformalPredictor, SplitConformal
from .base import RegressionLoss
from .loss_registry import register_regression_loss


@register_regression_loss("conformal")
class ConformalLoss(RegressionLoss):
    """Conformal prediction loss with calibration and interval prediction.

    Combines a training loss with a conformal predictor.  Supports two
    training regimes:

    - ``split``: MSE loss (point prediction) + SplitConformal calibration.
    - ``cqr``: Pinball loss (quantile prediction) + CQR calibration.
    - ``uacqr``: Same training loss as ``cqr`` + :class:`UACQR` calibration
      (width-normalized scores).

    All composable features (normalized scores, Mondrian groups, covariate
    shift weighting) are available through the ``calibrate`` method.

    Args:
        method: ``'split'``, ``'cqr'``, or ``'uacqr'``.
        alpha: Miscoverage rate.
        reduction: Reduction for training loss.
        normalize_fn: Optional difficulty normalization (not used for ``'uacqr'``).
        uacqr_min_width: For ``method='uacqr'``, floor on predicted quantile width.
        uacqr_aggregation: For ``method='uacqr'``, ``\"mean\"`` or ``\"max\"`` across targets.

    Example:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import ConformalLoss
        >>> loss_fn = ConformalLoss(method="cqr", alpha=0.1)
        >>> y = torch.randn(200, 1)
        >>> pred = torch.cat([y - 1.0, y + 1.0], dim=-1)  # [lower, upper] quantiles
        >>> train_loss = loss_fn(pred, y)
        >>> loss_fn.calibrate(pred[:100], y[:100])
        >>> lower, upper = loss_fn.predict_interval(pred[100:])
        >>> lower.shape, bool((upper >= lower).all())
        (torch.Size([100, 1]), True)
    """

    proper = True  # trains with squared error or the pinball loss

    def __init__(
        self,
        method: str = "cqr",
        alpha: float = 0.1,
        reduction: str = "mean",
        normalize_fn: Optional[Callable[..., Tensor]] = None,
        *,
        uacqr_min_width: float = 1e-6,
        uacqr_aggregation: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        method = method.lower()
        if method not in ("split", "cqr", "uacqr"):
            raise ValueError(
                f"Unknown method: {method}. Supported methods: 'split', 'cqr', 'uacqr'"
            )
        self.method = method
        self.alpha = alpha

        # Create the underlying predictor
        self._predictor: ConformalPredictor
        if method == "cqr":
            self._predictor = CQR(alpha=alpha, normalize_fn=normalize_fn)
        elif method == "uacqr":
            if normalize_fn is not None:
                raise ValueError(
                    "normalize_fn is not supported for method='uacqr'; use UACQR directly."
                )
            self._predictor = UACQR(
                alpha=alpha,
                min_width=uacqr_min_width,
                aggregation=uacqr_aggregation,
            )
        else:
            self._predictor = SplitConformal(alpha=alpha, normalize_fn=normalize_fn)

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """Training loss (MSE for split, pinball for CQR)."""
        if self.method in ("cqr", "uacqr"):
            # See CQR._compute_scores: 1-D targets need a feature axis or
            # the subtraction against [N, n_feat] slices broadcasts wrongly.
            if target.dim() == 1 and y_pred.dim() > 1:
                target = target.unsqueeze(-1)
            n_feat = target.shape[-1] if target.dim() > 1 else 1
            if y_pred.shape[-1] != 2 * n_feat:
                raise ValueError(f"CQR expects y_pred shape [..., 2*features], got {y_pred.shape}")
            lower_pred = y_pred[..., :n_feat]
            upper_pred = y_pred[..., n_feat:]
            lower_q = self.alpha / 2
            upper_q = 1 - self.alpha / 2
            lower_err = target - lower_pred
            lower_loss = torch.maximum(lower_q * lower_err, (lower_q - 1) * lower_err)
            upper_err = target - upper_pred
            upper_loss = torch.maximum(upper_q * upper_err, (upper_q - 1) * upper_err)
            loss = lower_loss + upper_loss
        else:
            self._validate_inputs(y_pred, target, mask)
            loss = (y_pred - target) ** 2

        return self._reduce(loss, mask, weights)

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        *,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        """Calibrate the conformal predictor.

        Args:
            y_pred: Predictions on calibration set.
            target: True values.
            mask: Optional mask.
            groups: Optional Mondrian groups.
            weights: Optional importance weights.
            x: Optional features for normalized CP.
        """
        self._predictor.calibrate(y_pred, target, mask=mask, groups=groups, weights=weights, x=x)

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Predict intervals using the calibrated predictor.

        ``test_weights`` (optional) gives per-test-point weighted thresholds;
        see :meth:`ConformalPredictor.predict_interval`.  Bounds are infinite
        when the calibrated threshold is ``+inf``.
        """
        return self._predictor.predict_interval(
            y_pred, groups=groups, x=x, test_weights=test_weights
        )
