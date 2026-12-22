"""Inputs, draws and reductions shared by the metrics."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions import Empirical
from torchregress.distributions.masking import match_target
from torchregress.distributions.pytree import _reference_tensor
from torchregress.utils.validation import _values_checked


def as_float(x: Any) -> Tensor:
    """``x`` as a floating tensor, keeping its precision."""
    t = torch.as_tensor(x)
    return t if t.is_floating_point() else t.to(torch.get_default_dtype())


def _align(t: Any, values: Tensor, name: str) -> Tensor:
    """Give ``t`` the shape of ``values``, aligning leading axes (``[N]`` on ``[N, D]``)."""
    t = torch.as_tensor(t, device=values.device)
    if t.dim() < values.dim():
        t = t.reshape(t.shape + (1,) * (values.dim() - t.dim()))
    try:
        return t.expand(values.shape)
    except RuntimeError:
        raise ValueError(
            f"{name} shape {tuple(t.shape)} does not fit scores of shape {tuple(values.shape)}"
        ) from None


def point_pair(y_pred: Any, y_true: Any, mask: Any = None) -> tuple[Tensor, Tensor]:
    """Point predictions and targets of one shape and dtype, zero where ``mask`` is false.

    ``[N]`` and ``[N, 1]`` match; any other difference raises, because broadcasting
    ``[N, 1]`` against ``[N]`` would score every prediction on every target.
    """
    if isinstance(y_pred, Distribution):
        raise TypeError("this metric scores point predictions: pass pred.mean, or a quantile")
    pred, true = as_float(y_pred), as_float(y_true)
    dtype = torch.promote_types(pred.dtype, true.dtype)
    pred, true = pred.to(dtype), true.to(device=pred.device, dtype=dtype)
    if true.shape == pred.shape + (1,):
        true = true.squeeze(-1)
    elif pred.shape == true.shape + (1,):
        true = true.unsqueeze(-1)
    elif pred.shape != true.shape:
        raise ValueError(
            f"y_pred has shape {tuple(pred.shape)} but y_true has shape {tuple(true.shape)}"
        )
    if mask is not None:
        keep = _align(torch.as_tensor(mask).to(torch.bool), true, "mask")
        pred, true = (torch.where(keep, t, torch.zeros_like(t)) for t in (pred, true))
    if _values_checked():
        for name, t in (("y_pred", pred), ("y_true", true)):
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name} contains NaN or infinite values; mask= leaves them out")
    return pred, true


def as_dist(pred: Any, what: str) -> Distribution:
    """``pred``, checked to be a distribution."""
    if isinstance(pred, Distribution):
        return pred
    raise TypeError(
        f"{what} needs a torch.distributions.Distribution, got {type(pred).__name__}. "
        "Wrap draws in Empirical(samples), quantiles in QuantileDistribution(levels, "
        "values), a Gaussian head in Normal(mean, std)."
    )


def as_target(dist: Distribution, y_true: Any) -> Tensor:
    """``y_true`` in the dtype, on the device and in the shape that ``dist`` scores."""
    ref = dist.samples if isinstance(dist, Empirical) else _reference_tensor(dist)
    return match_target(dist, torch.as_tensor(y_true).to(device=ref.device, dtype=ref.dtype))


def draws_of(dist: Distribution, n_samples: Optional[int], what: str) -> Tensor:
    """Draws ``[S, *batch, *event]`` of ``dist``: its own for ``Empirical``, else sampled."""
    if isinstance(dist, Empirical):
        return dist.samples
    if n_samples is None:
        raise NotImplementedError(
            f"{what} of {type(dist).__name__} is estimated from draws; pass n_samples= "
            "or score an Empirical"
        )
    sample = dist.rsample if dist.has_rsample else dist.sample
    return sample(torch.Size([n_samples]))


def effective_weights(values: Tensor, mask: Any = None, weights: Any = None) -> Tensor:
    """Weight of each entry of ``values``: ``weights`` where ``mask`` is true, else 0.

    Both align on the leading axes, so ``[N]`` weights apply to ``[N, D]`` scores.
    """
    eff = torch.ones_like(values)
    if mask is not None:
        eff = eff * _align(torch.as_tensor(mask).to(torch.bool), values, "mask").to(eff.dtype)
    if weights is not None:
        w = _align(torch.as_tensor(weights).to(values.dtype), values, "weights")
        if _values_checked() and not bool((torch.isfinite(w) & (w >= 0)).all()):
            raise ValueError("weights must be finite and non-negative")
        eff = eff * w
    return eff


def reduce_scores(
    values: Tensor, *, mask: Any = None, weights: Any = None, reduction: str = "mean"
) -> Tensor:
    """Reduce per-entry scores with the loss convention.

    ``"none"`` returns the zero-filled weighted scores, ``"sum"`` their sum and
    ``"mean"`` the sum divided by the total effective weight (the number of
    unmasked entries without weights; 0 when nothing is scored).
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
    if mask is None and weights is None:
        if reduction == "none":
            return values
        return values.sum() if reduction == "sum" else values.mean()
    eff = effective_weights(values, mask, weights)
    scored = torch.where(eff > 0, values, torch.zeros_like(values)) * eff
    if reduction == "none":
        return scored
    if reduction == "sum":
        return scored.sum()
    denom = eff.sum()
    return scored.sum() / torch.where(denom > 0, denom, torch.ones_like(denom))
