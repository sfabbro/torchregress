"""Inputs, draws and reductions shared by the metrics."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions import Empirical
from torchregress.distributions.pytree import _draw
from torchregress.utils.numerics import traced
from torchregress.utils.reduction import effective_weights, reduce_values
from torchregress.utils.validation import match_shape, to_tensor


def as_float(x: Any) -> Tensor:
    """``x`` as a floating tensor, keeping its precision."""
    t = to_tensor(x)
    return t if t.is_floating_point() else t.to(torch.get_default_dtype())


def point_pair(y_pred: Any, y_true: Any, mask: Any = None) -> tuple[Tensor, Tensor]:
    """Point predictions and targets of one shape and dtype, zero where ``mask`` is false."""
    if isinstance(y_pred, Distribution):
        raise TypeError("this metric scores point predictions: pass pred.mean, or a quantile")
    pred, true = as_float(y_pred), as_float(y_true)
    dtype = torch.promote_types(pred.dtype, true.dtype)
    pred = pred.to(dtype)
    true = match_shape(true.to(device=pred.device, dtype=dtype), pred.shape)
    if mask is not None:
        keep = effective_weights(true, mask) > 0
        pred, true = (torch.where(keep, t, 0.0) for t in (pred, true))
    if not traced():
        for name, t in (("y_pred", pred), ("y_true", true)):
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name} contains NaN or infinite values; mask= leaves them out")
    return pred, true


def draws_of(dist: Distribution, n_samples: int) -> Tensor:
    """Draws ``[S, *batch, *event]`` of ``dist``: its own for ``Empirical``, else sampled."""
    return dist.samples if isinstance(dist, Empirical) else _draw(dist, n_samples)


def _check_weights(weights: Any) -> None:
    if weights is not None and not traced():
        w = torch.as_tensor(weights)
        if not bool((torch.isfinite(w) & (w >= 0)).all()):
            raise ValueError("weights must be finite and non-negative")


def entry_weights(values: Tensor, mask: Any = None, weights: Any = None) -> Tensor:
    """Weight of each entry of ``values`` (0 where masked), after checking the weights."""
    _check_weights(weights)
    return effective_weights(values, mask, weights)


def reduce_scores(
    values: Tensor, *, mask: Any = None, weights: Any = None, reduction: str = "mean"
) -> Tensor:
    """Reduce per-entry scores as the losses do, after checking the weights."""
    _check_weights(weights)
    return reduce_values(values, mask, weights, reduction)
