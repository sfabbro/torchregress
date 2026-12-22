"""The one reduction of losses and metrics: masks, weights and mean / sum / none."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def align(t: Any, values: Tensor, name: str) -> Tensor:
    """``t`` as a tensor of the shape of ``values``, aligned on the leading axes.

    ``[N]`` applies to every column of ``[N, D]``. Trailing axes that ``values`` does not
    have are collapsed: a mask holds where all its entries do, weights are averaged.
    """
    t = torch.as_tensor(t, device=values.device)
    if t.dim() > values.dim():
        t = t.flatten(values.dim())
        t = t.all(-1) if t.dtype == torch.bool else t.mean(-1)
    t = t.reshape(t.shape + (1,) * (values.dim() - t.dim()))
    try:
        return t.expand(values.shape)
    except RuntimeError:
        raise ValueError(
            f"{name} shape {tuple(t.shape)} does not fit values of shape {tuple(values.shape)}"
        ) from None


def effective_weights(values: Tensor, mask: Any = None, weights: Any = None) -> Tensor:
    """Weight of each entry of ``values``: ``weights`` (default 1), or 0 where ``mask`` is false."""
    eff = torch.ones_like(values)
    if weights is not None:
        eff = align(torch.as_tensor(weights, dtype=values.dtype), values, "weights")
    if mask is not None:
        eff = torch.where(align(torch.as_tensor(mask, dtype=torch.bool), values, "mask"), eff, 0.0)
    return eff


def reduce_values(
    values: Tensor, mask: Any = None, weights: Any = None, reduction: str = "mean"
) -> Tensor:
    r"""Reduce per-entry values :math:`\ell_i` with weights :math:`w_i` (0 where masked).

    ``"none"`` returns :math:`w_i \ell_i`, ``"sum"`` returns :math:`\sum_i w_i \ell_i` and
    ``"mean"`` returns :math:`\sum_i w_i \ell_i / \sum_i w_i`, or 0 when nothing counts.
    Entries of zero weight never contribute, whatever their value.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
    if mask is None and weights is None:
        if reduction == "none":
            return values
        return values.sum() if reduction == "sum" else values.mean()
    eff = effective_weights(values, mask, weights)
    weighted = torch.where(eff != 0, values, 0.0) * eff
    if reduction == "none":
        return weighted
    if reduction == "sum":
        return weighted.sum()
    total = eff.sum()
    return weighted.sum() / torch.where(total > 0, total, 1.0)
