"""
Utility functions for metrics calculations.
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar, cast

import torch
from torchmetrics import Metric

from torchregress.utils.tensor_ops import convert_to_tensor, ensure_batch_dim, float_dtype
from torchregress.utils.validation import validate_metric_inputs as validate_inputs
from torchregress.utils.validation import validate_sample_weight

__all__ = [
    "convert_to_tensor",
    "create_metric_result",
    "ensure_batch_dim",
    "float_dtype",
    "metric_state_list",
    "metric_state_tensor",
    "prepare_functional_metric",
    "reduce_scores",
    "score_parts",
    "validate_inputs",
    "validate_sample_weight",
]


def create_metric_result(result: Any, as_numpy: bool = False) -> Any:
    if isinstance(result, dict):
        converted: dict[str, Any] = {}
        for k, v in result.items():
            if isinstance(v, dict):
                converted[k] = create_metric_result(v, as_numpy=as_numpy)
            elif isinstance(v, torch.Tensor) and v.numel() == 1:
                converted[k] = float(v.item())
            elif isinstance(v, torch.Tensor) and as_numpy:
                converted[k] = v.detach().cpu().numpy()
            else:
                converted[k] = v
        return converted
    elif isinstance(result, torch.Tensor):
        if result.numel() == 1:
            return float(result.item())
        return result.detach().cpu().numpy() if as_numpy else result
    return result


T = TypeVar("T")
M = TypeVar("M", bound=Metric)


def prepare_functional_metric(metric: M, *inputs: Any) -> M:
    """Place a freshly built ``torchmetrics.Metric`` where its inputs live.

    Functional wrappers instantiate a ``Metric`` whose states are created on
    the CPU in float32.  Updating such a metric with CUDA and/or float64 tensors
    fails (device mismatch in the in-place state updates) or silently
    downcasts.  This moves ``metric`` (and any child metrics) to the device of
    the first tensor in ``inputs`` and sets every state to the promoted
    floating dtype of the inputs (:func:`float_dtype`) when that differs from the
    default dtype the states were created with.  Tensors nested in
    dicts/lists/tuples (e.g. ``{level: preds}``) are considered too.
    """
    tensors: list[torch.Tensor] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            tensors.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                _collect(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _collect(v)

    for item in inputs:
        _collect(item)

    if tensors:
        metric = metric.to(device=tensors[0].device)
    dtype = float_dtype(*tensors)
    if dtype != torch.get_default_dtype():
        # States are created in the default dtype; only convert when the inputs
        # differ (this also keeps integer counters exact in the common case).
        for module in metric.modules():
            # ``set_dtype`` is not propagated to child metrics by ``Module.type``.
            if isinstance(module, Metric):
                module.set_dtype(dtype)
    return metric


def metric_state_tensor(state: Any) -> torch.Tensor:
    """Cast a TorchMetrics state attribute to a tensor for mypy-friendly arithmetic."""
    return cast(torch.Tensor, state)


class _MetricStateListCaster:
    """Runtime-safe caster supporting plain and generic-style metric state list casting."""

    def __call__(self, state: Any) -> list[Any]:
        return cast(list[Any], state)

    def __getitem__(self, _item: Any) -> Callable[[Any], list[Any]]:
        # Enable generic-style runtime syntax used for typing readability.
        return self.__call__


metric_state_list = _MetricStateListCaster()


def _align(t: torch.Tensor, values: torch.Tensor, name: str) -> torch.Tensor:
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


def score_parts(
    values: torch.Tensor,
    mask: Any = None,
    weights: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-filled weighted scores and their effective weights (both shaped like ``values``).

    ``mask`` is boolean (``True`` = scored); ``weights`` are non-negative. Both
    align on the leading axes, so ``[N]`` weights apply to ``[N, D]`` scores.
    """
    eff = torch.ones_like(values)
    if mask is not None:
        m = _align(torch.as_tensor(mask).to(torch.bool), values, "mask")
        values = torch.where(m, values, torch.zeros_like(values))
        eff = eff * m.to(values.dtype)
    if weights is not None:
        w = _align(torch.as_tensor(weights).to(values.dtype), values, "weights")
        if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
            raise ValueError("weights must be finite and non-negative")
        eff = eff * w
    return values * eff, eff


def reduce_scores(
    values: torch.Tensor,
    *,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
) -> torch.Tensor:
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
    scored, eff = score_parts(values, mask, weights)
    if reduction == "none":
        return scored
    if reduction == "sum":
        return scored.sum()
    denom = eff.sum()
    return scored.sum() / torch.where(denom > 0, denom, torch.ones_like(denom))
