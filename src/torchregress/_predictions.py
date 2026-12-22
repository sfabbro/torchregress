"""What post-hoc objects ask of the predictions and targets they are given (private).

A calibrator, a conformal predictor or a test-time adapter takes a distribution or a tensor of
point predictions, one per row, and targets of the same shape. These helpers read shapes,
moments, quantiles and densities off them, with errors that name the caller (``who``).
"""

from __future__ import annotations

from typing import Any, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, TransformedDistribution

from .distributions._univariate import _quantile, is_discrete
from .distributions.pytree import _reference_tensor
from .utils.validation import match_shape

Prediction = Union[Distribution, Tensor]


def value_shape(pred: Prediction, who: str) -> torch.Size:
    """Shape of the targets that ``pred`` predicts: ``batch_shape + event_shape`` of a
    distribution (rows on the first batch axis), or the shape of a tensor of points."""
    if isinstance(pred, Distribution):
        if not pred.batch_shape:
            raise ValueError(
                f"{who} needs one prediction per row: a distribution with a batch axis, "
                f"got {type(pred).__name__} with batch shape ()"
            )
        return torch.Size(pred.batch_shape + pred.event_shape)
    shape = torch.as_tensor(pred).shape
    if not shape:
        raise ValueError(f"{who} needs one prediction per row, got a scalar")
    return shape


def device_of(pred: Prediction) -> torch.device:
    if isinstance(pred, Distribution):
        return _reference_tensor(pred).device
    return torch.as_tensor(pred).device


def target_like(y: Any, shape: torch.Size, device: torch.device, who: str) -> Tensor:
    """``y`` with the value shape of the predictions (``[n]`` and ``[n, 1]`` agree)."""
    target = torch.as_tensor(y, device=device)
    try:
        return match_shape(target, shape)
    except ValueError:
        raise ValueError(
            f"{who}: y has shape {tuple(target.shape)}, the predictions predict targets of "
            f"shape {tuple(shape)} (one per row)"
        ) from None


def rows2d(t: Tensor) -> Tensor:
    """``[n, ...] -> [n, k]``: the layout of the predictors' internal tensors."""
    return t.reshape(t.shape[0], -1)


def distribution(dist: Any, who: str) -> Distribution:
    """``dist``, refused if it is not a distribution."""
    if not isinstance(dist, Distribution):
        raise TypeError(
            f"{who} takes a torch.distributions.Distribution, got {type(dist).__name__}"
        )
    return dist


def _lacks(dist: Distribution, what: str, who: str) -> TypeError:
    hint = (
        ": for a change of units, propagate(AffineTransform(loc, scale), dist) keeps it"
        if isinstance(dist, TransformedDistribution)
        else ""
    )
    return TypeError(f"{who} needs the {what} of {type(dist).__name__}, which has none{hint}")


def center(pred: Prediction, who: str) -> Tensor:
    """Point predictions: a tensor as it is, or the mean of a distribution."""
    if isinstance(pred, Distribution):
        try:
            return pred.mean
        except NotImplementedError as err:
            raise _lacks(pred, "mean", who) from err
    return torch.as_tensor(pred)


def spread(dist: Distribution, who: str) -> Tensor:
    """Standard deviations."""
    try:
        return dist.stddev
    except NotImplementedError as err:
        raise _lacks(dist, "standard deviation", who) from err


def mean_and_variance(dist: Distribution, who: str) -> tuple[Tensor, Tensor]:
    distribution(dist, who)
    try:
        return dist.mean, dist.variance
    except NotImplementedError as err:
        raise _lacks(dist, "mean and variance", who) from err


def scalar_base(dist: Distribution) -> Distribution:
    """The distribution of one component of an ``Independent`` one."""
    while isinstance(dist, Independent):
        dist = dist.base_dist
    return dist


def continuous(dist: Distribution, who: str) -> None:
    """Refuse a discrete distribution, which calibration would take off its support."""
    base = scalar_base(distribution(dist, who))
    if is_discrete(base):
        raise TypeError(f"{who} needs a continuous distribution; {type(base).__name__} is discrete")


def quantile_at(dist: Distribution, level: Tensor) -> Tensor:
    """Per-element quantiles of a scalar-event (or ``Independent``) distribution at
    ``level``, which has its value shape."""
    base = scalar_base(dist)
    if base.event_shape:
        raise TypeError(f"quantiles need a scalar event, got {type(dist).__name__}")
    ref = _reference_tensor(base)
    q = _quantile(base, level.to(ref.dtype).reshape(base.batch_shape))
    return q.reshape(dist.batch_shape + dist.event_shape)


def seeded_draw(dist: Distribution) -> Tensor:
    """One draw per row under a fixed seed; the caller's random state is kept."""
    ref = _reference_tensor(dist)
    devices = [ref.device] if ref.device.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        return dist.sample()
