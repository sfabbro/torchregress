r"""What the conformal predictors return when called (private).

A conformal predictor called on predictions returns a distribution whose central
:math:`1 - \alpha` interval is the conformal set, row by row (per component for vector
targets): the input distribution mapped by the increasing affine map that sends its own
central interval onto the conformal one. Location-scale families stay in their family.
A tensor of point predictions stands for the point plus the law of the calibration
residuals, symmetrised (the conformal predictive distribution of the absolute residual
score, Vovk et al. 2019), so a point model gets a distribution as well.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal

from torchregress.distributions._affine import onto
from torchregress.distributions._recalibrated import Knots, Recalibrated, pit_map
from torchregress.distributions._special import _icdf_by_bisection
from torchregress.distributions.intervals import _LEVEL_ATTR, interval
from torchregress.distributions.operators import _cdf
from torchregress.distributions.pytree import _reference_tensor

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
    if target.numel() != math.prod(shape) or (target.dim() and target.shape[0] != shape[0]):
        raise ValueError(
            f"{who}: y has shape {tuple(target.shape)}, the predictions predict targets of "
            f"shape {tuple(shape)} (one per row)"
        )
    return target.reshape(shape)


def rows2d(t: Tensor) -> Tensor:
    """``[n, ...] -> [n, k]``: the layout of the predictors' internal tensors."""
    return t.reshape(t.shape[0], -1)


def center(pred: Prediction, who: str) -> Tensor:
    """Point predictions: a tensor as it is, or the mean of a distribution."""
    if isinstance(pred, Distribution):
        try:
            return pred.mean
        except NotImplementedError as err:
            raise TypeError(
                f"{who} needs the mean of {type(pred).__name__}, which has none"
            ) from err
    return torch.as_tensor(pred)


def spread(dist: Distribution, who: str) -> Tensor:
    try:
        return dist.stddev
    except NotImplementedError as err:
        raise TypeError(
            f"{who} needs the standard deviation of {type(dist).__name__}, which has none"
        ) from err


def scalar_base(dist: Distribution) -> Distribution:
    base = dist
    while isinstance(base, Independent):
        base = base.base_dist
    return base


def quantile_at(dist: Distribution, level: Tensor) -> Tensor:
    """Per-element quantiles of a scalar-event (or ``Independent``) distribution at
    ``level``, which has its value shape; bisection on the CDF without ``icdf``."""
    base = scalar_base(dist)
    if base.event_shape:
        raise TypeError(f"quantiles need a scalar event, got {type(dist).__name__}")
    ref = _reference_tensor(base)
    level = level.to(ref.dtype).reshape(base.batch_shape)
    try:
        q = base.icdf(level)
    except NotImplementedError:
        q = _icdf_by_bisection(base, level, cdf=lambda x: _cdf(base, x))
    return q.reshape(dist.batch_shape + dist.event_shape)


def continuous(dist: Distribution, who: str) -> None:
    base = scalar_base(dist)
    try:
        discrete = bool(getattr(base.support, "is_discrete", False))
    except NotImplementedError:
        discrete = False
    if discrete:
        raise TypeError(f"{who} needs a continuous distribution; {type(base).__name__} is discrete")


class ResidualLaw:
    """The calibration residuals of point predictions, symmetrised, per component.

    The law of ``|y - yhat|`` with a random sign: a ``Normal(0, s)`` reference
    recalibrated through its PIT values, so it keeps a density and finite moments, and
    at most 512 knots whatever the number of calibration rows.
    """

    def __init__(self, maps: tuple[Knots, ...], scale: Tensor) -> None:
        self.maps = maps
        self.scale = scale

    @classmethod
    def fit(cls, point: Tensor, target: Tensor) -> ResidualLaw:
        r = (target.detach() - point.detach()).reshape(point.shape[0], -1).double()
        scale = r.square().mean(0).sqrt()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        z = r.abs() / scale
        u = torch.special.ndtr(torch.cat([z, -z], 0))
        return cls(tuple(pit_map(u[:, j]) for j in range(r.shape[1])), scale)

    def distribution(self, point: Tensor, who: str) -> Distribution:
        point = torch.as_tensor(point)
        trailing = point.shape[1:]
        d = math.prod(trailing)
        if d != len(self.maps):
            raise ValueError(
                f"{who} was fitted on {len(self.maps)} targets per row, got predictions "
                f"of shape {tuple(point.shape)}"
            )
        dtype = point.dtype if point.is_floating_point() else torch.get_default_dtype()
        point = point.to(dtype)
        scale = self.scale.to(device=point.device, dtype=dtype).reshape(trailing)
        cell = torch.arange(d, device=point.device).reshape(trailing)
        reference = Normal(point, scale.expand(point.shape), validate_args=False)
        return Recalibrated(reference, self.maps, cell.expand(point.shape))


def rows_needed(alpha: float) -> int:
    """Fewest calibration rows whose split-conformal threshold is finite at ``alpha``:
    the smallest ``n`` with ``ceil((n + 1)(1 - alpha)) <= n``."""
    n = max(1, int((1.0 - alpha) / alpha) - 2)
    while math.ceil((n + 1) * (1.0 - alpha)) > n:
        n += 1
    return n


def require_finite(q_hat: Any, alpha: float, n: int, who: str, weighted: bool) -> None:
    """Raise when a calibrated threshold is infinite: every set would be the whole line."""
    hint = (
        "or calibration weights that leave too little mass below the test point"
        if weighted
        else f"it needs at least {rows_needed(alpha)} rows"
    )
    if isinstance(q_hat, dict):
        bad = sorted(g for g, q in q_hat.items() if not bool(torch.isfinite(q).all()))
        if bad:
            raise ValueError(
                f"{who}: group(s) {bad} have too few calibration rows for alpha={alpha}, "
                f"so their prediction sets would be the whole line ({hint} per group); "
                "merge small groups, raise alpha or calibrate on more rows"
            )
    elif isinstance(q_hat, Tensor) and not bool(torch.isfinite(q_hat).all()):
        raise ValueError(
            f"{who}: {n} calibration rows are too few for alpha={alpha}, so every "
            f"prediction set would be the whole line ({hint}); raise alpha or calibrate "
            "on more rows"
        )


UNBOUNDED_HINT = (
    "too few calibration rows in their group, or test weights too large; raise alpha "
    "or calibrate on more rows"
)


def pin(
    base: Distribution,
    alpha: float,
    lower: Tensor,
    upper: Tensor,
    who: str,
    hint: str = UNBOUNDED_HINT,
) -> Distribution:
    """``base`` mapped affinely so that its central ``1 - alpha`` interval is
    ``[lower, upper]`` (value shape)."""
    unbounded = ~(torch.isfinite(lower) & torch.isfinite(upper))
    if bool(unbounded.any()):
        raise ValueError(
            f"{who}: {int(unbounded.sum())} of {unbounded.numel()} prediction sets are "
            f"unbounded at alpha={alpha} ({hint})"
        )
    q_lo, q_hi = interval(base, alpha)
    width = q_hi - q_lo
    if not bool((width > 0).all()):
        raise ValueError(
            f"{who}: the input distribution's central {1 - alpha:.0%} interval has zero "
            "width on some rows, so it cannot be mapped onto the conformal set"
        )
    lower = lower.to(width.dtype)
    upper = upper.to(width.dtype)
    mid = 0.5 * (lower + upper)
    # An empty set (upper < lower, possible with CQR) becomes its midpoint, and a point
    # set keeps a sliver of width so that the map stays invertible.
    lower = torch.minimum(lower, mid)
    upper = torch.maximum(torch.maximum(upper, mid), lower + torch.finfo(width.dtype).eps * width)
    return onto(base, (q_lo, q_hi), (lower, upper))


def set_level(out: Distribution, alpha: float) -> Distribution:
    """Record the calibrated level on ``out``, which ``interval`` uses by default."""
    if not torch.compiler.is_compiling():
        try:
            setattr(out, _LEVEL_ATTR, float(alpha))
        except AttributeError:
            pass
    return out


def level_of(dist: Distribution) -> Optional[float]:
    level = getattr(dist, _LEVEL_ATTR, None)
    return None if level is None else float(level)
