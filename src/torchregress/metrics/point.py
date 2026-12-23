r"""Scores of point predictions, ``metric(y_pred, y_true, *, mask=None, weights=None)``.

``y_pred`` and ``y_true`` have the same shape (``[N]`` and ``[N, 1]`` match; nothing
else broadcasts). ``mask`` (``True`` = scored) and ``weights`` align on the leading
axes, so ``[N]`` weights apply to ``[N, D]`` targets, and ``"mean"`` divides by the
total effective weight, as in the losses. Every function returns a tensor.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from torchregress.utils.numerics import MAD_TO_SIGMA, median, row_blocks

from ._common import as_float, entry_weights, point_pair, reduce_scores

__all__ = [
    "attenuation_factor",
    "bias",
    "concordance_index",
    "mae",
    "mse",
    "nmad",
    "outlier_fraction",
    "quadratic_weighted_kappa",
    "r2",
    "rmse",
    "tail_mask",
]


def _residual(y_pred: Any, y_true: Any, relative: bool, mask: Any) -> Tensor:
    """``y_pred - y_true``, divided by ``1 + y_true`` when ``relative``."""
    pred, true = point_pair(y_pred, y_true, mask)
    return (pred - true) / (1.0 + true) if relative else pred - true


def bias(
    y_pred: Any, y_true: Any, *, relative: bool = False, mask: Any = None, weights: Any = None
) -> Tensor:
    r"""Mean residual :math:`\overline{\hat y - y}`.

    ``relative=True`` divides the residuals by :math:`1 + y`, the photometric-redshift
    convention; :func:`nmad` and :func:`outlier_fraction` take the same option.

    Example:
        >>> import torch
        >>> from torchregress.metrics import bias
        >>> bias(torch.tensor([1.0, 2.0]), torch.tensor([0.5, 1.5]))
        tensor(0.5000)
    """
    return reduce_scores(_residual(y_pred, y_true, relative, mask), mask=mask, weights=weights)


def mse(
    y_pred: Any, y_true: Any, *, mask: Any = None, weights: Any = None, reduction: str = "mean"
) -> Tensor:
    r"""Mean squared error, :math:`\overline{(\hat y - y)^2}`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mse
        >>> mse(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0]))
        tensor(2.)
    """
    pred, true = point_pair(y_pred, y_true, mask)
    return reduce_scores((pred - true).square(), mask=mask, weights=weights, reduction=reduction)


def rmse(y_pred: Any, y_true: Any, *, mask: Any = None, weights: Any = None) -> Tensor:
    r"""Root mean squared error, :math:`\sqrt{\overline{(\hat y - y)^2}}`.

    Several targets are pooled: this is not the mean of the per-target RMSEs.

    Example:
        >>> import torch
        >>> from torchregress.metrics import rmse
        >>> rmse(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 5.0]))
        tensor(1.1547)
    """
    return mse(y_pred, y_true, mask=mask, weights=weights).sqrt()


def mae(
    y_pred: Any, y_true: Any, *, mask: Any = None, weights: Any = None, reduction: str = "mean"
) -> Tensor:
    r"""Mean absolute error, :math:`\overline{|\hat y - y|}`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mae
        >>> mae(torch.tensor([1.0, 2.0, 4.0]), torch.tensor([1.0, 3.0, 2.0]))
        tensor(1.)
    """
    pred, true = point_pair(y_pred, y_true, mask)
    return reduce_scores((pred - true).abs(), mask=mask, weights=weights, reduction=reduction)


def r2(y_pred: Any, y_true: Any, *, mask: Any = None, weights: Any = None) -> Tensor:
    r"""Coefficient of determination :math:`1 - \sum (y - \hat y)^2 / \sum (y - \bar y)^2`.

    Several targets average their own R² (scikit-learn's ``uniform_average``). The
    prediction comes first, unlike in scikit-learn. A constant target gives 1 when it is
    predicted exactly and 0 otherwise.

    Example:
        >>> import torch
        >>> from torchregress.metrics import r2
        >>> y = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> r2(y, y), r2(torch.full((4,), 2.5), y)
        (tensor(1.), tensor(0.))
    """
    pred, true = point_pair(y_pred, y_true, mask)
    pred, true, w = (
        t.reshape(t.shape[0], -1) for t in (pred, true, entry_weights(true, mask, weights))
    )
    mean = (w * true).sum(0) / w.sum(0).clamp_min(torch.finfo(w.dtype).tiny)
    residual = (w * (true - pred).square()).sum(0)
    total = (w * (true - mean).square()).sum(0)
    score = 1.0 - residual / torch.where(total > 0, total, torch.ones_like(total))
    return torch.where(total > 0, score, (residual == 0).to(score.dtype)).mean()


def nmad(y_pred: Any, y_true: Any, *, relative: bool = False, mask: Any = None) -> Tensor:
    r"""Normalised median absolute deviation of the residuals, a robust standard deviation.

    .. math:: 1.4826 \cdot \operatorname{med} |e - \operatorname{med}(e)|,\quad e = \hat y - y

    ``relative=True`` divides the residuals by :math:`1 + y` first
    (:math:`\sigma_\mathrm{NMAD}` of photometric redshifts). Medians average the two
    middle values, as in NumPy and SciPy.

    Example:
        >>> import torch
        >>> from torchregress.metrics import nmad
        >>> nmad(torch.tensor([0.0, 1.0, 2.0, 30.0]), torch.zeros(4))  # unmoved by the outlier
        tensor(1.4826)
    """
    e = _residual(y_pred, y_true, relative, mask).reshape(-1)
    if mask is not None:
        e = e[entry_weights(as_float(y_true), mask).reshape(-1) > 0]
    return MAD_TO_SIGMA * median((e - median(e)).abs())


def outlier_fraction(
    y_pred: Any,
    y_true: Any,
    *,
    threshold: float,
    relative: bool = False,
    mask: Any = None,
    weights: Any = None,
) -> Tensor:
    r"""Fraction of residuals with :math:`|\hat y - y|` above ``threshold``.

    ``relative=True`` divides the residuals by :math:`1 + y` first; photometric redshifts
    are usually quoted with ``threshold=0.15, relative=True``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import outlier_fraction
        >>> outlier_fraction(torch.tensor([0.0, 0.1, 2.0, 0.2]), torch.zeros(4), threshold=0.5)
        tensor(0.2500)
    """
    e = _residual(y_pred, y_true, relative, mask)
    return reduce_scores((e.abs() > threshold).to(e.dtype), mask=mask, weights=weights)


def attenuation_factor(
    y_pred: Any, y_true: Any, *, mask: Any = None, weights: Any = None
) -> Tensor:
    r"""Least-squares slope of the predictions on the targets.

    .. math::
        \frac{\operatorname{Cov}(\hat y, y)}{\operatorname{Var}(y)}

    1 means no attenuation; below 1 the predictions compress the range of the targets,
    as noise in the inputs or in the labels makes them do.

    Example:
        >>> import torch
        >>> from torchregress.metrics import attenuation_factor
        >>> y = torch.linspace(-1.0, 1.0, 50)
        >>> attenuation_factor(0.5 * y, y)
        tensor(0.5000)
    """
    pred, true = point_pair(y_pred, y_true, mask)
    w = entry_weights(true, mask, weights).reshape(-1)
    pred, true = pred.reshape(-1), true.reshape(-1)
    tiny = torch.finfo(w.dtype).tiny
    norm = w.sum().clamp_min(tiny)
    x = true - (w * true).sum() / norm
    y = pred - (w * pred).sum() / norm
    return (w * x * y).sum() / (w * x.square()).sum().clamp_min(tiny)


def tail_mask(y_true: Any, *, quantile: float = 0.9, tail: str = "upper") -> Tensor:
    """Rows whose target lies in a tail of the target distribution, a ``mask`` for any metric.

    ``tail`` is ``"upper"`` (at or above the ``quantile``), ``"lower"`` (at or below the
    ``1 - quantile`` quantile) or ``"both"`` (the ``1 - quantile`` share farthest from the
    median). Several targets ``[N, D]`` are masked each in its own tail.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mae, tail_mask
        >>> y = torch.arange(10.0)
        >>> pred = torch.where(y > 7, y - 2.0, y)  # wrong for the largest targets only
        >>> mae(pred, y), mae(pred, y, mask=tail_mask(y, quantile=0.8))
        (tensor(0.4000), tensor(2.))
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}")
    y = as_float(y_true)
    if tail == "upper":
        return y >= torch.quantile(y, quantile, dim=0)
    if tail == "lower":
        return y <= torch.quantile(y, 1.0 - quantile, dim=0)
    if tail == "both":
        gap = (y - torch.quantile(y, 0.5, dim=0)).abs()
        return gap >= torch.quantile(gap, quantile, dim=0)
    raise ValueError(f"tail must be 'upper', 'lower' or 'both', got {tail!r}")


def concordance_index(y_pred: Any, y_true: Any, *, censoring: Any = None) -> Tensor:
    r"""Harrell's concordance index: the share of comparable pairs ranked correctly.

    ``censoring`` marks each row: ``0`` observed, ``1`` right-censored (the truth is at
    least ``y_true``), ``-1`` left-censored (at most ``y_true``). A pair counts when the
    data fix its order: row ``i`` observed, and either ``j`` observed with
    :math:`y_i < y_j` or ``j`` right-censored with :math:`y_i \le y_j`. Tied predictions
    count one half. NaN when no pair is comparable. It looks at every pair, which takes about
    a minute for 100,000 rows on a CPU.

    Example:
        >>> import torch
        >>> from torchregress.metrics import concordance_index
        >>> times = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> concordance_index(times, times, censoring=torch.tensor([0, 0, 1, 0]))
        tensor(1.)
    """
    pred, true = (t.reshape(-1) for t in point_pair(y_pred, y_true))
    c = torch.zeros_like(true) if censoring is None else torch.as_tensor(censoring).reshape(-1)
    c = c.to(true.device)
    if c.shape != true.shape:
        raise ValueError("censoring needs one code per row")
    seen = c == 0
    firsts, p_firsts = true[seen].unsqueeze(1), pred[seen].unsqueeze(1)
    counts = torch.zeros(3, dtype=torch.long, device=true.device)  # pairs right, tied and in all
    for b in row_blocks(len(firsts), len(true)):
        pairs = (seen & (firsts[b] < true)) | ((c == 1) & (firsts[b] <= true))
        right, tied = pairs & (p_firsts[b] < pred), pairs & (p_firsts[b] == pred)
        counts += torch.stack([right.sum(), tied.sum(), pairs.sum()])
    right, tied, total = counts.to(pred.dtype)
    return (right + 0.5 * tied) / total


def quadratic_weighted_kappa(
    y_pred: Any, y_true: Any, *, num_classes: Optional[int] = None
) -> Tensor:
    r"""Quadratic weighted kappa of ordered class labels (integers from 0).

    :math:`1 - \sum_{ij} w_{ij} O_{ij} / \sum_{ij} w_{ij} E_{ij}` with
    :math:`w_{ij} = (i - j)^2`, the confusion matrix :math:`O` and the one :math:`E`
    expected from the marginal label counts. ``num_classes`` defaults to the largest
    label plus one.

    Example:
        >>> import torch
        >>> from torchregress.metrics import quadratic_weighted_kappa
        >>> y = torch.tensor([0, 1, 2, 3])
        >>> quadratic_weighted_kappa(y, y)
        tensor(1.)
    """
    pred = torch.as_tensor(y_pred).long().reshape(-1)
    true = torch.as_tensor(y_true).long().reshape(-1).to(pred.device)
    if pred.shape != true.shape:
        raise ValueError("y_pred and y_true need the same number of labels")
    k = int(torch.maximum(pred.max(), true.max())) + 1 if num_classes is None else num_classes
    if bool(((pred < 0) | (pred >= k) | (true < 0) | (true >= k)).any()):
        raise ValueError(f"labels must lie in [0, {k - 1}]")
    dtype = torch.get_default_dtype()
    observed = torch.bincount(true * k + pred, minlength=k * k).reshape(k, k).to(dtype)
    expected = torch.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    label = torch.arange(k, device=pred.device, dtype=dtype)
    cost = (label.unsqueeze(1) - label).square()
    chance = (cost * expected).sum()
    if chance == 0:  # one class only: every label agrees
        return torch.ones((), device=pred.device, dtype=dtype)
    return 1.0 - (cost * observed).sum() / chance
