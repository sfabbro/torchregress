"""
Point prediction metrics for regression evaluation.
"""

from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from torchmetrics import (
    Metric,
    R2Score,
)

from torchregress.metrics.utils import (
    convert_to_tensor,
    metric_state_list,
    metric_state_tensor,
    prepare_functional_metric,
    reduce_scores,
    score_parts,
    validate_inputs,
)
from torchregress.utils.tensor_ops import _median

ArrayLike = Union[torch.Tensor, np.ndarray]


def _median_absolute_error(abs_errors: torch.Tensor, multioutput: str) -> torch.Tensor:
    """MedAE following ``sklearn.metrics.median_absolute_error`` (M-MET-006).

    Multi-output inputs ``[N, D, ...]`` take the median per output; with
    ``multioutput="uniform_average"`` the per-output medians are averaged.
    """
    if abs_errors.ndim > 1 and abs_errors.shape[1] > 1:
        per_output = _median(abs_errors.reshape(abs_errors.shape[0], -1), dim=0)
        if multioutput == "raw_values":
            return per_output
        return per_output.mean()
    return _median(abs_errors)


def _trimmed_mean(values: torch.Tensor, proportion: float) -> torch.Tensor:
    """Symmetric trimmed mean, identical to ``scipy.stats.trim_mean`` (M-MET-008).

    ``int(n * proportion)`` values are cut from *each* end of the sorted data.
    """
    ordered = torch.sort(values.reshape(-1)).values
    n = ordered.numel()
    cut = int(n * proportion)
    # TR-MET-20: keep at least one element in the trim window for tiny n.
    return torch.mean(ordered[cut : max(n - cut, cut + 1)])


class MedianAbsoluteError(Metric):
    """
    Median absolute error regression loss.

    Robust to outliers. Matches ``sklearn.metrics.median_absolute_error``: the
    median averages the two middle values for even counts, and multi-output
    targets average the per-output medians (``multioutput="uniform_average"``)
    or return them (``"raw_values"``).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import MedianAbsoluteError
        >>> metric = MedianAbsoluteError()
        >>> metric.update(torch.tensor([0.0, 1.0, 10.0]), torch.zeros(3))
        >>> metric.compute()
        tensor(1.)
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, multioutput: str = "uniform_average", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.multioutput = multioutput
        self.add_state("errors", default=[], dist_reduce_fx="cat")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true)
        validate_inputs(y_pred, y_true)

        abs_errors = torch.abs(y_pred - y_true)
        metric_state_list[torch.Tensor](self.errors).append(abs_errors)

    def compute(self) -> torch.Tensor:
        """Compute median absolute error."""
        errors = torch.cat(metric_state_list[torch.Tensor](self.errors))
        return _median_absolute_error(errors, self.multioutput)


class NormalizedRMSE(Metric):
    """
    Normalized Root Mean Square Error.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import NormalizedRMSE
        >>> metric = NormalizedRMSE(normalization="range")
        >>> metric.update(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 5.0]))
        >>> round(float(metric.compute()), 4)
        0.2887
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, normalization: str = "std", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.normalization = normalization
        self.add_state("y_pred", default=[], dist_reduce_fx="cat")
        self.add_state("y_true", default=[], dist_reduce_fx="cat")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        metric_state_list[torch.Tensor](self.y_pred).append(convert_to_tensor(y_pred))
        metric_state_list[torch.Tensor](self.y_true).append(convert_to_tensor(y_true))

    def compute(self) -> torch.Tensor:
        """Compute normalized RMSE."""
        y_pred = torch.cat(metric_state_list[torch.Tensor](self.y_pred))
        y_true = torch.cat(metric_state_list[torch.Tensor](self.y_true))
        validate_inputs(y_pred, y_true)

        rmse = torch.sqrt(torch.mean((y_pred - y_true) ** 2))

        if self.normalization == "std":
            norm_factor = torch.std(y_true)
        elif self.normalization == "range":
            norm_factor = torch.max(y_true) - torch.min(y_true)
        elif self.normalization == "mean":
            norm_factor = torch.mean(torch.abs(y_true))
        elif self.normalization == "iqr":
            q75 = torch.quantile(y_true, 0.75)
            q25 = torch.quantile(y_true, 0.25)
            norm_factor = q75 - q25
        else:
            raise ValueError(f"Unknown normalization method: {self.normalization}")

        if norm_factor < 1e-8:
            return torch.tensor(float("inf"), device=y_true.device, dtype=y_true.dtype)

        return rmse / norm_factor


class HuberMetric(Metric):
    """
    Huber loss metric - a robust loss function that's less sensitive to outliers.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import HuberMetric
        >>> metric = HuberMetric(delta=1.0)
        >>> metric.update(torch.tensor([0.0, 3.0]), torch.zeros(2))
        >>> metric.compute()  # (0 + (3 - 0.5)) / 2
        tensor(1.2500)
    """

    is_differentiable = True
    higher_is_better = False
    full_state_update = False

    def __init__(self, delta: float = 1.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.delta = delta
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true)
        validate_inputs(y_pred, y_true)

        abs_error = torch.abs(y_true - y_pred)
        delta_t = torch.tensor(self.delta, device=abs_error.device, dtype=abs_error.dtype)
        quadratic = torch.min(abs_error, delta_t)
        linear = abs_error - quadratic
        loss = 0.5 * quadratic**2 + self.delta * linear

        metric_state_tensor(self.loss).add_(torch.sum(loss))
        metric_state_tensor(self.total).add_(torch.as_tensor(y_true.numel(), device=y_true.device))

    def compute(self) -> torch.Tensor:
        """Compute Huber loss."""
        return metric_state_tensor(self.loss) / metric_state_tensor(self.total)


class TrimmedMeanSquaredError(Metric):
    """
    Trimmed Mean Squared Error - robust to outliers.

    Cuts ``int(n * proportion)`` squared errors from each end of the sorted
    sample, as ``scipy.stats.trim_mean``.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import TrimmedMeanSquaredError
        >>> metric = TrimmedMeanSquaredError(proportion=0.25)
        >>> metric.update(torch.tensor([0.0, 1.0, 1.0, 10.0]), torch.zeros(4))
        >>> metric.compute()
        tensor(1.)
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, proportion: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not 0 <= proportion < 0.5:
            raise ValueError("Proportion must be between 0 and 0.5")
        self.proportion = proportion
        self.add_state("errors", default=[], dist_reduce_fx="cat")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true)
        validate_inputs(y_pred, y_true)

        squared_errors = (y_true - y_pred) ** 2
        metric_state_list[torch.Tensor](self.errors).append(squared_errors.view(-1))

    def compute(self) -> torch.Tensor:
        """Compute trimmed mean squared error."""
        errors = torch.cat(metric_state_list[torch.Tensor](self.errors))
        return _trimmed_mean(errors, self.proportion)


class MedianAbsoluteDeviation(Metric):
    """
    Median Absolute Deviation - highly robust to outliers.

    ``scale * median(|e - median(e)|)`` with ``e = y_true - y_pred``; equals
    ``scale * scipy.stats.median_abs_deviation(e)`` (even counts average the
    two middle values). The default scale ``1.4826`` makes it the normalised
    MAD (NMAD), a robust standard deviation. ``relative=True`` divides the
    residuals by ``1 + y_true`` first (photo-z convention).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import MedianAbsoluteDeviation
        >>> metric = MedianAbsoluteDeviation(scale=1.0)
        >>> metric.update(torch.tensor([1.0, 2.0, 3.0]), torch.zeros(3))
        >>> metric.compute()  # median |r - median(r)|
        tensor(1.)
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(
        self, scale: float = 1.482602218505602, relative: bool = False, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.scale = scale
        self.relative = relative
        self.add_state("errors", default=[], dist_reduce_fx="cat")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true)
        validate_inputs(y_pred, y_true)

        errors = y_true - y_pred
        if self.relative:
            errors = errors / (1.0 + y_true)
        metric_state_list[torch.Tensor](self.errors).append(errors.reshape(-1))

    def compute(self) -> torch.Tensor:
        """Compute median absolute deviation."""
        errors = torch.cat(metric_state_list[torch.Tensor](self.errors))
        return self.scale * _median(torch.abs(errors - _median(errors)))


class OutlierFraction(Metric):
    """
    Calculate the fraction of outliers in predictions.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import OutlierFraction
        >>> metric = OutlierFraction(threshold=0.15, mode="relative")
        >>> metric.update(torch.tensor([1.0, 1.1, 2.0]), torch.tensor([1.0, 1.0, 1.0]))
        >>> round(float(metric.compute()), 4)
        0.3333
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, threshold: float = 0.15, mode: str = "relative", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.threshold = threshold
        self.mode = mode
        self.add_state("outliers", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")
        # TR-COR-09: global target moments so the absolute-mode scale is
        # batch-independent instead of being recomputed from each local batch.
        self.add_state("sum_y", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("sum_y_sq", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("abs_errors", default=[], dist_reduce_fx="cat")

    def update(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        y_pred = convert_to_tensor(y_pred)
        y_true = convert_to_tensor(y_true)
        validate_inputs(y_pred, y_true)

        abs_error = torch.abs(y_true - y_pred).reshape(-1)

        if self.mode.lower() == "relative":
            # Shifted relative error: |y - y_pred| / (1 + y).  Numerically stable
            # for non-negative targets that may be exactly zero (counts, prices,
            # populations) and naturally down-weights large-y samples.
            scaled_error = abs_error / (1.0 + y_true.reshape(-1))
            outliers = scaled_error > self.threshold
            metric_state_tensor(self.outliers).add_(torch.sum(outliers))
        else:
            # Absolute mode defers classification to compute(): the scale is the
            # GLOBAL std over every target seen so far, only known once all
            # batches have been accumulated.
            metric_state_list[torch.Tensor](self.abs_errors).append(abs_error)

        flat_true = y_true.reshape(-1)
        metric_state_tensor(self.sum_y).add_(torch.sum(flat_true))
        metric_state_tensor(self.sum_y_sq).add_(torch.sum(flat_true**2))
        metric_state_tensor(self.count).add_(
            torch.as_tensor(flat_true.numel(), device=flat_true.device)
        )
        metric_state_tensor(self.total).add_(torch.as_tensor(y_true.numel(), device=y_true.device))

    def compute(self) -> torch.Tensor:
        """Compute outlier fraction."""
        total = metric_state_tensor(self.total)
        errors = metric_state_list[torch.Tensor](self.abs_errors)
        if not errors:
            return metric_state_tensor(self.outliers) / total

        # Unbiased global variance from accumulated moments (matches torch.std
        # computed on the concatenated targets).
        # ponytail: E[y^2] - E[y]^2 loses precision for |mean| >> std; streaming
        # Welford would be more stable but diverges from the moment-based fix
        # mandated by TR-COR-09.
        n = metric_state_tensor(self.count)
        mean = metric_state_tensor(self.sum_y) / n
        var = (metric_state_tensor(self.sum_y_sq) - n * mean**2) / (n - 1)
        if n < 2 or var <= 0:
            # Zero-variance targets: no meaningful scale — define outliers empty.
            return torch.zeros((), device=total.device, dtype=metric_state_tensor(self.sum_y).dtype)
        std = torch.sqrt(var)
        outlier_count = torch.sum(torch.cat(errors) > self.threshold * std.to(errors[0].device))
        return outlier_count / total


def _per_sample_mean(values: torch.Tensor) -> torch.Tensor:
    if values.dim() > 1:
        return values.reshape(values.shape[0], -1).mean(dim=1)
    return values.reshape(-1)


def _pair(y_pred: ArrayLike, y_true: ArrayLike) -> tuple[torch.Tensor, torch.Tensor]:
    pred = convert_to_tensor(y_pred)
    true = convert_to_tensor(y_true)
    validate_inputs(pred, true)
    if not pred.is_floating_point():
        pred = pred.to(torch.get_default_dtype())
    return pred, true.to(device=pred.device, dtype=pred.dtype)


def mean_squared_error(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    mask: Optional[ArrayLike] = None,
    weights: Optional[ArrayLike] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Mean squared error.

    ``mask`` (``True`` = scored) and ``weights`` align on the leading axes, so
    ``[N]`` weights apply to ``[N, D]`` targets; ``"mean"`` divides by the total
    effective weight, as in the losses.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mean_squared_error
        >>> mean_squared_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0]))
        tensor(2.)
    """
    pred, true = _pair(y_pred, y_true)
    return reduce_scores((pred - true) ** 2, mask=mask, weights=weights, reduction=reduction)


def rmse(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    mask: Optional[ArrayLike] = None,
    weights: Optional[ArrayLike] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Root mean squared error: ``sqrt`` of :func:`mean_squared_error`.

    For 2-D targets this pools every entry, not the mean of per-output RMSEs.
    ``reduction="none"`` gives the per-entry ``sqrt`` (the weighted absolute error).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import rmse
        >>> rmse(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 5.0]))
        tensor(1.1547)
    """
    return torch.sqrt(
        mean_squared_error(y_pred, y_true, mask=mask, weights=weights, reduction=reduction)
    )


def mean_absolute_error(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    mask: Optional[ArrayLike] = None,
    weights: Optional[ArrayLike] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Mean absolute error (masks and weights as :func:`mean_squared_error`).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import mean_absolute_error
        >>> mean_absolute_error(torch.tensor([1.0, 2.0, 4.0]), torch.tensor([1.0, 3.0, 2.0]))
        tensor(1.)
    """
    pred, true = _pair(y_pred, y_true)
    return reduce_scores((pred - true).abs(), mask=mask, weights=weights, reduction=reduction)


def huber_loss(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    delta: float = 1.0,
    mask: Optional[ArrayLike] = None,
    weights: Optional[ArrayLike] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Huber loss ``0.5 e^2`` for ``|e| <= delta``, ``delta (|e| - delta / 2)`` beyond.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import huber_loss
        >>> huber_loss(torch.tensor([0.5, 3.0]), torch.zeros(2), delta=1.0)
        tensor(1.3125)
    """
    pred, true = _pair(y_pred, y_true)
    abs_error = (true - pred).abs()
    quadratic = abs_error.clamp(max=delta)
    loss = 0.5 * quadratic**2 + delta * (abs_error - quadratic)
    return reduce_scores(loss, mask=mask, weights=weights, reduction=reduction)


def attenuation_factor(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    mask: Optional[ArrayLike] = None,
    weights: Optional[ArrayLike] = None,
) -> torch.Tensor:
    """Least-squares slope of ``y_pred`` on ``y_true`` (with intercept).

    Values near ``1`` mean no attenuation; below ``1`` the predictions compress
    the dynamic range of the targets.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import attenuation_factor
        >>> y = torch.linspace(-1.0, 1.0, 50)
        >>> attenuation_factor(0.5 * y, y)  # slope of predictions on truth
        tensor(0.5000)
    """
    pred, true = _pair(y_pred, y_true)
    _, w = score_parts(torch.ones_like(true), mask, weights)
    pred, true, w = pred.reshape(-1), true.reshape(-1), w.reshape(-1)
    w_sum = w.sum().clamp_min(1.0e-12)
    x_c = true - (w * true).sum() / w_sum
    y_c = pred - (w * pred).sum() / w_sum
    return (w * x_c * y_c).sum() / (w * x_c.pow(2)).sum().clamp_min(1.0e-12)


def r2_score(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    mask: Optional[ArrayLike] = None,
    weights: Optional[ArrayLike] = None,
) -> torch.Tensor:
    """Coefficient of determination; multi-output targets average the per-output R².

    Matches ``torchmetrics.R2Score`` (and scikit-learn's ``uniform_average``)
    without mask or weights. Note the argument order: prediction first.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import r2_score
        >>> y = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> r2_score(y, y), r2_score(torch.full((4,), 2.5), y)
        (tensor(1.), tensor(0.))
    """
    pred, true = _pair(y_pred, y_true)
    if mask is None and weights is None:
        return prepare_functional_metric(R2Score(), pred, true)(pred, true)
    _, w = score_parts(torch.ones_like(true), mask, weights)
    if true.dim() == 1:
        pred, true, w = pred.unsqueeze(-1), true.unsqueeze(-1), w.unsqueeze(-1)
    pred, true, w = (t.reshape(t.shape[0], -1) for t in (pred, true, w))
    w_sum = w.sum(dim=0).clamp_min(1.0e-12)
    mean = (w * true).sum(dim=0) / w_sum
    ss_res = (w * (true - pred) ** 2).sum(dim=0)
    ss_tot = (w * (true - mean) ** 2).sum(dim=0)
    return (1.0 - ss_res / ss_tot).mean()


def median_absolute_error(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    multioutput: str = "uniform_average",
) -> torch.Tensor:
    """Median absolute error, as ``sklearn.metrics.median_absolute_error``.

    Even counts average the two middle values; multi-output inputs ``[N, D]``
    average the per-output medians (``multioutput="uniform_average"``) or
    return them (``"raw_values"``). Order statistics take no mask or weights:
    select the rows first.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import median_absolute_error
        >>> median_absolute_error(torch.tensor([0.0, 1.0, 10.0]), torch.zeros(3))
        tensor(1.)
    """
    pred, true = _pair(y_pred, y_true)
    return _median_absolute_error(torch.abs(pred - true), multioutput)


def trimmed_mean_squared_error(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    proportion: float = 0.1,
) -> torch.Tensor:
    """Trimmed mean squared error, as ``scipy.stats.trim_mean(err**2, proportion)``.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import trimmed_mean_squared_error
        >>> trimmed_mean_squared_error(
        ...     torch.tensor([0.0, 1.0, 1.0, 10.0]), torch.zeros(4), proportion=0.25
        ... )
        tensor(1.)
    """
    if not 0 <= proportion < 0.5:
        raise ValueError("Proportion must be between 0 and 0.5")
    pred, true = _pair(y_pred, y_true)
    return _trimmed_mean((true - pred) ** 2, proportion)


def median_absolute_deviation(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    scale: float = 1.482602218505602,
    relative: bool = False,
) -> torch.Tensor:
    """Scaled median absolute deviation of the residuals (NMAD by default).

    ``scale * median(|e - median(e)|)`` with ``e = y_true - y_pred`` (divided by
    ``1 + y_true`` when ``relative=True``), equal to
    ``scale * scipy.stats.median_abs_deviation(e)``.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import median_absolute_deviation
        >>> r = torch.tensor([0.0, 1.0, 2.0, 30.0])
        >>> median_absolute_deviation(r, torch.zeros(4), scale=1.0)  # unmoved by the outlier
        tensor(1.)
    """
    pred, true = _pair(y_pred, y_true)
    errors = true - pred
    if relative:
        errors = errors / (1.0 + true)
    errors = errors.reshape(-1)
    return scale * _median(torch.abs(errors - _median(errors)))


def normalized_rmse(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    normalization: str = "std",
) -> torch.Tensor:
    """RMSE divided by the spread of ``y_true`` (``"std"``, ``"range"``, ``"mean"``, ``"iqr"``).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import normalized_rmse
        >>> round(
        ...     float(
        ...         normalized_rmse(
        ...             torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 5.0])
        ...         )
        ...     ),
        ...     4,
        ... )
        0.5547
    """
    pred, true = _pair(y_pred, y_true)
    rmse_value = torch.sqrt(torch.mean((pred - true) ** 2))
    flat = true.reshape(-1)
    if normalization == "std":
        norm_factor = torch.std(flat)
    elif normalization == "range":
        norm_factor = torch.max(flat) - torch.min(flat)
    elif normalization == "mean":
        norm_factor = torch.mean(torch.abs(flat))
    elif normalization == "iqr":
        norm_factor = torch.quantile(flat, 0.75) - torch.quantile(flat, 0.25)
    else:
        raise ValueError(f"Unknown normalization method: {normalization}")
    if norm_factor < 1e-8:
        return torch.tensor(float("inf"), device=flat.device, dtype=flat.dtype)
    return rmse_value / norm_factor


def _tail_mask(
    y_true: torch.Tensor,
    *,
    quantile: float,
    tail: str,
) -> torch.Tensor:
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    if tail not in {"upper", "lower", "both"}:
        raise ValueError("tail must be one of {'upper', 'lower', 'both'}")

    y_sample = _per_sample_mean(y_true)
    if tail == "upper":
        return y_sample >= torch.quantile(y_sample, quantile)
    if tail == "lower":
        return y_sample <= torch.quantile(y_sample, 1.0 - quantile)
    abs_dev = torch.abs(y_sample - torch.quantile(y_sample, 0.5))
    return abs_dev >= torch.quantile(abs_dev, quantile)


def _tail_errors(
    y_pred: ArrayLike, y_true: ArrayLike, quantile: float, tail: str
) -> Optional[torch.Tensor]:
    pred, true = _pair(y_pred, y_true)
    keep = _tail_mask(true, quantile=quantile, tail=tail)
    if keep.sum() == 0:
        return None
    return _per_sample_mean(pred)[keep] - _per_sample_mean(true)[keep]


def tail_mae(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    quantile: float = 0.9,
    tail: str = "upper",
) -> torch.Tensor:
    """MAE on the rows whose target lies in the ``tail`` beyond ``quantile`` (NaN if none).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import tail_mae
        >>> y = torch.arange(10.0)
        >>> tail_mae(y + 1.0, y, quantile=0.8)  # error on the top 20% of targets
        tensor(1.)
    """
    err = _tail_errors(y_pred, y_true, quantile, tail)
    if err is None:
        return torch.tensor(float("nan"))
    return err.abs().mean()


def tail_rmse(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    quantile: float = 0.9,
    tail: str = "upper",
) -> torch.Tensor:
    """RMSE on the rows whose target lies in the ``tail`` beyond ``quantile`` (NaN if none).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import tail_rmse
        >>> y = torch.arange(10.0)
        >>> tail_rmse(y + 2.0, y, quantile=0.8)
        tensor(2.)
    """
    err = _tail_errors(y_pred, y_true, quantile, tail)
    if err is None:
        return torch.tensor(float("nan"))
    return err.pow(2).mean().sqrt()


def regression_metrics_report(
    y_pred: ArrayLike,
    y_true: ArrayLike,
    *,
    weights: Optional[ArrayLike] = None,
) -> Dict[str, float]:
    """Point-prediction summary as JSON-ready floats.

    ``mse``, ``rmse``, ``mae``, ``r2`` and ``huber_loss`` use ``weights``; the
    order statistics ``mad`` (NMAD) and ``outlier_fraction`` do not.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import regression_metrics_report
        >>> report = regression_metrics_report(
        ...     torch.tensor([1.0, 2.0, 3.5]), torch.tensor([1.0, 2.0, 3.0])
        ... )
        >>> sorted(report)
        ['huber_loss', 'mad', 'mae', 'mse', 'outlier_fraction', 'r2', 'rmse']
    """
    pred, true = _pair(y_pred, y_true)
    mse = mean_squared_error(pred, true, weights=weights)
    outlier_metric = prepare_functional_metric(OutlierFraction(), pred, true)
    outlier_metric.update(pred, true)  # ty: ignore[invalid-argument-type]  # torchmetrics update/compute overrides confuse ty's union resolution
    result = {
        "mse": mse,
        "rmse": mse.sqrt(),
        "mae": mean_absolute_error(pred, true, weights=weights),
        "r2": r2_score(pred, true, weights=weights),
        "huber_loss": huber_loss(pred, true, weights=weights),
        "mad": median_absolute_deviation(pred, true),
        "outlier_fraction": outlier_metric.compute(),  # ty: ignore[missing-argument]
    }
    return {k: float(v) for k, v in result.items()}
