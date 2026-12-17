"""
Ensemble forecasting metrics and uncertainty decomposition.
"""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch.distributions import Normal
from torchmetrics import Metric

from .interval import Coverage, IntervalScore
from .utils import convert_to_tensor, prepare_functional_metric


def _standard_normal_icdf(prob: float, like: torch.Tensor) -> torch.Tensor:
    """Standard-normal quantile at ``prob`` in the dtype/device of ``like``."""
    dist = Normal(
        torch.zeros((), device=like.device, dtype=like.dtype),
        torch.ones((), device=like.device, dtype=like.dtype),
    )
    return dist.icdf(torch.tensor(prob, device=like.device, dtype=like.dtype))


def _variance_floor(var: torch.Tensor, min_variance: Optional[float]) -> torch.Tensor:
    """Clamp ``var`` below at ``min_variance`` (default: ``finfo(dtype).tiny``).

    An absolute floor such as ``1e-6`` silently rescales targets whose natural
    variance is below it (M-MET-010); the dtype ``tiny`` only prevents division
    by zero.
    """
    floor = torch.finfo(var.dtype).tiny if min_variance is None else float(min_variance)
    return torch.clamp(var, min=floor)


def ensemble_statistics(
    predictions: Union[torch.Tensor, np.ndarray],
    dim: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute ensemble mean and variance across dimension `dim`.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import ensemble_statistics
        >>> mean, std = ensemble_statistics(torch.tensor([[1.0, 2.0], [3.0, 2.0]]))
        >>> mean, std
        (tensor([2., 2.]), tensor([1., 0.]))
    """
    preds = convert_to_tensor(predictions)
    mean = torch.mean(preds, dim=dim)
    var = torch.var(preds, dim=dim, unbiased=False)
    return mean, var


def ensemble_mean(predictions: Union[torch.Tensor, np.ndarray], dim: int = 0) -> torch.Tensor:
    """
    Alias for ensemble mean across dimension `dim`.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import ensemble_mean
        >>> ensemble_mean(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))  # members on dim 0
        tensor([2., 3.])
    """
    mean, _ = ensemble_statistics(predictions, dim=dim)
    return mean


def ensemble_std(predictions: Union[torch.Tensor, np.ndarray], dim: int = 0) -> torch.Tensor:
    """
    Alias for ensemble standard deviation across dimension `dim`.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import ensemble_std
        >>> ensemble_std(torch.tensor([[1.0, 2.0], [3.0, 2.0]]))
        tensor([1., 0.])
    """
    _, var = ensemble_statistics(predictions, dim=dim)
    return torch.sqrt(var)


def ensemble_variance_decomposition(
    means: Union[torch.Tensor, np.ndarray],
    variances: Union[torch.Tensor, np.ndarray],
    dim: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Alias returning (epistemic, aleatoric) uncertainty.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import ensemble_variance_decomposition
        >>> means = torch.tensor([[0.0], [2.0]])        # two members
        >>> variances = torch.tensor([[1.0], [1.0]])
        >>> aleatoric, epistemic = ensemble_variance_decomposition(means, variances)
        >>> aleatoric, epistemic
        (tensor([1.]), tensor([1.]))
    """
    stats = uncertainty_decomposition(means, variances, dim=dim)
    return stats["epistemic_uncertainty"], stats["aleatoric_uncertainty"]


def uncertainty_decomposition(
    means: Union[torch.Tensor, np.ndarray],
    variances: Union[torch.Tensor, np.ndarray],
    dim: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    Decompose uncertainty into epistemic, aleatoric, and total.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import uncertainty_decomposition
        >>> out = uncertainty_decomposition(
        ...     torch.tensor([[0.0], [2.0]]), torch.tensor([[1.0], [1.0]])
        ... )
        >>> sorted(out)
        ['aleatoric_uncertainty', 'epistemic_uncertainty', 'mean', 'total_uncertainty']
    """
    means_t = convert_to_tensor(means)
    vars_t = convert_to_tensor(variances)
    mean, _ = ensemble_statistics(means_t, dim)
    epistemic = torch.var(means_t, dim=dim, unbiased=False)
    aleatoric = torch.mean(vars_t, dim=dim)
    total = epistemic + aleatoric
    return {
        "mean": mean,
        "epistemic_uncertainty": epistemic,
        "aleatoric_uncertainty": aleatoric,
        "total_uncertainty": total,
    }


class EnsembleIntervalMetrics(Metric):
    """Interval score and coverage for ensemble predictions.

    Parameters
    ----------
    alpha : float
        Miscoverage level of the central Gaussian interval.
    min_variance : float, optional
        Lower bound on the total predictive variance (default
        ``torch.finfo(dtype).tiny``).

    Examples
    --------
    >>> import torch
    >>> from torchregress.metrics import EnsembleIntervalMetrics
    >>> metric = EnsembleIntervalMetrics(alpha=0.1)
    >>> metric.update(
    ...     torch.zeros(5, 8), torch.ones(5, 8), torch.zeros(8)
    ... )  # means, variances [M, N], y
    >>> sorted(metric.compute())
    ['coverage', 'interval_score']
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(
        self, alpha: float = 0.1, min_variance: Optional[float] = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.alpha = alpha
        self.min_variance = min_variance
        self.interval_score = IntervalScore(alpha=alpha)
        self.coverage = Coverage(alpha=alpha)

    def reset(self) -> None:
        """Reset the state, including the child interval-score and coverage metrics."""
        super().reset()
        # M-MET-009: torchmetrics does not reset metrics held as attributes.
        self.interval_score.reset()
        self.coverage.reset()

    def update(self, means: torch.Tensor, variances: torch.Tensor, y_true: torch.Tensor) -> None:
        """Update state with predictions and targets."""
        lower, upper = self.ensemble_interval_bounds(means, variances)
        # torchmetrics ``Metric.update``/``compute`` overrides confuse ty's
        # union resolution (the base ``update(*_, **__)`` gets unioned in), so
        # the calls below carry per-line suppressions.
        self.interval_score.update((lower, upper), y_true)  # ty: ignore[invalid-argument-type]
        self.coverage.update((lower, upper), y_true)  # ty: ignore[invalid-argument-type]

    def compute(self) -> Dict[str, torch.Tensor]:
        """Compute metrics."""
        return {
            "interval_score": self.interval_score.compute(),  # ty: ignore[missing-argument]
            "coverage": self.coverage.compute(),  # ty: ignore[missing-argument]
        }

    def ensemble_interval_bounds(
        self, means: torch.Tensor, variances: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute symmetric Gaussian prediction intervals from ensemble.

        Examples:
            >>> import torch
            >>> from torchregress.metrics import ensemble_interval_bounds
            >>> lower, upper = ensemble_interval_bounds(
            ...     torch.zeros(5, 3), torch.ones(5, 3), alpha=0.1
            ... )
            >>> upper  # 1.645 total standard deviations
            tensor([1.6449, 1.6449, 1.6449])
        """
        stats = uncertainty_decomposition(means, variances)
        mean = stats["mean"]
        total_var = _variance_floor(stats["total_uncertainty"], self.min_variance)
        sd = torch.sqrt(total_var)
        z = _standard_normal_icdf(1 - self.alpha / 2, mean)
        lower = mean - z * sd
        upper = mean + z * sd
        return lower, upper


def ensemble_interval_bounds(
    means: Union[torch.Tensor, np.ndarray],
    variances: Union[torch.Tensor, np.ndarray],
    alpha: float = 0.1,
    dim: int = 0,
    min_variance: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Functional symmetric Gaussian prediction intervals from ensemble statistics.

    ``min_variance`` bounds the total variance below (default
    ``torch.finfo(dtype).tiny``).

    Examples:
        >>> import torch
        >>> from torchregress.metrics import ensemble_interval_bounds
        >>> means = torch.tensor([[0.0], [0.0]])  # 2 members, 1 row
        >>> variances = torch.ones(2, 1)
        >>> lo, hi = ensemble_interval_bounds(means, variances, alpha=0.05)
        >>> round(float(hi), 2)  # 1.96 sigma
        1.96
    """
    stats = uncertainty_decomposition(means, variances, dim=dim)
    mean = stats["mean"]
    total_var = _variance_floor(stats["total_uncertainty"], min_variance)
    sd = torch.sqrt(total_var)
    z = _standard_normal_icdf(1 - alpha / 2, mean)
    return mean - z * sd, mean + z * sd


def ensemble_interval_metrics(
    means: Union[torch.Tensor, np.ndarray],
    variances: Union[torch.Tensor, np.ndarray],
    y_true: Union[torch.Tensor, np.ndarray],
    alpha: float = 0.1,
    min_variance: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """
    Functional interval score + coverage for ensemble predictions.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import ensemble_interval_metrics
        >>> out = ensemble_interval_metrics(torch.zeros(5, 4), torch.ones(5, 4), torch.zeros(4))
        >>> sorted(out)
        ['coverage', 'interval_score']
    """
    means_t = convert_to_tensor(means)
    variances_t = convert_to_tensor(variances)
    y_true_t = convert_to_tensor(y_true)
    metric = prepare_functional_metric(
        EnsembleIntervalMetrics(alpha=alpha, min_variance=min_variance),
        means_t,
        variances_t,
        y_true_t,
    )
    metric.update(means_t, variances_t, y_true_t)  # ty: ignore[invalid-argument-type]  # torchmetrics update/compute overrides confuse ty
    return metric.compute()  # ty: ignore[missing-argument]  # torchmetrics update/compute overrides confuse ty
