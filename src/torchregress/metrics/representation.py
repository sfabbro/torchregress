"""Do frozen features carry the target? Neighbourhoods, ordering and simple readouts."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..utils.numerics import median, nearest_rows, row_blocks, to_f64
from .point import mae, nmad, rmse


def _standardize(features: Tensor) -> Tensor:
    mu = features.mean(dim=0, keepdim=True)
    sd = features.std(dim=0, keepdim=True).clamp_min(1e-12)
    return (features - mu) / sd


def neighbour_target_gap(features: Any, target: Any, *, k: int = 10) -> Tensor:
    r"""How different the targets of neighbours in feature space are.

    .. math::
        \frac{1}{\operatorname{sd}(y)}\, \operatorname*{median}_i\,
        \frac1k \sum_{j \in N_k(i)} |y_i - y_j|

    with :math:`N_k(i)` the ``k`` nearest rows in the standardized features (Euclidean). Lower
    means that nearby features have nearby targets.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import neighbour_target_gap
        >>> _ = torch.manual_seed(0)
        >>> features = torch.randn(200, 3)
        >>> smooth = neighbour_target_gap(features, features[:, 0], k=5)
        >>> noise = neighbour_target_gap(features, torch.randn(200), k=5)
        >>> bool(smooth < noise)  # neighbours share targets when features predict them
        True
    """
    f = to_f64(features).detach()
    y = to_f64(target).detach().reshape(-1).to(f.device)
    if f.dim() != 2 or f.shape[0] != y.numel():
        raise ValueError("features must be [N, D] with N matching target")
    if k < 1 or k >= f.shape[0]:
        raise ValueError("k must be in [1, N-1]")
    f = _standardize(f)
    idx = nearest_rows(f, f, k, skip_self=True)
    gaps = (y[idx] - y[:, None]).abs().mean(dim=1)
    return median(gaps) / y.std().clamp_min(1e-12)


def target_ordering(
    features: Any, target: Any, *, max_pairs: int = 2_000_000, seed: int = 0
) -> Tensor:
    r"""Spearman correlation between the distances in feature space and in the targets.

    .. math::
        \rho_S\bigl(\lVert z_i - z_j \rVert,\; |y_i - y_j|\bigr) \quad \text{over pairs } i < j

    A high value means that nearby features have nearby targets. It uses all
    ``N (N - 1) / 2`` pairs if there are at most ``max_pairs``, else that many random ones.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import target_ordering
        >>> _ = torch.manual_seed(0)
        >>> features = torch.randn(300, 2)
        >>> round(float(target_ordering(features, features[:, 0])), 1) > 0.5
        True
    """
    from scipy.stats import spearmanr

    f = to_f64(features).detach()
    y = to_f64(target).detach().reshape(-1).to(f.device)
    if f.dim() != 2 or f.shape[0] != y.numel():
        raise ValueError("features must be [N, D] with N matching target")
    f = _standardize(f)
    n = f.shape[0]
    if n * (n - 1) // 2 <= max_pairs:
        fd, td = torch.pdist(f), torch.pdist(y[:, None])
    else:
        i, j = np.random.default_rng(seed).integers(0, n, size=(2, max_pairs))
        i, j = (torch.as_tensor(t[i != j], device=f.device) for t in (i, j))
        blocks = row_blocks(len(i), f.shape[1])
        fd = torch.cat([torch.linalg.vector_norm(f[i[b]] - f[j[b]], dim=1) for b in blocks])
        td = (y[i] - y[j]).abs()
    if len(fd) < 2:
        return torch.tensor(float("nan"), dtype=torch.float64)
    rho = spearmanr(fd.cpu().numpy(), td.cpu().numpy()).statistic
    return torch.tensor(float(rho), dtype=torch.float64)


def frozen_readout_metrics(
    features: Any,
    target: Any,
    *,
    k: int = 25,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, float]:
    """Errors of a linear and a k-nearest-neighbour readout of frozen features.

    Both are fitted on a random ``1 - test_fraction`` of the rows and scored on the others with
    :func:`rmse`, :func:`mae` and :func:`nmad`. A quick check, not a benchmark: for that, tune
    the readouts on validation rows.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import frozen_readout_metrics
        >>> _ = torch.manual_seed(0)
        >>> features = torch.randn(300, 4)
        >>> target = features[:, 0] + 0.1 * torch.randn(300)
        >>> sorted(frozen_readout_metrics(features, target, k=10))
        ['knn_mae', 'knn_nmad', 'knn_rmse', 'ols_mae', 'ols_nmad', 'ols_rmse']
    """
    f = to_f64(features).detach()
    y = to_f64(target).detach().reshape(-1).to(f.device)
    n = f.shape[0]
    if n < 10:
        raise ValueError("need at least 10 samples for a readout split")
    rng = np.random.default_rng(seed)
    order = torch.as_tensor(rng.permutation(n), device=f.device)
    n_test = max(1, int(round(n * test_fraction)))
    test, train = order[:n_test], order[n_test:]
    ft, yt = f[train], y[train]
    fe, ye = f[test], y[test]
    # Standardize features on train, add intercept.
    mu = ft.mean(dim=0, keepdim=True)
    sd = ft.std(dim=0, keepdim=True).clamp_min(1e-12)
    ft = (ft - mu) / sd
    fe = (fe - mu) / sd
    design = torch.cat([torch.ones(ft.shape[0], 1, dtype=ft.dtype, device=ft.device), ft], dim=1)
    coef = torch.linalg.lstsq(design, yt.unsqueeze(-1)).solution
    design_e = torch.cat([torch.ones(fe.shape[0], 1, dtype=fe.dtype, device=fe.device), fe], dim=1)
    ols_pred = (design_e @ coef).reshape(-1)
    idx = nearest_rows(fe, ft, min(k, ft.shape[0]))
    knn_pred = yt[idx].mean(dim=1)
    out: dict[str, float] = {}
    for name, pred in (("ols", ols_pred), ("knn", knn_pred)):
        for metric in (rmse, mae, nmad):
            out[f"{name}_{metric.__name__}"] = float(metric(pred, ye))
    return out


def representation_geometry_report(
    features: Any,
    target: Any,
    *,
    k: int = 10,
    readouts: bool = True,
    seed: int = 0,
) -> dict[str, float]:
    """:func:`neighbour_target_gap`, :func:`target_ordering` and the frozen readouts as floats.

    The first two can move in opposite directions: report both, not one quality score.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import representation_geometry_report
        >>> _ = torch.manual_seed(0)
        >>> features = torch.randn(200, 3)
        >>> report = representation_geometry_report(
        ...     features, features[:, 0], k=5, readouts=False
        ... )
        >>> sorted(report)
        ['neighbour_target_gap', 'target_ordering']
    """
    out = {
        "neighbour_target_gap": float(neighbour_target_gap(features, target, k=k)),
        "target_ordering": float(target_ordering(features, target, seed=seed)),
    }
    if readouts:
        out.update(frozen_readout_metrics(features, target, seed=seed))
    return out
