"""Do frozen features carry the target? Neighbourhoods, ordering and simple readouts."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..utils.numerics import median
from .point import mae, nmad, rmse

# Distance rows are computed in chunks of about this many (row, column) cells, so
# peak memory is O(chunk * N) rather than O(N^2) (2**24 float64 cells = 128 MiB).
_DISTANCE_CHUNK_CELLS = 1 << 24


def _as_float64(x: Any) -> Tensor:
    """Float64 tensor on the input's device (CPU for NumPy/array-like input)."""
    return torch.as_tensor(x, dtype=torch.float64).detach()


def _row_chunk(n_columns: int) -> int:
    return max(1, _DISTANCE_CHUNK_CELLS // max(1, n_columns))


def _standardize(features: Tensor) -> Tensor:
    mu = features.mean(dim=0, keepdim=True)
    sd = features.std(dim=0, keepdim=True).clamp_min(1e-12)
    return (features - mu) / sd


def _knn_indices(queries: Tensor, reference: Tensor, k: int, *, exclude_self: bool) -> Tensor:
    """Indices of the ``k`` nearest ``reference`` rows for each query row.

    Row chunks of :func:`torch.cdist` keep memory at O(chunk * N_ref).  With
    ``exclude_self`` the queries are ``reference`` itself and each row's own
    index is excluded.
    """
    n = queries.shape[0]
    chunk = _row_chunk(reference.shape[0])
    out = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        d = torch.cdist(queries[start:stop], reference)
        if exclude_self:
            rows = torch.arange(stop - start, device=d.device)
            d[rows, rows + start] = float("inf")
        out.append(torch.topk(d, k, dim=1, largest=False).indices)
    return torch.cat(out)


def neighbour_target_gap(features: Any, target: Any, *, k: int = 10) -> Tensor:
    r"""How different the targets of neighbours in feature space are.

    .. math::
        \frac{1}{\operatorname{sd}(y)}\, \operatorname*{median}_i\,
        \frac1k \sum_{j \in N_k(i)} |y_i - y_j|

    with :math:`N_k(i)` the ``k`` nearest rows in the standardized features (Euclidean). Lower
    means that nearby features have nearby targets. Memory grows as the chunk size times ``N``.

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
    f = _as_float64(features)
    y = _as_float64(target).reshape(-1).to(f.device)
    if f.dim() != 2 or f.shape[0] != y.numel():
        raise ValueError("features must be [N, D] with N matching target")
    if k < 1 or k >= f.shape[0]:
        raise ValueError("k must be in [1, N-1]")
    f = _standardize(f)
    idx = _knn_indices(f, f, k, exclude_self=True)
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

    f = _as_float64(features)
    y = _as_float64(target).reshape(-1).to(f.device)
    if f.dim() != 2 or f.shape[0] != y.numel():
        raise ValueError("features must be [N, D] with N matching target")
    f = _standardize(f)
    n = f.shape[0]
    fd_parts: list[Tensor] = []
    td_parts: list[Tensor] = []
    if n * (n - 1) // 2 <= max_pairs:
        chunk = _row_chunk(n)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            d = torch.cdist(f[start:stop], f)
            dy = (y[start:stop, None] - y[None, :]).abs()
            rows = torch.arange(start, stop, device=f.device)
            upper = rows[:, None] < torch.arange(n, device=f.device)[None, :]
            fd_parts.append(d[upper])
            td_parts.append(dy[upper])
    else:
        rng = np.random.default_rng(seed)
        i_np = rng.integers(0, n, size=max_pairs)
        j_np = rng.integers(0, n, size=max_pairs)
        keep = i_np != j_np
        i = torch.as_tensor(i_np[keep], device=f.device)
        j = torch.as_tensor(j_np[keep], device=f.device)
        chunk = _row_chunk(f.shape[1])
        for start in range(0, i.numel(), chunk):
            ii, jj = i[start : start + chunk], j[start : start + chunk]
            fd_parts.append(torch.linalg.vector_norm(f[ii] - f[jj], dim=1))
            td_parts.append((y[ii] - y[jj]).abs())
    fd = torch.cat(fd_parts).cpu().numpy() if fd_parts else np.empty(0)
    td = torch.cat(td_parts).cpu().numpy() if td_parts else np.empty(0)
    if len(fd) < 2:
        return torch.tensor(float("nan"), dtype=torch.float64)
    return torch.tensor(float(spearmanr(fd, td).statistic), dtype=torch.float64)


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
    the readouts on validation rows. The neighbour search runs in chunks of test rows.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import frozen_readout_metrics
        >>> _ = torch.manual_seed(0)
        >>> features = torch.randn(300, 4)
        >>> target = features[:, 0] + 0.1 * torch.randn(300)
        >>> sorted(frozen_readout_metrics(features, target, k=10))
        ['knn_mae', 'knn_nmad', 'knn_rmse', 'ols_mae', 'ols_nmad', 'ols_rmse']
    """
    f = _as_float64(features)
    y = _as_float64(target).reshape(-1).to(f.device)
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
    idx = _knn_indices(fe, ft, min(k, ft.shape[0]), exclude_self=False)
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
