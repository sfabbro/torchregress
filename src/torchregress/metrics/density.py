"""Generic calibration and binned-distribution diagnostics.

These functions are not astronomy-specific; they are used by general
conditional-density and survival/ordinal workflows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor


def _as_1d(x: Any, name: str) -> Tensor:
    t = torch.as_tensor(x, dtype=torch.float64).detach().cpu()
    if t.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} must contain finite values")
    return t


def pit_cvm(pit: Any, *, normalized: bool = False) -> Tensor:
    """Cramér--von Mises distance of PIT values from Uniform(0, 1).

    ``CvM = ∫_0^1 (F_hat(u) - u)^2 du`` evaluated exactly from the sorted PIT
    values.  The expected value for ``N`` independent uniform PIT values is
    ``1 / (6 N)``; set ``normalized=True`` to divide by that reference.

    Examples:
        >>> import torch
        >>> from torchregress.metrics import pit_cvm
        >>> _ = torch.manual_seed(0)
        >>> round(float(pit_cvm(torch.rand(1000), normalized=True)), 1)  # about 1 when uniform
        0.2
    """
    u = _as_1d(pit, "pit")
    if u.numel() == 0:
        raise ValueError("pit must contain at least one value")
    if not bool(((u >= 0) & (u <= 1)).all()):
        raise ValueError("pit values must be between 0 and 1")
    u, _ = torch.sort(u)
    n = u.numel()
    # Piecewise-constant empirical CDF: F=i/n on [u_i, u_{i+1}], with F=0 on
    # [0, u_0] and F=1 on [u_{n-1}, 1].
    boundaries = torch.cat([torch.zeros(1, dtype=u.dtype), u, torch.ones(1, dtype=u.dtype)])
    f_values = torch.cat(
        [torch.zeros(1, dtype=u.dtype), torch.arange(1, n + 1, dtype=u.dtype) / n]
    )  # F on [boundary_i, boundary_{i+1}], length n+1
    widths = boundaries[1:] - boundaries[:-1]
    integral_f2 = (f_values**2 * widths).sum()
    # ∫ u F(u) du: F is constant over each interval.
    integral_uf = (f_values * (boundaries[1:] ** 2 - boundaries[:-1] ** 2) / 2.0).sum()
    cvm = (integral_f2 - 2.0 * integral_uf + 1.0 / 3.0).clamp_min(0.0)
    return cvm * (6.0 * n) if normalized else cvm


def paired_bootstrap_ci(
    a: Any,
    b: Any,
    *,
    n_boot: int = 2000,
    alpha: float = 0.32,
    seed: Optional[int] = None,
) -> tuple[float, float, float]:
    """Paired percentile bootstrap interval for ``mean(a - b)``.

    Returns ``(difference, lower, upper)``.  The default 68% interval matches
    the paper's use of the 16th--84th percentiles.  This describes test-sample
    uncertainty only; it does not include retraining variation.

    Examples:
        >>> import numpy as np
        >>> from torchregress.metrics import paired_bootstrap_ci
        >>> rng = np.random.default_rng(0)
        >>> a = rng.normal(1.0, 0.1, 200)
        >>> b = a - 0.2 + rng.normal(0.0, 0.1, 200)
        >>> diff, lower, upper = paired_bootstrap_ci(a, b, seed=0)
        >>> round(diff, 2), lower < diff < upper
        (0.21, True)
    """
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if aa.shape != bb.shape:
        raise ValueError("a and b must have the same shape")
    if not aa.size or not np.isfinite(aa).all() or not np.isfinite(bb).all():
        raise ValueError("paired samples must be nonempty and finite")
    if not isinstance(n_boot, int) or n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("n_boot must be positive and alpha must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    diffs = aa - bb
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, len(diffs), size=len(diffs))
        boot[i] = diffs[idx].mean()
    lower, upper = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(diffs.mean()), float(lower), float(upper)


def block_bootstrap_indices(
    blocks: Any, n_boot: int, *, seed: Optional[int] = None
) -> Iterator[np.ndarray]:
    """Row indices of ``n_boot`` block-bootstrap draws.

    Each draw picks ``B`` of the ``B`` distinct block labels with replacement and
    returns the rows of every picked block (a block drawn twice appears twice).
    Rows in one block (a sky patch, a field, a subject) stay together, so the
    draws keep within-block dependence. Feed the same draws to several
    estimators for paired comparisons.

    Examples:
        >>> import numpy as np
        >>> from torchregress.metrics import block_bootstrap_indices
        >>> blocks = np.array([0, 0, 1, 1, 2, 2])
        >>> draws = list(block_bootstrap_indices(blocks, 3, seed=0))
        >>> len(draws), all(len(d) == 6 for d in draws)  # every block has two rows
        (3, True)
    """
    labels = np.asarray(blocks).reshape(-1)
    if labels.size == 0:
        raise ValueError("blocks must be nonempty")
    if not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    _, ids = np.unique(labels, return_inverse=True)
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(ids))]
    members = [order[starts[b] : starts[b + 1]] for b in range(len(starts) - 1)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        yield np.concatenate([members[b] for b in pick])


def block_bootstrap_ci(
    statistic: Callable[[np.ndarray], Any],
    blocks: Any,
    *,
    n_boot: int = 2000,
    alpha: float = 0.32,
    seed: Optional[int] = None,
) -> dict[str, np.ndarray]:
    """Block (cluster) bootstrap of any statistic of the rows.

    ``statistic(idx)`` returns a scalar or a 1-D vector computed on rows ``idx``;
    it is evaluated on all rows and on each :func:`block_bootstrap_indices`
    draw. Returns ``value``, the percentile interval ``lower``/``upper`` at
    level ``1 - alpha`` (default 68%), the bootstrap ``se``, and ``n_blocks``.
    Draws where a component is not finite (e.g. an empty subset) are left out
    of that component's interval; ``n_finite`` counts the draws kept.

    Examples:
        >>> import numpy as np
        >>> from torchregress.metrics import block_bootstrap_ci
        >>> rng = np.random.default_rng(0)
        >>> blocks = np.repeat(np.arange(20), 10)       # 20 groups of 10 rows
        >>> x = rng.normal(size=20)[blocks]
        >>> out = block_bootstrap_ci(lambda i: x[i].mean(), blocks, n_boot=200, seed=0)
        >>> sorted(out)
        ['lower', 'n_blocks', 'n_finite', 'se', 'upper', 'value']
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    labels = np.asarray(blocks).reshape(-1)
    value = np.atleast_1d(np.asarray(statistic(np.arange(labels.size)), np.float64))
    draws = np.stack(
        [
            np.atleast_1d(np.asarray(statistic(idx), np.float64))
            for idx in block_bootstrap_indices(labels, n_boot, seed=seed)
        ]
    )
    if draws.shape[1:] != value.shape:
        raise ValueError("statistic must return the same shape on every draw")
    lower, upper, se, kept = (np.full(value.shape, np.nan) for _ in range(4))
    for j in range(value.size):
        s = draws[:, j][np.isfinite(draws[:, j])]
        kept[j] = s.size
        if s.size:
            lower[j], upper[j] = np.quantile(s, [alpha / 2.0, 1.0 - alpha / 2.0])
        if s.size > 1:
            se[j] = s.std(ddof=1)
    return {
        "value": value,
        "lower": lower,
        "upper": upper,
        "se": se,
        "n_finite": kept,
        "n_blocks": np.asarray(len(np.unique(labels))),
    }
