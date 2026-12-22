"""Bootstrap intervals of any statistic of grouped rows."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Optional

import numpy as np

__all__ = ["block_bootstrap_ci", "block_bootstrap_indices"]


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
