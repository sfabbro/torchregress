"""Bootstrap intervals over blocks of correlated rows."""

from __future__ import annotations

import numpy as np
import pytest

from torchregress.metrics import (
    block_bootstrap_ci,
    block_bootstrap_indices,
)


def test_block_bootstrap_indices_resample_whole_blocks() -> None:
    blocks = np.array(["a", "a", "b", "c", "c", "c"])
    draws = list(block_bootstrap_indices(blocks, 50, seed=1))
    sizes = {"a": 2, "b": 1, "c": 3}
    for idx in draws:
        picked = blocks[idx]
        for lab, n in sizes.items():  # each block enters whole, any number of times
            assert (picked == lab).sum() % n == 0
        assert len(np.unique(blocks[idx])) <= 3
    again = list(block_bootstrap_indices(blocks, 50, seed=1))
    assert all(np.array_equal(a, b) for a, b in zip(draws, again))
    with pytest.raises(ValueError, match="nonempty"):
        next(block_bootstrap_indices([], 1))


def test_block_bootstrap_ci_widens_for_correlated_blocks() -> None:
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(40), 25)  # 40 blocks of 25 rows
    shared = rng.normal(size=40)[blocks]  # a common shift per block
    x = shared + 0.1 * rng.normal(size=blocks.size)
    blocked = block_bootstrap_ci(lambda i: x[i].mean(), blocks, n_boot=400, seed=0)
    iid = block_bootstrap_ci(lambda i: x[i].mean(), np.arange(x.size), n_boot=400, seed=0)
    assert blocked["value"][0] == pytest.approx(x.mean())
    assert blocked["lower"][0] < x.mean() < blocked["upper"][0]
    # Treating rows as independent understates the error about five-fold here.
    assert blocked["se"][0] > 3 * iid["se"][0]
    assert int(blocked["n_blocks"]) == 40


def test_block_bootstrap_ci_vector_statistic_and_paired_difference() -> None:
    rng = np.random.default_rng(3)
    blocks = np.repeat(np.arange(30), 10)
    a = rng.normal(size=blocks.size) + rng.normal(size=30)[blocks]
    b = a + 0.2  # the same rows, a fixed offset: the paired difference is exact
    out = block_bootstrap_ci(
        lambda i: [a[i].mean(), b[i].mean(), (b[i] - a[i]).mean()], blocks, n_boot=200, seed=0
    )
    assert out["value"].shape == (3,)
    assert out["lower"][2] == pytest.approx(0.2) and out["upper"][2] == pytest.approx(0.2)
    assert out["se"][0] > 0.05
    nan_on_empty = block_bootstrap_ci(
        lambda i: np.nan if (blocks[i] == 0).sum() == 0 else 1.0, blocks, n_boot=100, seed=0
    )
    assert 0 < nan_on_empty["n_finite"][0] < 100
