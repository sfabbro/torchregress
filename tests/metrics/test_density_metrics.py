"""Tests for PIT, histogram CRPS and bootstrap diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchregress.distributions import Histogram
from torchregress.metrics import crps, paired_bootstrap_ci, pit_cvm


def _crps(edges, probs, target, reduction="none") -> np.ndarray:
    edges_t = torch.as_tensor(np.asarray(edges, dtype=np.float64))
    probs_t = torch.as_tensor(np.asarray(probs, dtype=np.float64))
    y = torch.as_tensor(np.asarray(target, dtype=np.float64))
    return crps(Histogram(edges_t, probs_t), y, reduction=reduction).numpy()


def test_pit_cvm_uniform_and_biased() -> None:
    rng = np.random.default_rng(0)
    u = rng.uniform(size=5000)
    cvm = float(pit_cvm(u))
    assert 0.0 <= cvm < 1.0 / (6.0 * 5000) * 4.0
    assert float(pit_cvm(u, normalized=True)) < 4.0
    assert float(pit_cvm(np.clip(u**0.5, 0, 1))) > cvm


def test_pit_cvm_exact_step() -> None:
    assert float(pit_cvm([0.5] * 100)) > 0.0


def test_histogram_crps_matches_trapezoid() -> None:
    p = np.array([[0.2, 0.5, 0.3], [0.0, 0.0, 1.0]])
    edges = np.array([0.0, 1.0, 2.0, 3.0])
    target = np.array([1.2, 2.8])
    value = float(_crps(edges, p, target, reduction="mean"))
    assert np.isfinite(value) and value >= 0.0
    cdf = np.concatenate([np.zeros((2, 1)), np.cumsum(p, axis=1)], axis=1)
    grid = np.linspace(0.0, 3.0, 30001)
    f = np.array([np.interp(grid, edges, row) for row in cdf])
    step = (grid[None, :] >= target[:, None]).astype(float)
    approx = np.trapezoid((f - step) ** 2, grid, axis=1).mean()
    assert abs(value - approx) < 1e-3


def test_paired_bootstrap_ci() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(0.2, 0.1, 1000)
    b = rng.normal(0.0, 0.1, 1000)
    diff, lower, upper = paired_bootstrap_ci(a, b, n_boot=500, seed=0)
    assert lower <= diff <= upper


def test_crps_uniform_outside_support_exact() -> None:
    # For Uniform(0, 1), CRPS is |y-.5| - 1/6 outside support.
    values = _crps([0.0, 1.0], [[1.0]] * 4, [-2.0, 0.0, 1.0, 3.0])
    np.testing.assert_allclose(values, [7 / 3, 1 / 3, 1 / 3, 7 / 3], atol=1e-14)


def test_density_diagnostics_reject_invalid_inputs() -> None:
    for bad in [[float("nan")], [-0.01], [1.01]]:
        with pytest.raises(ValueError):
            pit_cvm(bad)
    for edges, probs in [([0.0, 1.0], [[0.0]]), ([0.0, 1.0], [[-0.1]]), ([1.0, 0.0], [[1.0]])]:
        with pytest.raises(ValueError):
            Histogram(torch.tensor(edges), torch.tensor(probs))
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])


def _crps_binned_reference_loop(bin_edges, cdf, target):
    """A per-row, per-bin loop, kept as an exact reference."""
    edges = torch.as_tensor(bin_edges, dtype=torch.float64)
    c = torch.as_tensor(cdf, dtype=torch.float64)
    y = torch.as_tensor(target, dtype=torch.float64)

    def sq(fa, fb, width):
        return width * (fa**2 + fa * fb + fb**2) / 3.0

    widths = edges[1:] - edges[:-1]
    fa, fb = c[:, :-1], c[:, 1:]
    values = torch.zeros(y.numel(), dtype=torch.float64)
    for i in range(y.numel()):
        yi = float(y[i])
        if yi <= float(edges[0]):
            values[i] = edges[0] - yi + sq(1.0 - fa[i], 1.0 - fb[i], widths).sum()
            continue
        if yi >= float(edges[-1]):
            values[i] = yi - edges[-1] + sq(fa[i], fb[i], widths).sum()
            continue
        total = torch.zeros((), dtype=torch.float64)
        for j in range(len(widths)):
            a, b = float(edges[j]), float(edges[j + 1])
            if b <= yi:
                total = total + sq(fa[i, j], fb[i, j], widths[j])
            elif a >= yi:
                total = total + sq(1.0 - fa[i, j], 1.0 - fb[i, j], widths[j])
            else:
                fy = fa[i, j] + (yi - a) / (b - a) * (fb[i, j] - fa[i, j])
                total = total + sq(fa[i, j], fy, torch.as_tensor(yi - a, dtype=torch.float64))
                total = total + sq(
                    1.0 - fy, 1.0 - fb[i, j], torch.as_tensor(b - yi, dtype=torch.float64)
                )
        values[i] = total
    return values.numpy()


def test_histogram_crps_matches_reference_loop() -> None:
    rng = np.random.default_rng(0)
    n = 500
    edges = np.linspace(-3.0, 3.0, 65)
    probs = rng.dirichlet(np.ones(64), n)
    cdf = np.concatenate([np.zeros((n, 1)), np.cumsum(probs, axis=1)], axis=1)
    target = rng.normal(size=n) * 1.5
    target[:5] = [-3.0, 3.0, edges[10], -7.0, 9.0]  # on edges and outside the range
    got = _crps(edges, probs, target)
    ref = _crps_binned_reference_loop(edges, cdf, target)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12)
    assert float(_crps(edges, probs, target, "mean")) == pytest.approx(ref.mean(), abs=1e-12)
    assert float(_crps(edges, probs, target, "sum")) == pytest.approx(ref.sum(), abs=1e-9)


def test_histogram_crps_matches_quadrature() -> None:
    from scipy.integrate import quad

    edges = np.array([-1.0, -0.7, 0.0, 0.05, 1.3, 2.0])  # unequal widths
    probs = np.array([[0.1, 0.0, 0.5, 0.0, 0.4], [0.0, 0.0, 1.0, 0.0, 0.0]])  # empty bins
    cdf = np.concatenate([np.zeros((2, 1)), np.cumsum(probs, axis=1)], axis=1)
    targets = [-2.5, -1.0, 0.0, 0.03, 1.3, 2.0, 4.0]
    for p_row, row in zip(probs, cdf):
        got = _crps(edges, np.repeat(p_row[None, :], len(targets), axis=0), targets)
        for y, value in zip(targets, got):
            lo, hi = min(edges[0], y), max(edges[-1], y)
            points = sorted(set(edges.tolist() + [y]))

            def integrand(z: float, y: float = y, row: np.ndarray = row) -> float:
                f = float(np.interp(z, edges, row))
                return (f - float(z >= y)) ** 2

            ref, _ = quad(integrand, lo, hi, points=points, limit=200, epsabs=1e-13)
            assert value == pytest.approx(ref, abs=1e-10)


def test_histogram_with_per_row_edges() -> None:
    rng = np.random.default_rng(3)
    edges = np.sort(rng.uniform(-2, 2, size=(20, 9)), axis=1)
    probs = rng.dirichlet(np.ones(8), 20)
    target = rng.uniform(-2.5, 2.5, size=20)
    got = _crps(edges, probs, target)
    for i in range(20):
        one = _crps(edges[i], probs[i : i + 1], target[i : i + 1])
        np.testing.assert_allclose(got[i], one[0], atol=1e-12)


def test_block_bootstrap_indices_resample_whole_blocks() -> None:
    from torchregress.metrics import block_bootstrap_indices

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
    from torchregress.metrics import block_bootstrap_ci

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
    from torchregress.metrics import block_bootstrap_ci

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
