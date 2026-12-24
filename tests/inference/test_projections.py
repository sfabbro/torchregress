"""Projections onto the simplex and the monotone CDFs, against SciPy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from torch import Tensor

from torchregress.inference._projections import project_monotone_cdf, project_simplex
from torchregress.utils.quadratic import box_program

F64 = torch.float64


def _problem(k: int, seed: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    root = torch.randn(k, k, generator=g, dtype=F64)
    point = 0.5 * torch.randn(k, generator=g, dtype=F64) + 1.0 / k
    return point, root @ root.T + 0.1 * torch.eye(k, dtype=F64)


def _best(point: Tensor, metric: Tensor, constraints: Sequence[Any]) -> tuple[Any, float]:
    """The objective and its minimum by sequential quadratic programming."""
    x, m = point.numpy(), metric.numpy()

    def objective(t: np.ndarray) -> float:
        return 0.5 * (t - x) @ m @ (t - x)

    k = len(x)
    options = {"ftol": 1e-15, "maxiter": 1000}
    start = np.full(k, 1.0 / k)
    kwargs: dict[str, Any] = {"bounds": [(0, 1)] * k, "constraints": constraints}
    return objective, minimize(objective, start, method="SLSQP", options=options, **kwargs).fun


@pytest.mark.parametrize("seed", range(8))
def test_simplex_in_a_metric(seed: int) -> None:
    x, metric = _problem(6, seed)
    p = project_simplex(x, metric)
    objective, best = _best(x, metric, [{"type": "eq", "fun": lambda t: t.sum() - 1.0}])
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-12)
    assert bool((p >= 0.0).all())
    assert objective(p.numpy()) <= best + 1e-10


@pytest.mark.parametrize("seed", range(8))
def test_monotone_cdf_in_a_metric(seed: int) -> None:
    x, metric = _problem(5, seed)
    p = project_monotone_cdf(x, metric)
    steps = [{"type": "ineq", "fun": lambda t, i=i: t[i + 1] - t[i]} for i in range(4)]
    objective, best = _best(x, metric, steps)
    assert bool((p.diff() >= -1e-12).all()) and p[0] >= -1e-12 and p[-1] <= 1.0 + 1e-12
    assert objective(p.numpy()) <= best + 1e-10


def test_euclidean_simplex_matches_the_quadratic_program() -> None:
    x = torch.randn(4, 7, generator=torch.Generator().manual_seed(3), dtype=F64)
    got = project_simplex(x)
    want = torch.stack([project_simplex(row, torch.eye(7, dtype=F64)) for row in x])
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-10)
    assert project_simplex(torch.randn(2, 3, 5)).shape == (2, 3, 5)


def test_valid_points_do_not_move() -> None:
    masses = torch.tensor([0.2, 0.3, 0.5], dtype=F64)
    torch.testing.assert_close(project_simplex(masses), masses)
    torch.testing.assert_close(project_simplex(masses, torch.eye(3, dtype=F64)), masses)
    cdf = torch.tensor([0.1, 0.4, 0.4, 0.9], dtype=F64)
    torch.testing.assert_close(project_monotone_cdf(cdf), cdf, rtol=0.0, atol=1e-12)


def test_wrong_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="metric must be"):
        project_simplex(torch.ones(3), torch.eye(2))
    with pytest.raises(ValueError, match="one point"):
        project_monotone_cdf(torch.ones(2, 3))
    with pytest.raises(ValueError, match="one point"):
        project_simplex(torch.ones(2, 3), torch.eye(3))


def test_box_program_stops_at_the_bounds() -> None:
    zeros, ones = torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64)
    linear = torch.tensor([-4.0, 1.0], dtype=F64)  # free optimum at (2, -0.5)
    x = box_program(2.0 * torch.eye(2, dtype=F64), linear, zeros, ones, zeros)
    torch.testing.assert_close(x, torch.tensor([1.0, 0.0], dtype=F64))
