"""
Unit tests for torchregress.constraints.heads, and the torch constraint recipe that
replaced the positivity, bound and simplex heads in 0.7.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import constraints, transform_to
from torch.distributions.transforms import SoftplusTransform

from torchregress.constraints.heads import NonCrossingSort

# ═══════════════════════════════════════════════════════════════════════════════
# The recipe: torch's constraint algebra maps raw outputs onto each set
# ═══════════════════════════════════════════════════════════════════════════════


class TestTorchConstraintRecipe:
    def test_interval_is_a_scaled_sigmoid(self) -> None:
        raw = torch.randn(8, 1)
        mapped = transform_to(constraints.interval(-2.0, 3.0))(raw)
        torch.testing.assert_close(mapped, -2.0 + 5.0 * torch.sigmoid(raw))

    def test_positive_softplus_and_simplex(self) -> None:
        raw = torch.randn(8, 4) * 30
        assert (SoftplusTransform()(raw) >= 0).all()
        assert (transform_to(constraints.positive)(raw) >= 0).all()
        w = transform_to(constraints.simplex)(raw)
        assert (w >= 0).all()
        torch.testing.assert_close(w.sum(-1), torch.ones(8))

    def test_a_head_that_splits_its_output(self) -> None:
        linear = nn.Linear(3, 5)
        raw = linear(torch.randn(6, 3))
        mass, frac, weights = raw.split([1, 1, 3], dim=-1)
        mass = SoftplusTransform()(mass)
        frac = transform_to(constraints.interval(0.0, 1.0))(frac)
        weights = transform_to(constraints.simplex)(weights)
        assert (mass >= 0).all() and ((frac > 0) & (frac < 1)).all()
        torch.testing.assert_close(weights.sum(-1), torch.ones(6), atol=1e-6, rtol=0)
        (mass.sum() + frac.sum() + weights[:, 0].sum()).backward()
        assert linear.weight.grad is not None

    def test_spectral_norm_from_torch(self) -> None:
        layer = nn.utils.parametrizations.spectral_norm(nn.Linear(3, 2))
        assert "weight" in layer.parametrizations
        assert layer(torch.randn(4, 3)).shape == (4, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# NonCrossingSort
# ═══════════════════════════════════════════════════════════════════════════════


class TestNonCrossingSort:
    def test_outputs_are_sorted(self) -> None:
        """Outputs are sorted along the specified dimension."""
        head = NonCrossingSort(dim=-1)
        x = torch.tensor([[3.0, 1.0, 2.0], [5.0, 0.0, 4.0]])
        out = head(x)
        assert torch.equal(out, torch.tensor([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0]]))

    def test_custom_dim(self) -> None:
        """Sort along dim=0."""
        head = NonCrossingSort(dim=0)
        x = torch.tensor([[3.0, 1.0], [1.0, 4.0], [2.0, 0.0]])
        out = head(x)
        assert (out[0] <= out[1]).all()
        assert (out[1] <= out[2]).all()  # noqa: RUF015

    def test_default_dim(self) -> None:
        """Default dim=-1."""
        head = NonCrossingSort()
        assert head.dim == -1
