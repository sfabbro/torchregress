"""The distribution with CDF R(F(y)) that the PIT calibrators return."""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from torchregress.distributions import Empirical, from_table, interval, mixture, to_table
from torchregress.distributions._affine import scale_about
from torchregress.distributions._recalibrated import _MAX_KNOTS, Recalibrated, pit_map

F64 = torch.float64


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _identity() -> tuple[tuple[float, ...], tuple[float, ...]]:
    return (0.0, 0.25, 1.0), (0.0, 0.25, 1.0)


def test_pit_map_knots() -> None:
    u, r = pit_map(torch.tensor([0.2, 0.2, 0.6, 0.9], dtype=F64))
    assert u == (0.0, 0.2, 0.6, 0.9, 1.0)
    # ties share the mean of their levels (i + 1/2) / n
    assert r == pytest.approx((0.0, 0.25, 0.625, 0.875, 1.0))
    u, r = pit_map(torch.rand(5000, generator=_g(), dtype=F64))
    assert len(u) == len(r) == _MAX_KNOTS + 2
    assert all(b > a for a, b in zip(u, u[1:])) and all(b > a for a, b in zip(r, r[1:]))
    with pytest.raises(ValueError, match="at least one"):
        pit_map(torch.zeros(0))


def test_identity_map_returns_the_base_law() -> None:
    base = D.Normal(torch.randn(6, generator=_g(), dtype=F64), 2.0)
    out = Recalibrated(base, (_identity(),))
    y = torch.randn(3, 6, generator=_g(1), dtype=F64)
    torch.testing.assert_close(out.cdf(y), base.cdf(y))
    torch.testing.assert_close(out.log_prob(y), base.log_prob(y))
    q = torch.rand(3, 6, generator=_g(2), dtype=F64)
    torch.testing.assert_close(out.icdf(q), base.icdf(q))
    torch.testing.assert_close(out.mean, base.mean, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out.variance, base.variance.expand(6), rtol=1e-4, atol=1e-4)


def test_moments_match_draws_and_cells_pick_their_maps() -> None:
    wide = pit_map(torch.distributions.Normal(0.0, 2.0).cdf(torch.randn(4000, generator=_g())))
    narrow = pit_map(torch.distributions.Normal(0.0, 0.5).cdf(torch.randn(4000, generator=_g(1))))
    base = D.Normal(torch.zeros(2, dtype=F64), 1.0)
    out = Recalibrated(base, (wide, narrow), torch.tensor([0, 1]))
    torch.manual_seed(0)
    draws = out.sample((40000,))
    torch.testing.assert_close(out.mean, draws.mean(0), rtol=0.0, atol=0.03)
    torch.testing.assert_close(out.variance, draws.var(0), rtol=0.05, atol=0.0)
    # cell 0's map was fitted where the model was twice too wide, cell 1's where it was
    # twice too narrow
    assert out.variance[0] < 0.5 and out.variance[1] > 2.0
    lo, hi = interval(out, alpha=0.1)
    torch.testing.assert_close(out.cdf(hi) - out.cdf(lo), torch.full((2,), 0.9, dtype=F64))


def test_bases_without_icdf_and_with_sample_shaped_values() -> None:
    maps = (pit_map(torch.rand(300, generator=_g(), dtype=F64)),)
    mix = mixture(
        [D.Normal(torch.zeros(4, dtype=F64), 1.0), D.Laplace(torch.ones(4, dtype=F64), 1.0)]
    )
    out = Recalibrated(mix, maps)
    q = torch.rand(5, 4, generator=_g(1), dtype=F64)
    torch.testing.assert_close(out.cdf(out.icdf(q)), q, rtol=1e-6, atol=1e-6)
    drawn = Recalibrated(Empirical(torch.randn(200, 4, generator=_g(2), dtype=F64)), maps)
    assert drawn.icdf(q).shape == (5, 4) and drawn.mean.shape == (4,)


def test_table_round_trip() -> None:
    base = D.Normal(torch.randn(5, generator=_g(), dtype=F64), 1.0)
    maps = (pit_map(torch.rand(200, generator=_g(1))), pit_map(torch.rand(200, generator=_g(2))))
    for d in (
        Recalibrated(base, maps, torch.tensor([0, 1, 1, 0, 1])),
        scale_about(D.Gamma(torch.ones(5, dtype=F64), 2.0), 0.5, torch.full((5,), 2.0, dtype=F64)),
    ):
        columns, meta = to_table(d)
        back = from_table(columns, meta)
        assert type(back) is type(d)
        y = torch.rand(5, generator=_g(3), dtype=F64) + 0.2
        torch.testing.assert_close(back.cdf(y), d.cdf(y))


def test_float32_base_with_extreme_calibration_pits_has_finite_moments() -> None:
    # Calibration PITs within float32 rounding of 0 or 1 put knots at levels that
    # round to 0 or 1 in float32, where the base quantile is infinite.
    base = D.Normal(torch.zeros(4), torch.full((4,), 0.05))
    y = torch.randn(400, generator=_g(2))
    pit = D.Normal(0.0, 0.05).cdf(y).to(F64)
    assert bool(((pit < 1e-7) | (pit > 1 - 1e-7)).any())
    out = Recalibrated(base, (pit_map(pit),))
    assert out.mean.dtype == torch.float32
    assert bool(torch.isfinite(out.mean).all()) and bool(torch.isfinite(out.stddev).all())
    assert out.icdf(torch.zeros(4)).eq(-torch.inf).all()
    assert out.icdf(torch.ones(4)).eq(torch.inf).all()
