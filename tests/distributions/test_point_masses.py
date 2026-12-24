"""Counts and limits in other units, on other scales and in mixtures.

A map moves a value and keeps its probability, so everything about the image follows from the
distribution of ``x``: only the density between two limits takes the slope of the map.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    Binomial,
    Distribution,
    Geometric,
    Independent,
    Laplace,
    NegativeBinomial,
    Normal,
    Poisson,
    TransformedDistribution,
)
from torch.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    IndependentTransform,
    PowerTransform,
    SigmoidTransform,
    Transform,
)

from torchregress.calibration import PITCalibrator
from torchregress.distributions import (
    ZeroInflatedPoisson,
    censor,
    interval,
    mixture,
    propagate,
    truncate,
)
from torchregress.distributions._support import atoms, log_density
from torchregress.distributions._univariate import _cdf_ends, _quantile
from torchregress.metrics import crps, nll

F64 = torch.float64
LOG = ExpTransform().inv
LOG1P = ComposeTransform([AffineTransform(1.0, 1.0), LOG])


def _power(exponent: float, like: Tensor) -> Transform:
    return PowerTransform(like.new_tensor(exponent))


COUNTS: dict[str, Callable[[Tensor], Distribution]] = {
    "Poisson": Poisson,
    "NegativeBinomial": lambda r: NegativeBinomial(r, torch.full_like(r, 0.4)),
    "ZeroInflatedPoisson": lambda r: ZeroInflatedPoisson(r, torch.zeros_like(r)),
    "truncated": lambda r: truncate(Poisson(r), low=1.5),
    "censored": lambda r: censor(Poisson(r), high=6.0),
    "censored[low]": lambda r: censor(NegativeBinomial(r, torch.full_like(r, 0.4)), low=2.0),
    "mixture": lambda r: mixture([Poisson(r), Poisson(r + 9.0)]),
    "mixture[two families]": lambda r: mixture([Poisson(r), Geometric(1.0 / (1.0 + r))]),
    "mixture[one censored]": lambda r: mixture([Poisson(r), censor(Poisson(r), high=6.0)]),
}
LIGHT_TAILS = {"Poisson", "truncated", "censored", "mixture", "mixture[one censored]"}
MAPS: dict[str, Callable[[Tensor], Transform]] = {
    "2 + 3k": lambda like: AffineTransform(2.0, 3.0),
    "0.3k": lambda like: AffineTransform(0.0, 0.3),
    "1e4 + 0.7k": lambda like: AffineTransform(1e4, 0.7),
    "root": lambda like: _power(0.5, like),
    "log(1 + k)": lambda like: LOG1P,
    "exp": lambda like: ExpTransform(),
    "1 / (1 + k)": lambda like: ComposeTransform([AffineTransform(1.0, 1.0), _power(-1.0, like)]),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("units", MAPS)
@pytest.mark.parametrize("name", COUNTS)
def test_counts_under_a_map(name: str, units: str, dtype: torch.dtype) -> None:
    rate = torch.tensor([0.4, 2.5, 6.0], dtype=dtype)
    base, f = COUNTS[name](rate), MAPS[units](rate)
    k = torch.arange(0.0, 60.0, dtype=dtype)[:, None].expand(-1, 3)
    image, y, down = propagate(f, base), f(k), units.startswith("1 /")
    close = {"rtol": 2e-5 if dtype is torch.float32 else 1e-10, "atol": 2e-6}

    p = log_density(base, k)
    torch.testing.assert_close(image.log_prob(y), p, **close)
    torch.testing.assert_close(nll(image, y[3], reduction="none"), -p[3], **close)
    between = log_density(base, k + 0.5)  # 0, but beyond a limit
    torch.testing.assert_close(image.log_prob(f(k + 0.5)), between, **close)

    below, upto = _cdf_ends(base, k)
    want = (1.0 - upto, 1.0 - below) if down else (below, upto)
    for got, exact in zip(_cdf_ends(image, y), want, strict=True):
        torch.testing.assert_close(got, exact, rtol=0.0, atol=3e-6)

    low, high = (f(end) for end in interval(base, 0.1))
    got = interval(image, 0.1)
    torch.testing.assert_close(got, (high, low) if down else (low, high), rtol=1e-6, atol=0.0)

    if units == "exp" and name not in LIGHT_TAILS:
        return  # the CRPS is infinite
    at = torch.tensor([1.0, 3.0, 4.0], dtype=dtype)
    steps = (f(k.double() + 1.0) - f(k.double())).abs()
    exact = ((upto.double() - (k >= at).double()).square() * steps).sum(0)
    got = crps(image, f(at), reduction="none").double()
    torch.testing.assert_close(got, exact, rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("units", MAPS)
@pytest.mark.parametrize("cut", [4.0, 4.5])
@pytest.mark.parametrize("operator", [censor, truncate])
def test_limits_in_the_units_of_the_image(operator: Any, cut: float, units: str) -> None:
    """A limit set before the map and one set after it say the same."""
    rate = torch.tensor([0.4, 2.5, 6.0])
    base, f = Poisson(rate), MAPS[units](rate)
    cut = torch.tensor(cut)
    k = torch.arange(0.0, 20.0)[:, None].expand(-1, 3)
    for side, other in (("low", "high"), ("high", "low")):
        inner = operator(base, **{side: cut})
        x = inner._clamp(k) if operator is censor else k
        first = propagate(f, inner)
        after = operator(propagate(f, base), **{other if "/" in units else side: f(cut)})
        torch.testing.assert_close(after.log_prob(f(x)), log_density(inner, x))
        torch.testing.assert_close(first.log_prob(f(x)), log_density(inner, x))
        torch.testing.assert_close(interval(after, 0.2), interval(first, 0.2))


def test_maps_in_a_row() -> None:
    rate, k = torch.tensor([0.4, 2.5, 6.0], dtype=F64), torch.tensor([0.0, 3.0, 5.0], dtype=F64)
    units = AffineTransform(1.0, 0.5)
    for base, x in ((Poisson(rate), k), (censor(Normal(rate, 1.0), low=1.0), k.clamp_min(1.0))):
        for start in (propagate(units, base), TransformedDistribution(base, units)):
            image = propagate(units, propagate(ExpTransform(), start))
            y = units(ExpTransform()(units(x)))
            assert atoms(image) == min(2, atoms(base))
            slope = units.scale * units(x).exp() * units.scale
            limit = torch.ones_like(x, dtype=torch.bool) if x is k else x == 1.0
            want = log_density(base, x) - torch.where(limit, 0.0, slope.log())
            torch.testing.assert_close(image.log_prob(y), want)
            torch.testing.assert_close(_cdf_ends(image, y)[1], _cdf_ends(base, x)[1])


LIMITS: dict[str, tuple[float | None, float | None, Callable[[Tensor], Transform]]] = {
    "exp": (0.0, None, lambda like: ExpTransform()),
    "square": (0.0, 2.0, lambda like: _power(2.0, like)),  # at the end of the domain
    "root": (0.0, None, lambda like: _power(0.5, like)),
    "log(1 + x)": (0.0, None, lambda like: LOG1P),
    "log": (0.3, 2.0, lambda like: LOG),
    "sigmoid": (0.0, 1.0, lambda like: SigmoidTransform()),
    "1 / x": (0.5, 2.0, lambda like: _power(-1.0, like)),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("operator", [censor, truncate])
def test_limits_of_a_continuous_distribution_under_a_map(
    operator: Any, name: str, dtype: torch.dtype
) -> None:
    low, high, make = LIMITS[name]
    loc = torch.linspace(-0.5, 1.5, 6, dtype=dtype)
    base = operator(Laplace(loc, 0.8), low=low, high=high)
    f = make(loc)
    image, down = propagate(f, base), name.startswith("1 /")
    x = base._clamp(torch.arange(-8, 25, dtype=dtype)[:, None].expand(-1, 6) / 8.0)
    if operator is truncate:
        x = x[(x[:, 0] > (low or 0.0)) & (x[:, 0] < (high or 9.0))]
    y, close = f(x), {"rtol": 1e-4 if dtype is torch.float32 else 1e-9, "atol": 1e-5}

    limit = (x == base._clamp(torch.full_like(x, -9.0))) | (x == base._clamp(x + 9.0))
    slope = x.clone().requires_grad_()
    (slope,) = torch.autograd.grad(f(slope).sum(), slope)
    want = log_density(base, x) - torch.where(limit, 0.0, slope.abs().log())
    torch.testing.assert_close(image.log_prob(y), want, **close)

    below, upto = _cdf_ends(base, x)
    want = (1.0 - upto, 1.0 - below) if down else (below, upto)
    torch.testing.assert_close(_cdf_ends(image, y), want, **close)

    ends = tuple(f(end) for end in interval(base, 0.1))
    torch.testing.assert_close(interval(image, 0.1), ends[::-1] if down else ends, **close)

    torch.manual_seed(0)
    draws = f(base.sample((100,)))
    torch.manual_seed(0)
    torch.testing.assert_close(image.sample((100,)), draws)

    at = x[len(x) // 2]
    top = 40.0 if high is None else high
    grid = torch.cat([low + (top - low) * torch.linspace(0.0, 1.0, 40001) ** 2])[:, None]
    grid = torch.cat([grid.to(loc).expand(-1, 6), at[None]]).sort(0).values.double()
    wide = operator(Laplace(loc.double(), 0.8), low=low, high=high)
    cdf = _cdf_ends(wide, grid)[1]
    middle = 0.5 * (cdf[1:] + _cdf_ends(wide, grid)[1][:-1])
    size = (middle - (grid[:-1] >= at).double()).square()
    exact = (size * f(grid).diff(dim=0).abs().nan_to_num(0.0)).sum(0)
    got = crps(image, f(at), reduction="none").double()
    if name != "exp" or operator is censor:
        torch.testing.assert_close(got, exact, rtol=2e-3, atol=1e-5)


def test_a_mixture_takes_the_slope_of_the_map_only_between_its_limits() -> None:
    loc = torch.linspace(-0.5, 1.5, 5, dtype=F64)
    parts = [censor(Normal(loc, 1.0), low=0.0), censor(Laplace(-loc, 1.0), low=0.0)]
    same = [censor(Normal(loc, 1.0), low=0.0), censor(Normal(-loc, 2.0), low=0.0)]
    for group in (parts, same, [parts[0], Normal(loc, 0.5)]):
        image, base = propagate(ExpTransform(), mixture(group)), mixture(group)
        for x in (torch.full_like(loc, 0.4), torch.full_like(loc, 3.0)):
            torch.testing.assert_close(image.log_prob(x.exp()), base.log_prob(x) - x)
        zero, one = torch.zeros_like(loc), torch.ones_like(loc)
        torch.testing.assert_close(_cdf_ends(image, one), _cdf_ends(base, zero))
        torch.testing.assert_close(image.log_prob(one), base.log_prob(zero))  # slope 1 at x = 0
        torch.testing.assert_close(interval(image, 0.1)[1], interval(base, 0.1)[1].exp())


def test_limits_of_several_targets() -> None:
    loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, -1.0, 0.5]], dtype=F64)
    base = Independent(censor(Normal(loc, 1.0), low=0.5), 1)
    x = torch.tensor([[0.5, 0.7, 0.5], [0.5, 0.5, 3.0]], dtype=F64)
    slope = torch.where(x == 0.5, 0.0, x)
    want, seen = base.base_dist.log_prob(x) - slope, x > 0.6
    wrapped = IndependentTransform(ExpTransform(), 1)
    for image in (
        propagate(ExpTransform(), base),
        propagate(wrapped, base),
        TransformedDistribution(base, ExpTransform()),
        TransformedDistribution(base, wrapped),
    ):
        torch.testing.assert_close(nll(image, x.exp(), reduction="none"), -want.sum(-1))
        some = nll(image, x.exp(), mask=seen, reduction="none")
        torch.testing.assert_close(some, -torch.where(seen, want, 0.0).sum(-1))


def test_a_limit_that_is_a_value_of_the_base() -> None:
    """``truncate`` keeps the point mass at its own limit, and ``censor`` adds to it."""
    loc = torch.tensor([-0.5, 0.0, 1.0], dtype=F64)
    zero = torch.zeros_like(loc)
    limited = censor(Normal(loc, 1.0), low=0.0, high=2.0)
    torch.testing.assert_close(truncate(limited, low=0.0).log_mass, zero)
    torch.testing.assert_close(truncate(limited, low=0.0).log_prob(zero), limited.log_prob(zero))
    torch.testing.assert_close(
        censor(limited, high=2.0).log_prob(zero + 2.0), limited.log_prob(zero + 2.0)
    )
    image = truncate(propagate(ExpTransform(), limited), low=1.0)
    torch.testing.assert_close(image.log_prob(zero.exp()), limited.log_prob(zero))


def test_counts_with_different_supports_in_a_mixture() -> None:
    few, many = Binomial(torch.tensor(5.0), torch.tensor(0.5)), Poisson(torch.tensor(20.0))
    both = mixture([few, many])
    k = torch.arange(0.0, 60.0)
    cdf = 0.5 * (few.log_prob(k.clamp_max(5.0)).exp().cumsum(0).clamp_max(1.0))
    cdf = torch.where(k >= 5.0, 0.5, cdf) + 0.5 * many.log_prob(k).exp().cumsum(0)
    for level in (0.1, 0.45, 0.7, 0.95):
        want = k[(cdf >= level).nonzero()[0]].squeeze()
        assert _quantile(both, torch.tensor(level)) == want


def test_the_cdf_between_two_counts() -> None:
    below, upto = _cdf_ends(Poisson(torch.tensor(3.0)), torch.tensor([2.0, 2.5, 3.0]))
    torch.testing.assert_close(below, torch.tensor([0.199148, 0.423190, 0.423190]))
    torch.testing.assert_close(upto, torch.tensor([0.423190, 0.423190, 0.647232]))


def test_gradients_at_counts_and_limits() -> None:
    rate = torch.tensor([0.4, 2.5, 6.0], dtype=F64, requires_grad=True)
    k = torch.tensor([0.0, 3.0, 8.0], dtype=F64)
    (want,) = torch.autograd.grad(Poisson(rate).log_prob(k).sum(), rate)
    for f in (LOG1P, _power(0.5, rate)):  # the slope of the root is infinite at 0
        (got,) = torch.autograd.grad(propagate(f, Poisson(rate)).log_prob(f(k)).sum(), rate)
        torch.testing.assert_close(got, want)
        (got,) = torch.autograd.grad(crps(propagate(f, Poisson(rate)), f(k)), rate)
        assert got.isfinite().all()
    base = censor(Normal(rate, 1.0), low=0.0)
    (want,) = torch.autograd.grad(base.log_prob(k).sum(), rate, retain_graph=True)
    for f in (_power(2.0, rate), _power(0.5, rate), LOG1P):
        (got,) = torch.autograd.grad(
            propagate(f, base).log_prob(f(k)).sum(), rate, retain_graph=True
        )
        torch.testing.assert_close(got, want)


def test_calibration_refuses_counts_in_any_units() -> None:
    rate = torch.full((50,), 3.0)
    for units in (AffineTransform(1.0, 2.0), LOG1P):
        with pytest.raises(TypeError, match="needs a continuous distribution"):
            PITCalibrator().fit(propagate(units, Poisson(rate)), units(rate))
