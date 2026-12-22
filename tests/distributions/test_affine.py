"""Affine maps of a distribution's outcome, which the post-hoc calibrators return.

``scale_about(d, c, k)`` is the law of ``c + k (Y - c)`` and ``shift(d, delta)`` that of
``Y + delta``; ``propagate(AffineTransform(loc, k), d)`` is that of ``loc + k Y``. Every case is checked through draws of ``d`` mapped forward: the CDF and
the density of the result there against those of ``d``, and the moments where ``d``
has them.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from torchregress.distributions import propagate, tree_map
from torchregress.distributions._affine import AffineTransformed, scale_about, shift
from torchregress.distributions.operators import Censored, Mixture, Truncated, _cdf

from ._cases import CASES, N

F64 = torch.float64

EXTRA = {
    "Mixture": lambda: Mixture(
        [D.Normal(torch.zeros(N, dtype=F64), 1.0), D.Laplace(torch.ones(N, dtype=F64), 2.0)]
    ),
    "Censored": lambda: Censored(
        D.Normal(torch.zeros(N, dtype=F64), 1.0), torch.full((N,), -0.5, dtype=F64), None
    ),
    "Truncated": lambda: Truncated(
        D.Normal(torch.zeros(N, dtype=F64), 1.0), None, torch.full((N,), 1.0, dtype=F64)
    ),
}
ALL = {**CASES, **EXTRA}

# The same family after the map: loc and scale move, shape parameters stay.
SAME_FAMILY = {
    "Normal",
    "Normal_float_scale",
    "Laplace",
    "Cauchy",
    "Gumbel",
    "StudentT",
    "Uniform",
    "Independent",
    "MixtureSameFamily",
    "MixtureSameFamily_shared_weights",
    "SkewNormal",
    "SkewT",
    "JohnsonSU",
    "SinhArcsinh",
    "GEV",
    "AsymmetricLaplace",
    "Empirical",
    "QuantileDistribution",
    "Histogram",
    *EXTRA,
}


def _scalar_continuous(d: D.Distribution) -> bool:
    base = d.base_dist if isinstance(d, D.Independent) else d
    try:
        discrete = base.support.is_discrete
    except NotImplementedError:
        discrete = False
    return not discrete and not base.event_shape


CONTINUOUS = sorted(name for name, make in ALL.items() if _scalar_continuous(make()))


def _map(
    d: D.Distribution, how: str
) -> tuple[D.Distribution, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mapped distribution, and ``center``, ``k`` and ``delta`` of the outcome map
    ``y = center + k (x - center) + delta``."""
    shape = d.batch_shape + d.event_shape
    g = torch.Generator().manual_seed(1)
    zero, one = torch.zeros(shape, dtype=F64), torch.ones(shape, dtype=F64)
    if how == "shift":
        delta = torch.randn(shape, generator=g, dtype=F64)
        return shift(d, delta), zero, one, delta
    center = torch.randn(shape, generator=g, dtype=F64)
    k = 0.5 + torch.rand(shape, generator=g, dtype=F64) * 2.0
    if how == "propagate":
        return propagate(D.AffineTransform(center, k), d), zero, k, center
    return scale_about(d, center, k), center, k, zero


def _forward(x: torch.Tensor, center: torch.Tensor, k: torch.Tensor, delta: torch.Tensor):
    # The expression the maps evaluate, so that atoms land on the same floats.
    return center + k * (x.to(k.dtype) - center) + delta


@pytest.mark.parametrize("how", ["shift", "scale_about", "propagate"])
@pytest.mark.parametrize("name", CONTINUOUS)
def test_mapped_law_matches_the_change_of_variables(name: str, how: str) -> None:
    d = ALL[name]()
    out, center, slope, delta = _map(d, how)
    assert out.batch_shape == d.batch_shape and out.event_shape == d.event_shape
    if name in SAME_FAMILY:
        assert type(out) is type(d)
    else:
        assert isinstance(out, AffineTransformed)

    torch.manual_seed(0)
    try:
        x = d.sample((7,))
    except RuntimeError:  # torch cannot draw from a mixture with broadcast weights
        x = torch.randn((7,) + d.batch_shape + d.event_shape, dtype=F64)
    y = _forward(x, center, slope, delta)
    tol = {"rtol": 1e-7, "atol": 1e-7} if x.dtype == F64 else {"rtol": 1e-5, "atol": 1e-5}
    try:
        expected = _cdf(d, x)
    except NotImplementedError:
        expected = None
    if expected is not None and not isinstance(d, D.Independent):
        torch.testing.assert_close(_cdf(out, y), expected.to(y.dtype), **tol)
    try:
        log_p = d.log_prob(x)
    except NotImplementedError:
        return
    jacobian = slope.log()
    if isinstance(d, D.Independent):
        jacobian = jacobian.sum(-1)
    finite = torch.isfinite(log_p)
    if isinstance(d, Censored):  # the atom at the bound carries a mass, not a density
        finite &= x != d.low
    torch.testing.assert_close(
        out.log_prob(y)[finite].double(), (log_p - jacobian.to(log_p.dtype))[finite].double(), **tol
    )


@pytest.mark.parametrize("name", CONTINUOUS)
def test_moments_move_with_the_map(name: str) -> None:
    d = ALL[name]()
    try:
        mean, var = d.mean, d.variance
    except NotImplementedError:
        pytest.skip(f"{name} has no moments")
    if not (torch.isfinite(mean).all() and torch.isfinite(var).all()):
        pytest.skip(f"{name} has infinite moments")
    out, center, slope, delta = _map(d, "scale_about")
    torch.testing.assert_close(out.mean, _forward(mean, center, slope, delta), rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(out.variance, slope.square() * var, rtol=1e-7, atol=1e-7)


def test_scalar_maps_and_gradients() -> None:
    loc = torch.zeros(3, dtype=F64, requires_grad=True)
    d = D.Normal(loc, 2.0)
    out = scale_about(shift(d, 1.0), 1.0, 0.5)
    assert isinstance(out, D.Normal)
    torch.testing.assert_close(out.scale, torch.full((3,), 1.0, dtype=F64))
    out.log_prob(torch.ones(3, dtype=F64)).sum().backward()
    assert loc.grad is not None and torch.isfinite(loc.grad).all()


def test_fallback_is_a_pytree_node() -> None:
    d = D.Gamma(torch.rand(5, dtype=F64) + 1.0, torch.rand(5, dtype=F64) + 1.0)
    out = scale_about(d, d.mean, torch.full((5,), 2.0, dtype=F64))
    rows = tree_map(lambda t: t[1:3], out)
    assert isinstance(rows, AffineTransformed) and rows.batch_shape == (2,)
    torch.testing.assert_close(rows.mean, out.mean[1:3])
    torch.testing.assert_close(rows.variance, out.variance[1:3])
