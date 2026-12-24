"""Means and variances against scipy, for families that torch lacks and for what a map or a
truncation makes of a family."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import integrate, stats
from torch.distributions import (
    Beta,
    ExpTransform,
    Gamma,
    Independent,
    Laplace,
    Normal,
    Poisson,
    SigmoidTransform,
    StudentT,
)

from torchregress._predictions import center
from torchregress.distributions import (
    GEV,
    SinhArcsinh,
    SkewNormal,
    censor,
    convolve,
    interval,
    mixture,
    operators,
    propagate,
    truncate,
)
from torchregress.metrics import crps

F64 = torch.float64


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=F64)


@pytest.mark.parametrize("shape", [-1.5, -0.3, -1e-3, -1e-5, 0.0, 1e-7, 2e-4, 0.01, 0.2, 0.45])
def test_the_moments_of_a_gev(shape: float) -> None:
    law = GEV(_t(2.0), _t(3.0), _t(shape))
    if abs(shape) > 0.1:
        mean, variance = stats.genextreme(-shape, 2.0, 3.0).stats("mv")
    else:  # a function of a Gumbel variable; the formulas of scipy lose their digits here
        g = np.linspace(-5.0, 60.0, 6501)
        w, y = (
            np.exp(-g - np.exp(-g)) * 0.01,
            2.0 + 3.0 * (np.expm1(shape * g) / shape if shape else g),
        )
        mean = w @ y
        variance = w @ (y - mean) ** 2
    torch.testing.assert_close(law.mean, _t(mean), rtol=1e-8, atol=0.0)
    torch.testing.assert_close(law.variance, _t(variance), rtol=2e-7, atol=0.0)


def test_a_gev_with_a_heavy_tail_has_infinite_moments() -> None:
    law = GEV(0.0, 1.0, _t(0.4, 0.5, 0.9, 1.0, 2.0))
    assert law.variance.isinf().tolist() == [False, True, True, True, True]
    assert law.mean.isinf().tolist() == [False, False, False, True, True]


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_the_moments_of_a_sinh_arcsinh(dtype: torch.dtype) -> None:
    skewness, tailweight = torch.meshgrid(
        _t(-2.0, 0.0, 0.5, 6.0), _t(1e-3, 0.4, 1.0, 3.0), indexing="ij"
    )
    law = SinhArcsinh(*(t.to(dtype) for t in (_t(1.0), _t(2.0), skewness, tailweight)))
    z = np.linspace(-12.0, 12.0, 4801)
    y = np.sinh(tailweight.numpy()[..., None] * np.arcsinh(z) + skewness.numpy()[..., None])
    w = stats.norm.pdf(z) * 0.005
    mean = y @ w
    variance = (y - mean[..., None]) ** 2 @ w
    tolerance = {"rtol": 1e-11 if dtype == F64 else 3e-6, "atol": 0.0}
    torch.testing.assert_close(law.mean.to(F64), torch.from_numpy(1.0 + 2.0 * mean), **tolerance)
    torch.testing.assert_close(law.variance.to(F64), torch.from_numpy(4.0 * variance), **tolerance)


def _moments(value, density, low: float, high: float) -> tuple[float, float]:
    def mean_of(h):
        cuts = [low, *(c for c in (-3.0, 0.0, 1.0, 5.0) if low < c < high), high]
        parts = (integrate.quad(h, a, b, epsabs=0, limit=200)[0] for a, b in zip(cuts, cuts[1:]))
        return sum(parts)

    mass = mean_of(density)
    mean = mean_of(lambda t: value(t) * density(t)) / mass
    return mean, mean_of(lambda t: (value(t) - mean) ** 2 * density(t)) / mass


INF = math.inf
LAWS = {
    "exp of a skew-normal": (
        lambda: propagate(ExpTransform(), SkewNormal(_t(0.2), _t(0.5), _t(3.0))),
        (np.exp, stats.skewnorm(3.0, 0.2, 0.5).pdf, -40.0, 40.0),
    ),
    "sigmoid of a normal": (
        lambda: propagate(SigmoidTransform(), Normal(_t(1.0), 2.0)),
        (lambda t: 1.0 / (1.0 + np.exp(-t)), stats.norm(1.0, 2.0).pdf, -40.0, 40.0),
    ),
    "log of a gamma": (
        lambda: propagate(ExpTransform().inv, Gamma(_t(2.5), 0.5)),
        (np.log, stats.gamma(2.5, scale=2.0).pdf, 0.0, INF),
    ),
    "truncated Student-t": (
        lambda: truncate(StudentT(_t(2.5), 0.5, 1.0), low=-1.0, high=4.0),
        (lambda t: t, stats.t(2.5, 0.5, 1.0).pdf, -1.0, 4.0),
    ),
    "truncated gamma, one end": (
        lambda: truncate(Gamma(_t(2.0), 1.0), low=3.0),
        (lambda t: t, stats.gamma(2.0).pdf, 3.0, INF),
    ),
    "truncated beta": (
        lambda: truncate(Beta(_t(2.0), 5.0), high=0.2),
        (lambda t: t, stats.beta(2.0, 5.0).pdf, 0.0, 0.2),
    ),
}


@pytest.mark.parametrize("name", LAWS)
def test_moments_from_the_cdf(name: str) -> None:
    make, reference = LAWS[name]
    law, (mean, variance) = make(), _moments(*reference)
    assert float((law.mean - mean).abs()) < 1e-4 * variance**0.5
    torch.testing.assert_close(law.variance, _t(variance), rtol=1e-3, atol=0.0)


T0 = _t(0.0)
HEAVY = {  # mean, variance
    "exp(Student-t)": (lambda: propagate(ExpTransform(), StudentT(_t(3.0), T0, 1.0)), INF, INF),
    "exp(Laplace)": (lambda: propagate(ExpTransform(), Laplace(T0, 0.5)), 4 / 3, INF),
    "half of a Cauchy": (lambda: truncate(StudentT(_t(1.0), T0, 1.0), low=0.0), INF, INF),
    "half of a t(2)": (lambda: truncate(StudentT(_t(2.0), T0, 1.0), low=0.0), 2**0.5, INF),
    "half of a t(3)": (
        lambda: truncate(StudentT(_t(3.0), T0, 1.0), low=0.0),
        2 * 3**0.5 / math.pi,
        3 - 12 / math.pi**2,
    ),
    "middle of a Cauchy": (
        lambda: truncate(StudentT(_t(1.0), T0, 1.0), low=-1.0, high=1.0),
        0.0,
        4 / math.pi - 1,
    ),
    "Frechet": (lambda: propagate(ExpTransform(), GEV(T0, 1.0, T0)), INF, INF),
    "exp(noisy Student-t)": (
        lambda: propagate(ExpTransform(), convolve(StudentT(_t(3.0), T0, 1.0), Normal(T0, 0.1))),
        INF,
        INF,
    ),
}


@pytest.mark.parametrize("name", HEAVY)
def test_heavy_tails_count_to_the_end_or_are_infinite(name: str) -> None:
    make, mean, variance = HEAVY[name]
    law = make()
    torch.testing.assert_close(law.mean, _t(mean), rtol=2e-4, atol=1e-9)
    torch.testing.assert_close(law.variance, _t(variance), rtol=5e-4, atol=0.0)


def test_a_score_needs_no_moments(monkeypatch) -> None:
    """The mean of a truncated Student-t is an integral, which costs more than the score."""

    def moments(law):
        raise AssertionError("integrated")

    law = truncate(StudentT(torch.full((50,), 3.0, dtype=F64), torch.randn(50), 1.0), low=-1.0)
    want = crps(law, torch.ones(50))
    monkeypatch.setattr(operators, "moments", moments)
    assert crps(law, torch.ones(50)) == want
    interval(law, alpha=0.1)


def test_moments_of_truncated_counts() -> None:
    law = truncate(Poisson(_t(3.0)), low=1.0, high=6.0)
    k = np.arange(1, 7)
    p = stats.poisson(3.0).pmf(k) / stats.poisson(3.0).pmf(k).sum()
    torch.testing.assert_close(law.mean, _t(p @ k))
    torch.testing.assert_close(law.variance, _t(p @ (k - p @ k) ** 2))


def test_moments_of_a_transformed_prediction_have_slopes() -> None:
    loc = _t(0.3).requires_grad_()
    propagate(SigmoidTransform(), Normal(loc, 1.0)).mean.sum().backward()
    slope, step = loc.grad, 1e-4
    ends = [
        float(propagate(SigmoidTransform(), Normal(_t(0.3 + h), 1.0)).mean) for h in (-step, step)
    ]
    torch.testing.assert_close(slope, _t((ends[1] - ends[0]) / (2 * step)), rtol=1e-3, atol=0.0)


def test_a_vector_after_a_map_and_a_limited_value() -> None:
    vector = propagate(SigmoidTransform(), Independent(Normal(torch.zeros(4, 2), 1.0), 1))
    torch.testing.assert_close(vector.mean, torch.full((4, 2), 0.5))
    assert vector.variance.shape == (4, 2)
    limited = mixture(
        [censor(Normal(torch.zeros(3), 1.0), low=0.0), Normal(torch.zeros(3), 1.0)], torch.zeros(2)
    )
    for law in (limited, limited.components[0], propagate(ExpTransform(), limited)):
        for moment in ("mean", "variance"):
            with pytest.raises(NotImplementedError, match="beyond a limit are not known"):
                getattr(law, moment)
    with pytest.raises(TypeError, match=r"needs the mean of Censored.*quantile\(dist, 0.5\)"):
        center(limited.components[0], "this")
