"""The Student-t CDF with one number of degrees of freedom per element.

A continued fraction gives the incomplete beta function. On the CPU it stops once it has
converged; elsewhere it runs to a fixed depth, since a test of convergence would wait for the
device. Both are checked here, on whatever device runs the tests.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import stats

from torchregress.distributions import SkewT, _special

F64 = torch.float64
DF = [1.0 + 1e-6, 1.1, 2.0, 3.0, 10.0, 100.0, 1e3]


@pytest.fixture(params=["fixed depth", "early exit"])
def path(request, monkeypatch) -> str:
    monkeypatch.setattr(_special, "_cf_fixed_depth", lambda device: request.param == "fixed depth")
    return request.param


def _grid(df: float) -> np.ndarray:
    """The centre, the tails, and points around the switch between the two series."""
    u = 1.5 / (0.5 * df + 2.5)
    switch = math.sqrt(df * u / (1.0 - u)) * (1.0 + np.linspace(-1e-2, 1e-2, 201))
    tail = np.logspace(-8, 6, 281)
    x = np.concatenate([np.linspace(-30, 30, 1201), tail, -tail, switch, -switch, [0.0]])
    return x[stats.t.logcdf(x, df) > -700.0]  # where scipy's own value is exact


@pytest.mark.parametrize("df", DF)
def test_log_cdf_and_its_gradients_match_scipy(df, path, device) -> None:
    grid = _grid(df)
    x = torch.from_numpy(grid).to(device).requires_grad_()
    nu = torch.full_like(x, df).requires_grad_()
    log_cdf = _special._student_t_log_cdf_vec(x, nu)
    want = torch.from_numpy(stats.t.logcdf(grid, df))
    torch.testing.assert_close(log_cdf.detach().cpu(), want, rtol=1e-10, atol=1e-14)
    log_cdf.sum().backward()
    want = torch.from_numpy(np.exp(stats.t.logpdf(grid, df) - stats.t.logcdf(grid, df)))
    torch.testing.assert_close(x.grad.cpu(), want, rtol=1e-9, atol=1e-300)
    if df < 1.01:  # too close to the edge for a difference of scipy's values
        return
    near = np.abs(grid) < 40
    h = 1e-5 * df
    slope = (stats.t.logcdf(grid, df + h) - stats.t.logcdf(grid, df - h)) / (2 * h)
    torch.testing.assert_close(
        nu.grad.cpu()[near], torch.from_numpy(slope[near]), rtol=1e-4, atol=1e-9
    )


def test_log_cdf_at_infinity(path, device) -> None:
    x = torch.tensor([-math.inf, math.inf], dtype=F64, device=device, requires_grad=True)
    for df in (0.05, 1.0, 4.0, 1e6):
        log_cdf = _special._student_t_log_cdf_vec(x, torch.full_like(x, df))
        assert log_cdf.tolist() == [-math.inf, 0.0]
        (grad,) = torch.autograd.grad(log_cdf.exp().sum(), x)
        assert grad.tolist() == [0.0, 0.0]


def test_both_paths_agree_for_many_degrees_of_freedom(monkeypatch, device) -> None:
    x = torch.linspace(-40, 40, 801, dtype=F64, device=device)
    for df, tolerance in ((1e4, 1e-10), (1e6, 1e-9)):
        got = []
        for fixed in (True, False):
            monkeypatch.setattr(_special, "_cf_fixed_depth", lambda device, f=fixed: f)
            got.append(_special._student_t_log_cdf_vec(x, torch.full_like(x, df)))
        torch.testing.assert_close(got[0], got[1], rtol=tolerance, atol=1e-300)


def test_skew_t_density(path) -> None:
    for alpha in (-4.0, 0.0, 6.0):
        for df in (0.05, 4.0, 1e3):
            y = np.linspace(-20.0, 20.0, 81)
            z = (y - 0.3) / 0.8
            w = alpha * z * np.sqrt((df + 1.0) / (df + z * z))
            want = math.log(2 / 0.8) + stats.t.logpdf(z, df) + stats.t.logcdf(w, df + 1.0)
            keep = np.isfinite(want)
            dist = SkewT(*(torch.tensor(v, dtype=F64) for v in (0.3, 0.8, alpha, df)))
            got = dist.log_prob(torch.from_numpy(y))[keep]
            torch.testing.assert_close(got, torch.from_numpy(want[keep]), rtol=1e-10, atol=1e-10)


def test_no_value_is_read_back_from_the_device() -> None:
    """Control flow that depends on a value raises on the meta device."""
    raw = torch.ones(8, 4, device="meta", requires_grad=True)
    SkewT(*raw.unbind(-1), validate_args=False).log_prob(raw[:, 0]).sum().backward()
    assert raw.grad.shape == raw.shape


def test_chunks_of_the_fixed_depth_agree(monkeypatch) -> None:
    gen = torch.Generator().manual_seed(2)
    a = 0.5 + 50.0 * torch.rand(3, 7, generator=gen, dtype=F64)
    b = torch.full((1, 7), 0.5, dtype=F64)
    x = torch.rand(3, 1, generator=gen, dtype=F64) * (a + 1.0) / (a + b + 2.0)
    whole = _special._betacf_fixed(a, b, x)
    monkeypatch.setattr(_special, "_CF_CHUNK", 4)
    torch.testing.assert_close(_special._betacf_fixed(a, b, x), whole, rtol=0.0, atol=0.0)
    torch.testing.assert_close(whole, _special._betacf(a, b, x), rtol=1e-12, atol=0.0)


def test_incomplete_beta_has_finite_gradients_in_float32() -> None:
    a = torch.tensor([0.35, 2.0, 50.0], requires_grad=True)
    b = torch.tensor([0.5, 0.5, 1.0], requires_grad=True)
    x = torch.tensor([1.0 - 1e-7, 0.999999, 1e-7], requires_grad=True)
    out = _special._reg_inc_beta(a, b, x)
    assert ((out >= 0) & (out <= 1)).all()
    out.sum().backward()
    assert all(t.grad.isfinite().all() for t in (a, b, x))
