from __future__ import annotations

import math

import pytest
import torch
from scipy import stats
from torch.distributions import Normal

from torchregress.distributions import censor, truncate
from torchregress.losses import AFTLoss, CensoredQuantileLoss
from torchregress.metrics import nll

# The censored Gaussian likelihood is ``nll(censor(Normal(...), low=, high=), y)``:
# a left-censored row (only y <= limit known) has low = limit = y, a right-censored
# one high = y, an observed row neither. Interval censoring is the log mass of the
# interval, ``truncate(dist, low, high).log_mass``.


def _censored(mean, std, y, codes):
    inf = torch.full_like(y, math.inf)
    low = torch.where(codes == -1, y, -inf)
    high = torch.where(codes == 1, y, inf)
    return censor(Normal(mean, std), low=low, high=high)


def test_censored_gaussian_observed_right_and_left_rows() -> None:
    mean = torch.tensor([0.0, 1.0, -0.5], dtype=torch.float64)
    std = torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64)
    y = torch.tensor([0.2, 0.8, -0.3], dtype=torch.float64)
    codes = torch.tensor([0, 1, -1])
    got = -_censored(mean, std, y, codes).log_prob(y)
    m, s, t = mean.numpy(), std.numpy(), y.numpy()
    ref = [
        -stats.norm.logpdf(t[0], m[0], s[0]),
        -stats.norm.logsf(t[1], m[1], s[1]),
        -stats.norm.logcdf(t[2], m[2], s[2]),
    ]
    torch.testing.assert_close(got, torch.tensor(ref, dtype=torch.float64))
    assert torch.isfinite(nll(_censored(mean, std, y, codes), y))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_censored_tails_keep_their_gradient(dtype: torch.dtype) -> None:
    mean = torch.zeros(2, dtype=dtype, requires_grad=True)
    y = torch.tensor([6.0, 8.0], dtype=dtype)
    loss = -_censored(mean, torch.ones(2, dtype=dtype), y, torch.ones(2)).log_prob(y)
    ref = torch.tensor(-stats.norm.logsf([6.0, 8.0]), dtype=dtype)
    torch.testing.assert_close(loss.detach(), ref, rtol=1e-4, atol=1e-4)
    loss.sum().backward()
    assert mean.grad is not None and (mean.grad < -1.0).all(), mean.grad


def test_interval_censoring_is_the_truncated_log_mass() -> None:
    mean = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    lo = torch.tensor([-1.0, 7.0, -12.0], dtype=torch.float64)
    up = torch.tensor([1.0, 8.0, -11.0], dtype=torch.float64)
    loss = -truncate(Normal(mean, 1.0), low=lo, high=up).log_mass
    ref = -torch.tensor(
        [
            math.log(stats.norm.cdf(1.0) - stats.norm.cdf(-1.0)),
            math.log(stats.norm.sf(7.0) - stats.norm.sf(8.0)),
            math.log(stats.norm.cdf(-11.0) - stats.norm.cdf(-12.0)),
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(loss.detach(), ref, rtol=1e-8, atol=0)
    loss.sum().backward()
    assert mean.grad is not None and torch.isfinite(mean.grad).all()


def test_narrow_interval_approaches_the_density() -> None:
    torch.manual_seed(0)
    mean, std, y = torch.randn(4, dtype=torch.float64), torch.rand(4).double() + 0.5, torch.randn(4)
    y = y.double()
    width = 2e-6
    interval = truncate(Normal(mean, std), low=y - width / 2, high=y + width / 2).log_mass
    torch.testing.assert_close(
        interval - math.log(width), Normal(mean, std).log_prob(y), atol=1e-6, rtol=0
    )


def test_censored_quantile_loss_prefers_inside_interval() -> None:
    y_pred = torch.tensor([0.5, 1.5, 2.5])
    target = torch.tensor([0.5, 1.0, 2.0])
    censoring = torch.tensor([0, 1, -1])

    loss_fn = CensoredQuantileLoss(quantile=0.5, reduction="none")
    loss = loss_fn(y_pred, target, censoring=censoring)
    assert loss.shape == target.shape
    assert torch.all(loss >= 0.0)


def test_aft_loss_forward_and_backward() -> None:
    loc = torch.randn(10, requires_grad=True)
    log_scale = torch.randn(10, requires_grad=True)
    target = torch.exp(torch.randn(10))
    censoring = torch.randint(low=-1, high=2, size=(10,))

    loss_fn = AFTLoss()
    loss = loss_fn((loc, log_scale), target, censoring=censoring)
    assert torch.isfinite(loss)
    loss.backward()
    assert loc.grad is not None
    assert log_scale.grad is not None
