"""IVON against closed forms: the exact posterior of a linear model, and its update by hand."""

import pytest
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from torchregress.ensemble import IVON, posterior_predictive
from torchregress.losses import GaussianNLLLoss

F64 = torch.float64


def fit(net, optimizer, loss_fn, steps, schedule=None):
    def closure():
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    for _ in range(steps):
        loss = optimizer.step(closure)
        if schedule is not None:
            schedule.step()
    return loss


@pytest.mark.parametrize(("n_samples", "steps", "beta2"), [(1, 2400, 0.998), (4, 1200, 0.995)])
def test_posterior_of_a_linear_model(n_samples, steps, beta2):
    """At the optimum of the variational objective the mean is the exact posterior mean and each
    precision is the diagonal of the exact posterior precision."""
    torch.manual_seed(0)
    n, d, noise, decay = 256, 4, 0.5, 1e-2
    x = torch.randn(n, d, dtype=F64) @ (torch.eye(d) + 0.4 * torch.randn(d, d)).to(F64)
    y = x.sum(1) + noise * torch.randn(n, dtype=F64)
    precision = x.T @ x / noise**2 + n * decay * torch.eye(d, dtype=F64)
    mean = torch.linalg.solve(precision, x.T @ y / noise**2)
    std = precision.diagonal().rsqrt()

    net = nn.Linear(d, 1, bias=False, dtype=F64)
    optimizer = IVON(
        net.parameters(), n_data=n, betas=(0.9, beta2), weight_decay=decay, n_samples=n_samples
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    fit(
        net,
        optimizer,
        lambda: 0.5 * ((net(x).squeeze(1) - y) / noise).square().mean(),
        steps,
        schedule,
    )
    q = optimizer.posterior().base_dist
    assert float(((q.mean - mean) / std).abs().max()) < 0.6
    torch.testing.assert_close(q.stddev, std, rtol=0.12, atol=0)
    torch.testing.assert_close(q.mean, parameters_to_vector(net.parameters()))


def test_updates_by_hand():
    """Three steps with two draws each, recomputed from the formulas of the paper."""
    lr, n, (b1, b2), delta, h0 = 0.2, 50, (0.8, 0.9), 0.03, 1.7
    target = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
    p = nn.Parameter(torch.tensor([0.1, 0.2, -0.3], dtype=F64))
    optimizer = IVON(
        [p], lr, n_data=n, betas=(b1, b2), weight_decay=delta, hess_init=h0, n_samples=2
    )
    m, h, g = p.detach().clone(), torch.full((3,), h0, dtype=F64), torch.zeros(3, dtype=F64)
    for t in range(1, 4):
        seen = []

        def closure():
            optimizer.zero_grad()
            loss = (p.exp() - target).square().sum()  # noqa: B023
            loss.backward()
            seen.append((p.detach().clone(), p.grad.clone(), loss.item()))  # noqa: B023
            return loss

        returned = optimizer.step(closure)
        assert float(returned) == pytest.approx(sum(s[2] for s in seen) / 2)
        variance = 1 / (n * (h + delta))
        g_hat = sum(s[1] for s in seen) / 2
        h_hat = sum(s[1] * (s[0] - m) / variance for s in seen) / 2
        g = b1 * g + (1 - b1) * g_hat
        h = h + (1 - b2) * (h_hat - h) + 0.5 * (1 - b2) ** 2 * (h_hat - h) ** 2 / (h + delta)
        m = m - lr * (h0 + delta) * (g / (1 - b1**t) + delta * m) / (h + delta)
        torch.testing.assert_close(p.detach(), m)
        q = optimizer.posterior().base_dist
        torch.testing.assert_close(q.mean, m)
        torch.testing.assert_close(q.stddev, (n * (h + delta)).rsqrt())


def test_draws_follow_the_posterior():
    p = nn.Parameter(torch.full((20_000,), 3.0, dtype=F64))
    optimizer = IVON([p], n_data=25, weight_decay=0.5, hess_init=1.5)
    draws = []

    def closure():
        draws.append(p.detach().clone())
        return 0.0

    optimizer.step(closure)
    assert float(draws[0].mean()) == pytest.approx(3.0, abs=0.01)
    assert float(draws[0].std()) == pytest.approx(50**-0.5, rel=0.02)


def test_variances_stay_positive_on_a_concave_loss():
    torch.manual_seed(1)
    p = nn.Parameter(torch.randn(500))
    optimizer = IVON([p], lr=1e-6, n_data=10, betas=(0.0, 0.5))
    fit(None, optimizer, lambda: -200.0 * p.square().sum(), 50)
    hess = optimizer.state[p]["hess"]
    assert bool((hess + 1e-4 > 0).all()) and bool(optimizer.posterior().variance.isfinite().all())


def test_an_unused_weight_returns_to_its_prior():
    used, unused = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(3))
    optimizer = IVON([used, unused], lr=0.5, n_data=20, betas=(0.9, 0.9), weight_decay=0.05)
    fit(None, optimizer, lambda: used.square().sum(), 400)
    q = optimizer.posterior().base_dist
    torch.testing.assert_close(q.mean[2:], torch.zeros(3), atol=1e-4, rtol=0)
    torch.testing.assert_close(q.stddev[2:], torch.ones(3))  # 1 / sqrt(20 * 0.05)


def test_frozen_weights_and_parameter_groups():
    torch.manual_seed(2)
    net = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
    net[0].bias.requires_grad_(False)
    frozen = net[0].bias.clone()
    x, y = torch.randn(30, 3), torch.randn(30, 1)
    loss_fn = GaussianNLLLoss()
    groups = [{"params": net[2].parameters(), "lr": 0.01}, {"params": net[0].parameters()}]
    optimizer = IVON(groups, n_data=30)
    fit(net, optimizer, lambda: loss_fn(net(x), y), 5)
    torch.testing.assert_close(net[0].bias, frozen)
    with pytest.raises(ValueError, match="several parameter groups"):
        optimizer.posterior()
    q = optimizer.posterior(net.parameters())
    torch.testing.assert_close(q.mean, parameters_to_vector(net.parameters()))
    assert float(q.stddev[12:16].max()) < 1e-30 < float(q.stddev[:12].min())
    dist = posterior_predictive(net, x, loss_fn.distribution, posterior=q, n_samples=6)
    assert dist.batch_shape == (30, 1)


def test_training_resumes_from_a_checkpoint():
    def train(resume):
        torch.manual_seed(3)
        net = nn.Linear(2, 1)
        x, y = torch.randn(20, 2), torch.randn(20, 1)
        optimizer = IVON(net.parameters(), n_data=20)
        fit(net, optimizer, lambda: (net(x) - y).square().mean(), 4)
        if resume:
            weights, state = net.state_dict(), optimizer.state_dict()
            net = nn.Linear(2, 1)
            net.load_state_dict(weights)
            optimizer = IVON(net.parameters(), n_data=99)
            optimizer.load_state_dict(state)
        torch.manual_seed(4)
        fit(net, optimizer, lambda: (net(x) - y).square().mean(), 4)
        return optimizer.posterior()

    a, b = train(False), train(True)
    torch.testing.assert_close(a.mean, b.mean, rtol=0, atol=0)
    torch.testing.assert_close(a.stddev, b.stddev, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_data": 0}, "n_data"),
        ({"n_data": 5, "betas": (0.9, 1.0)}, "betas"),
        ({"n_data": 5, "weight_decay": 0.0}, "weight_decay"),
        ({"n_data": 5, "hess_init": -1.0}, "hess_init"),
        ({"n_data": 5, "n_samples": 0}, "n_samples"),
    ],
)
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        IVON([nn.Parameter(torch.zeros(1))], **kwargs)
