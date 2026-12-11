"""Regression tests for the review of PR 6: each failed before its fix."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from torchregress.experimental.latent import (
    ForwardModelMeasurement,
    GaussianMeasurement,
    LatentLabelNLL,
    LatentNodes,
    OrthogonalResidualForward,
    OutlierMixtureMeasurement,
    gaussian_nodes,
)


def _lp(x, mu, v):
    return -0.5 * (x - mu) ** 2 / v - 0.5 * math.log(2 * math.pi * v)


def test_nan_noise_at_missing_components_gives_finite_loss_and_gradients():
    loss = LatentLabelNLL({"a": GaussianMeasurement(2, learn_bias=False)}, reduction="none")
    m = torch.zeros(2, 2, requires_grad=True)
    obs = torch.tensor([[0.5, math.nan], [math.nan, math.nan]])
    sig = torch.tensor([[0.1, math.nan], [math.nan, math.nan]])
    out = loss(gaussian_nodes(m, torch.ones(2, 2), 8), {"a": obs}, noise_std={"a": sig})
    (g,) = torch.autograd.grad(out.sum(), m)
    assert torch.isfinite(out).all() and torch.isfinite(g).all()


def test_invalid_noise_at_observed_labels_and_unknown_keys_raise():
    loss = LatentLabelNLL({"a": GaussianMeasurement(1, learn_bias=False)})
    nodes = gaussian_nodes(torch.zeros(2), torch.ones(2))
    obs = {"a": torch.tensor([0.1, 0.2])}
    with pytest.raises(ValueError, match="finite and > 0"):
        loss(nodes, obs, noise_std={"a": torch.tensor([0.1, math.nan])})
    with pytest.raises(ValueError, match="finite and > 0"):
        loss(nodes, obs, noise_std={"a": torch.tensor([0.1, 0.0])})
    with pytest.raises(ValueError, match="noise_std for unknown"):
        loss(nodes, obs, noise_std={"b": torch.ones(2)})
    with pytest.raises(ValueError, match="in_parent for unknown"):
        loss(nodes, obs, in_parent={"b": torch.ones(2, dtype=torch.bool)})


@pytest.mark.parametrize("sigma", [0.5, 0.3, 0.1, 1e-3, 1e-5])
@pytest.mark.parametrize("other", [0.5005, 1.0, 2.0, -1.5])
def test_two_precise_disagreeing_sources_with_outliers_are_integrated_exactly(sigma, other):
    def head():
        base = GaussianMeasurement(1, learn_bias=False, scatter_init=0.0, learn_scatter=False)
        return OutlierMixtureMeasurement(base, rate=0.1, low=-10.0, high=10.0)

    loss = LatentLabelNLL({"a": head(), "b": head()}, reduction="none")
    m, s = torch.tensor([0.0]), torch.tensor([1.0])
    obs = {"a": torch.tensor([0.5]), "b": torch.tensor([other])}
    sig = {"a": torch.tensor([sigma]), "b": torch.tensor([sigma])}
    v = sigma**2
    good_a, good_b = 0.9 * math.exp(_lp(0.5, 0, 1 + v)), 0.9 * math.exp(_lp(other, 0, 1 + v))
    bad = 0.1 / 20
    post_v = 1 / (1 + 1 / v)
    both = 0.81 * math.exp(_lp(0.5, 0, 1 + v) + _lp(other, post_v * 0.5 / v, post_v + v))
    exact = -math.log(both + good_a * bad + good_b * bad + bad * bad)
    nodes = loss.adaptive_nodes(m, s, obs, noise_std=sig, order=12)
    assert nodes.branch_sources == ("a", "b")
    got = loss(nodes, obs, noise_std=sig)
    assert abs(float(got) - exact) < 1e-6


def test_branch_nodes_give_exact_outlier_posterior_and_skip_unlabelled_patterns():
    base = GaussianMeasurement(1, learn_bias=False, scatter_init=0.0, learn_scatter=False)
    loss = LatentLabelNLL({"a": OutlierMixtureMeasurement(base, rate=0.1, low=-5.0, high=5.0)})
    m, s = torch.zeros(3), torch.ones(3)
    obs = {"a": torch.tensor([0.05, 3.0, math.nan])}
    sig = {"a": torch.full((3,), 0.01)}
    nodes = loss.adaptive_nodes(m, s, obs, noise_std=sig, order=12)
    post = loss.posterior(nodes, obs, noise_std=sig)
    good = 0.9 * torch.exp(torch.tensor([_lp(0.05, 0, 1.0001), _lp(3.0, 0, 1.0001)]))
    torch.testing.assert_close(
        post.outlier_probability["a"][:2], 0.01 / (good + 0.01), rtol=1e-6, atol=1e-9
    )
    # the unlabelled row: no double counting of the failure pattern
    nll = LatentLabelNLL(loss.measurement, reduction="none")(nodes, obs, noise_std=sig)
    assert abs(float(nll[2])) < 1e-6


def test_uniform_outlier_range_violation_raises():
    base = GaussianMeasurement(1, learn_bias=False)
    loss = LatentLabelNLL({"a": OutlierMixtureMeasurement(base, low=-1.0, high=1.0)})
    with pytest.raises(ValueError, match="outside the uniform outlier range"):
        loss(gaussian_nodes(torch.zeros(1), torch.ones(1)), {"a": torch.tensor([3.0])})


def test_latent_nodes_mean_is_normalised():
    nodes = LatentNodes(torch.tensor([[[0.0], [2.0]]]), torch.log(torch.tensor([[0.5, 1.5]])))
    torch.testing.assert_close(nodes.mean(), torch.tensor([[1.5]]))


def test_label_dependent_bias_and_scatter_via_latent_net():
    class Net(nn.Module):
        def forward(self, y):
            return torch.cat([0.1 * y, torch.log1p(y.abs())], -1)

    head = GaussianMeasurement(1, learn_bias=False, scatter_init=0.2, latent_net=Net())
    assert not head.is_anchored
    loc, tau2 = head.location_and_scatter(torch.tensor([[[1.0], [2.0]]]), None)
    torch.testing.assert_close(loc[0, :, 0], torch.tensor([1.1, 2.2]))
    torch.testing.assert_close(tau2[0, :, 0], head.scatter.detach() ** 2 * torch.tensor([4.0, 9.0]))


def test_forward_model_source_projects_in_the_noise_metric():
    wave = torch.linspace(-1, 1, 12)

    def physics(theta, context=None):
        return theta[:, :1] * wave + theta[:, 1:2] * wave.square()

    calls = {}

    class Residual(nn.Module):
        def forward(self, theta, context=None):
            return torch.sin(3 * wave) * theta[:, :1]

    fwd = OrthogonalResidualForward(physics, Residual(), ridge=0.0)
    original = fwd.forward

    def spy(theta, context=None, *, noise_std=None):
        calls["noise"] = noise_std
        return original(theta, context, noise_std=noise_std)

    fwd.forward = spy  # type: ignore[method-assign]
    head = ForwardModelMeasurement(fwd)
    assert head.pass_noise
    loss = LatentLabelNLL({"x": head}, reduction="none")
    noise = torch.rand(2, 12) * 0.1 + 0.05
    loss(
        gaussian_nodes(torch.ones(2, 2), torch.full((2, 2), 0.1), 3),
        {"x": torch.zeros(2, 12)},
        noise_std={"x": noise},
    )
    assert calls["noise"] is not None and calls["noise"].shape == (2 * 9, 12)
