"""Exactness, gauge and selection tests for torchregress.experimental.latent likelihoods."""

from __future__ import annotations

import math

import pytest
import torch

from torchregress.experimental.latent import (
    ConstantSelection,
    GaussianMeasurement,
    KnownSelection,
    LatentLabelNLL,
    LatentNodes,
    LogisticSelection,
    OutlierMixtureMeasurement,
    StudentTMeasurement,
    gaussian_nodes,
    grid_nodes,
    mixture_nodes,
    sample_nodes,
)


def _normal_logpdf(x, mean, var):
    return -0.5 * (x - mean) ** 2 / var - 0.5 * torch.log(2 * math.pi * var)


def test_gaussian_nodes_integrate_polynomials_exactly():
    mean, std = torch.tensor([0.3, -1.0]), torch.tensor([0.5, 2.0])
    nodes = gaussian_nodes(mean, std, order=10)
    w = nodes.log_weights.exp()
    y = nodes.values[..., 0]
    torch.testing.assert_close(w.sum(1), torch.ones(2))
    torch.testing.assert_close((w * y).sum(1), mean)
    torch.testing.assert_close((w * (y - mean[:, None]) ** 2).sum(1), std**2)
    torch.testing.assert_close((w * (y - mean[:, None]) ** 4).sum(1), 3 * std**4)


def test_multivariate_mixture_grid_and_sample_nodes_are_normalised():
    nodes2d = gaussian_nodes(torch.zeros(3, 2), torch.ones(3, 2), order=8)
    assert nodes2d.values.shape == (3, 64, 2)
    mix = mixture_nodes(torch.randn(3, 4), torch.randn(3, 4), torch.rand(3, 4) + 0.1, order=6)
    grid = grid_nodes(torch.randn(3, 50), torch.linspace(-2, 2, 50))
    samp = sample_nodes(torch.randn(3, 100))
    for n in (nodes2d, mix, grid, samp):
        torch.testing.assert_close(n.log_weights.logsumexp(1), torch.zeros(3))
    with pytest.raises(ValueError, match="exceeds"):
        gaussian_nodes(torch.zeros(1, 4), torch.ones(1, 4), order=24)


def test_single_gaussian_source_matches_closed_form():
    torch.manual_seed(0)
    b = 16
    m, s = torch.randn(b), torch.rand(b) + 0.3
    sigma = torch.rand(b) * 0.5 + 0.05
    head = GaussianMeasurement(1, learn_bias=True, learn_slope=True, scatter_init=0.2)
    with torch.no_grad():
        head.bias.fill_(0.4)
        head.log_slope.fill_(math.log(1.3))
    obs = torch.randn(b)
    loss = LatentLabelNLL({"a": head}, require_anchor=False, reduction="none")
    nodes = loss.adaptive_nodes(m, s, {"a": obs}, noise_std={"a": sigma}, order=20)
    nll = loss(nodes, {"a": obs}, noise_std={"a": sigma})
    var = 1.3**2 * s**2 + sigma**2 + head.scatter.detach() ** 2
    expected = -_normal_logpdf(obs, 1.3 * m + 0.4, var)
    torch.testing.assert_close(nll, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("sigma_obs", [1e-1, 1e-3, 1e-5])
def test_adaptive_nodes_stay_exact_for_very_precise_labels(sigma_obs):
    m, s = torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.3])
    obs = torch.tensor([0.37, 1.9])
    sig = torch.full((2,), sigma_obs)
    loss = LatentLabelNLL(
        {"a": GaussianMeasurement(1, learn_bias=False, scatter_init=0.0, learn_scatter=False)},
        reduction="none",
    )
    expected = -_normal_logpdf(obs, m, s**2 + sig**2)
    adaptive = loss(
        loss.adaptive_nodes(m, s, {"a": obs}, noise_std={"a": sig}, order=12),
        {"a": obs},
        noise_std={"a": sig},
    )
    torch.testing.assert_close(adaptive, expected, rtol=1e-6, atol=1e-6)
    naive = loss(gaussian_nodes(m, s, order=12), {"a": obs}, noise_std={"a": sig})
    if sigma_obs < 1e-2:
        assert (naive - expected).abs().max() > 0.1  # prior-centred rule fails; documents why


def test_adaptive_nodes_handle_an_outlier_label_and_keep_gradients():
    base = GaussianMeasurement(1, learn_bias=False, scatter_init=0.0, learn_scatter=False)
    loss = LatentLabelNLL(
        {"a": OutlierMixtureMeasurement(base, rate=0.1, low=-10.0, high=10.0)}, reduction="none"
    )
    m = torch.tensor([0.0], requires_grad=True)
    s = torch.tensor([1.0])
    obs, sig = (
        torch.tensor([6.0]),
        torch.tensor([1e-3]),
    )  # 6 sigma from the predictive: mostly outlier
    nll = loss(
        loss.adaptive_nodes(m, s, {"a": obs}, noise_std={"a": sig}, order=16),
        {"a": obs},
        noise_std={"a": sig},
    )
    good = 0.9 * torch.exp(_normal_logpdf(obs, 0.0, 1.0 + sig**2))
    expected = -torch.log(good + 0.1 / 20.0)
    torch.testing.assert_close(nll.detach(), expected, rtol=1e-6, atol=1e-8)
    (g,) = torch.autograd.grad(nll.sum(), m)
    assert torch.isfinite(g).all()


def test_two_sources_match_bivariate_normal_and_missing_entries_drop_out():
    b = 8
    m, s = torch.zeros(b), torch.ones(b)
    heads = {
        "a": GaussianMeasurement(1, learn_bias=False, scatter_init=0.0, learn_scatter=False),
        "b": GaussianMeasurement(1, scatter_init=0.0, learn_scatter=False),
    }
    loss = LatentLabelNLL(heads, reduction="none")
    oa, ob = torch.randn(b), torch.randn(b)
    ob[::2] = math.nan
    sa, sb = torch.full((b,), 0.5), torch.full((b,), 0.8)
    obs, sig = {"a": oa, "b": ob}, {"a": sa, "b": sb}
    nll = loss(loss.adaptive_nodes(m, s, obs, noise_std=sig, order=16), obs, noise_std=sig)
    cov = torch.tensor([[1 + 0.25, 1.0], [1.0, 1 + 0.64]])
    mvn = torch.distributions.MultivariateNormal(torch.zeros(2), cov, validate_args=False)
    both = -mvn.log_prob(torch.stack([oa, ob], -1))  # NaN rows are replaced below
    only_a = -_normal_logpdf(oa, 0.0, torch.tensor(1.25))
    expected = torch.where(torch.isnan(ob), only_a, both)
    torch.testing.assert_close(nll, expected, rtol=1e-6, atol=1e-6)


def test_partial_component_masks_in_multivariate_labels():
    head = GaussianMeasurement(2, learn_bias=False, scatter_init=0.0, learn_scatter=False)
    loss = LatentLabelNLL({"a": head}, reduction="none")
    obs = torch.tensor([[0.5, math.nan]])
    sig = {"a": torch.full((1, 2), 0.3)}
    nodes = loss.adaptive_nodes(
        torch.zeros(1, 2), torch.ones(1, 2), {"a": obs}, noise_std=sig, order=12
    )
    nll = loss(nodes, {"a": obs}, noise_std=sig)
    torch.testing.assert_close(nll, -_normal_logpdf(torch.tensor([0.5]), 0.0, torch.tensor(1.09)))


def test_require_anchor_and_validation_errors():
    with pytest.raises(ValueError, match="no anchored source"):
        LatentLabelNLL({"a": GaussianMeasurement(1), "b": GaussianMeasurement(1)})
    with pytest.raises(ValueError, match="without a measurement head"):
        LatentLabelNLL({"a": GaussianMeasurement(1, learn_bias=False)}, {"z": ConstantSelection()})
    loss = LatentLabelNLL(
        {"a": GaussianMeasurement(1, learn_bias=False)}, {"a": ConstantSelection()}
    )
    nodes = gaussian_nodes(torch.zeros(2), torch.ones(2))
    with pytest.raises(ValueError, match="parent sample"):
        loss(
            nodes,
            {"a": torch.tensor([1.0, math.nan])},
            in_parent={"a": torch.tensor([False, True])},
        )
    with pytest.raises(ValueError, match="unknown sources"):
        loss(nodes, {"a": torch.zeros(2), "q": torch.zeros(2)})


def test_unanchored_model_is_exactly_shift_invariant():
    """Documents the gauge: free biases everywhere leave the latent location unidentified."""
    heads = {"a": GaussianMeasurement(1), "b": GaussianMeasurement(1)}
    loss = LatentLabelNLL(heads, require_anchor=False)
    obs = {"a": torch.randn(10), "b": torch.randn(10)}
    m, s = torch.randn(10), torch.rand(10) + 0.5
    before = loss(gaussian_nodes(m, s, 30), obs)
    with torch.no_grad():
        for h in heads.values():
            h.bias.sub_(0.7)
    after = loss(gaussian_nodes(m + 0.7, s, 30), obs)
    torch.testing.assert_close(before, after)


def test_outlier_mixture_posterior_matches_bayes_rule_for_point_mass_predictive():
    base = GaussianMeasurement(1, learn_bias=False, scatter_init=0.0, learn_scatter=False)
    head = OutlierMixtureMeasurement(base, rate=0.1, low=-5.0, high=5.0)
    loss = LatentLabelNLL({"a": head})
    nodes = LatentNodes(torch.zeros(3, 1, 1), torch.zeros(3, 1))  # y = 0 exactly
    obs = torch.tensor([0.05, 3.0, math.nan])
    sigma = torch.full((3,), 0.1)
    post = loss.posterior(nodes, {"a": obs}, noise_std={"a": sigma})
    good = 0.9 * torch.exp(_normal_logpdf(obs[:2], 0.0, torch.tensor(0.01)))
    bad = 0.1 / 10.0
    torch.testing.assert_close(post.outlier_probability["a"][:2], bad / (good + bad))
    assert math.isnan(float(post.outlier_probability["a"][2]))


def test_student_t_head_is_normalised():
    head = StudentTMeasurement(1, df=3.0, learn_bias=False, scatter_init=0.5)
    y = torch.linspace(-60, 60, 20001)
    lp = head.log_prob(
        y[:, None], torch.zeros(len(y), 1, 1), mask=torch.ones(len(y), 1, dtype=torch.bool)
    )
    assert abs(torch.trapezoid(lp[:, 0].exp(), y).item() - 1.0) < 2e-3


def test_mnar_selection_unlabelled_term_matches_numerical_integral():
    a, c = -2.0, 0.5
    head = KnownSelection(lambda y, ctx: c + a * y[..., 0])
    loss = LatentLabelNLL(
        {"a": GaussianMeasurement(1, learn_bias=False)}, {"a": head}, reduction="none"
    )
    m, s = torch.tensor([0.3]), torch.tensor([0.7])
    nll = loss(gaussian_nodes(m, s, order=60), {"a": torch.tensor([math.nan])})
    y = torch.linspace(-8, 8, 40001)
    integrand = torch.exp(_normal_logpdf(y, 0.3, torch.tensor(0.49))) * torch.sigmoid(-(c + a * y))
    torch.testing.assert_close(
        nll, -torch.log(torch.trapezoid(integrand, y)).reshape(1), rtol=1e-6, atol=1e-7
    )


def test_mar_selection_gives_no_gradient_to_predictive_from_unlabelled_rows():
    sel = LogisticSelection(1, context_dim=1, depends_on_latent=False)
    loss = LatentLabelNLL({"a": GaussianMeasurement(1, learn_bias=False)}, {"a": sel})
    m = torch.zeros(4, requires_grad=True)
    s = torch.ones(4, requires_grad=True)
    out = loss(
        gaussian_nodes(m, s, 20),
        {"a": torch.full((4,), math.nan)},
        selection_context=torch.randn(4, 1),
    )
    gm, gs = torch.autograd.grad(out, (m, s))
    assert gm.abs().max() < 1e-10 and gs.abs().max() < 1e-10


def test_rows_outside_every_parent_sample_and_without_labels_contribute_nothing():
    loss = LatentLabelNLL(
        {"a": GaussianMeasurement(1, learn_bias=False)},
        {"a": ConstantSelection(0.3)},
        reduction="none",
    )
    nll = loss(
        gaussian_nodes(torch.zeros(2), torch.ones(2)),
        {"a": torch.full((2,), math.nan)},
        in_parent={"a": torch.tensor([True, False])},
    )
    torch.testing.assert_close(nll, torch.tensor([-math.log(0.7), 0.0]))


def test_weighted_mean_reduction():
    loss = LatentLabelNLL({"a": GaussianMeasurement(1, learn_bias=False)})
    nodes = gaussian_nodes(torch.zeros(3), torch.ones(3))
    obs = {"a": torch.tensor([0.0, 1.0, 2.0])}
    per_row = LatentLabelNLL({"a": GaussianMeasurement(1, learn_bias=False)}, reduction="none")(
        nodes, obs
    )
    w = torch.tensor([1.0, 0.0, 3.0])
    torch.testing.assert_close(loss(nodes, obs, weight=w), (per_row * w).sum() / 4)
