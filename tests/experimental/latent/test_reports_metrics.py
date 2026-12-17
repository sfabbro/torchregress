"""Distributional labels and distribution measurements."""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Normal

from torchregress.experimental.latent import (
    GaussianMeasurement,
    LatentLabelNLL,
    ReportedMeasurement,
    distribution_distances,
    divide_gaussian_prior,
    gaussian_mixture_crps,
    gaussian_nodes,
    label_scores,
    node_moments,
    report_from_gaussian,
    report_from_grid,
    report_from_mixture,
    report_from_quantiles,
    report_from_samples,
    stacked_moments,
)
from torchregress.metrics import crps, kolmogorov_smirnov_uniform_statistic


def _lp(x, mu, v):
    return -0.5 * (x - mu) ** 2 / v - 0.5 * torch.log(2 * math.pi * torch.as_tensor(v))


def _fixed_report_head(**kw):
    return ReportedMeasurement(learn_bias=False, learn_scatter=False, scatter_init=0.0, **kw)


def test_single_gaussian_report_equals_gaussian_measurement():
    mean, std = torch.tensor([0.3, -0.2, math.nan]), torch.tensor([0.1, 0.4, 1.0])
    m, s = torch.tensor([0.0, 0.5, 0.1]), torch.tensor([1.0, 0.3, 0.5])
    rep = LatentLabelNLL({"r": _fixed_report_head()}, reduction="none")
    gau = LatentLabelNLL(
        {"g": GaussianMeasurement(1, learn_bias=False, learn_scatter=False, scatter_init=0.0)},
        reduction="none",
    )
    r_obs = {"r": report_from_gaussian(mean, std)}
    g_obs, g_sig = {"g": mean}, {"g": std}
    a = rep(rep.adaptive_nodes(m, s, r_obs, order=12), r_obs)
    b = gau(gau.adaptive_nodes(m, s, g_obs, noise_std=g_sig, order=12), g_obs, noise_std=g_sig)
    torch.testing.assert_close(a, b, rtol=1e-7, atol=1e-7)


def test_gaussian_interim_prior_is_divided_out_exactly():
    post_m, post_s, prior = 0.8, 0.1, (0.0, 0.5)
    v_l = 1 / (1 / post_s**2 - 1 / prior[1] ** 2)
    m_l = v_l * (post_m / post_s**2 - prior[0] / prior[1] ** 2)
    rep = divide_gaussian_prior(
        report_from_gaussian(torch.tensor([post_m]), torch.tensor([post_s])), *prior
    )
    torch.testing.assert_close(rep.means, torch.tensor([[m_l]]))
    torch.testing.assert_close(rep.stds, torch.tensor([[math.sqrt(v_l)]]))
    with pytest.raises(ValueError, match="as wide as the interim prior"):
        divide_gaussian_prior(
            report_from_gaussian(torch.tensor([0.0]), torch.tensor([0.6])), *prior
        )


@pytest.mark.parametrize("sigma", [0.3, 0.05, 1e-2, 1e-4])
def test_narrow_bimodal_report_is_integrated_exactly(sigma):
    loss = LatentLabelNLL({"r": _fixed_report_head()}, reduction="none")
    rep = report_from_mixture(
        torch.tensor([[0.7, 0.3]]), torch.tensor([[0.3, 1.3]]), torch.tensor([[sigma, sigma]])
    )
    m, s = torch.tensor([0.5]), torch.tensor([1.0])
    exact = -torch.logsumexp(
        torch.log(torch.tensor([0.7, 0.3])) + _lp(torch.tensor([0.3, 1.3]), 0.5, 1 + sigma**2), 0
    )
    got = loss(loss.adaptive_nodes(m, s, {"r": rep}, order=16), {"r": rep})
    assert abs(float(got) - float(exact)) < 1e-5


def test_modes_of_grid_and_sample_reports():
    c = torch.linspace(-2, 3, 1001)
    dens = (
        0.7 * torch.exp(-0.5 * ((c - 0.3) / 0.02) ** 2)
        + 0.3 * torch.exp(-0.5 * ((c - 1.3) / 0.02) ** 2)
    )[None]
    mass, mean, var = report_from_grid(c, dens).modes(2)
    torch.testing.assert_close(mass, torch.tensor([[0.7, 0.3]]), atol=1e-3, rtol=0)
    torch.testing.assert_close(mean, torch.tensor([[0.3, 1.3]]), atol=1e-4, rtol=0)
    torch.manual_seed(0)
    samp = torch.where(
        torch.rand(1, 4000) < 0.7,
        0.3 + 0.02 * torch.randn(1, 4000),
        1.3 + 0.02 * torch.randn(1, 4000),
    )
    rep = report_from_samples(samp)
    assert rep.weights.shape == (1, 128)
    _, mean, _ = rep.modes(2)
    torch.testing.assert_close(mean, torch.tensor([[0.3, 1.3]]), atol=5e-3, rtol=0)


def test_sample_compression_keeps_mean_and_variance_and_quantile_reports_track_quantiles():
    torch.manual_seed(1)
    samp = 0.3 + 0.2 * torch.randn(3, 5000)
    samp[2, 100:] = math.nan
    full = report_from_samples(samp, max_components=100000)
    small = report_from_samples(samp)
    torch.testing.assert_close(small.mean_value(), full.mean_value(), atol=1e-6, rtol=0)
    torch.testing.assert_close(small.variance(), full.variance(), atol=1e-3, rtol=1e-3)
    levels = torch.tensor([0.05, 0.16, 0.5, 0.84, 0.95])
    values = torch.distributions.Normal(0.4, 0.15).icdf(levels)[None]
    rep = report_from_quantiles(levels, values)
    torch.testing.assert_close(rep.cdf(values)[0], levels, atol=0.02, rtol=0)
    with pytest.raises(ValueError, match="non-decreasing"):
        report_from_quantiles(levels, values.flip(-1))


def test_report_bias_and_extra_width_are_recovered():
    torch.manual_seed(0)
    n = 3000
    y = torch.randn(n)
    obs = y + 0.3 + 0.2 * torch.randn(n)  # biased, true noise 0.2, reports claim 0.1
    rep = report_from_gaussian(obs, torch.full((n,), 0.1))
    head = ReportedMeasurement(scatter_init=0.05)
    loss = LatentLabelNLL(
        {
            "anchor": GaussianMeasurement(
                1, learn_bias=False, learn_scatter=False, scatter_init=0.0
            ),
            "r": head,
        }
    )
    anchor = torch.where(torch.rand(n) < 0.3, y + 0.01 * torch.randn(n), torch.tensor(math.nan))
    obs_all = {"anchor": anchor, "r": rep}
    sig = {"anchor": torch.full((n,), 0.01)}
    opt = torch.optim.Adam(loss.parameters(), lr=0.03)
    nodes = loss.adaptive_nodes(torch.zeros(n), torch.ones(n), obs_all, noise_std=sig, order=12)
    for _ in range(300):
        opt.zero_grad()
        loss(nodes, obs_all, noise_std=sig).backward()
        opt.step()
    assert abs(float(head.bias.detach()[0]) - 0.3) < 0.02
    assert abs(float(head.scatter.detach()[0]) - math.sqrt(0.2**2 - 0.1**2)) < 0.02


def test_mixture_crps_matches_gaussian_closed_form():
    m, s, y = (
        torch.tensor([0.0, 0.0, 1.0]),
        torch.tensor([1.0, 0.01, 0.5]),
        torch.tensor([0.3, -1.0, 2.0]),
    )
    got = gaussian_mixture_crps(torch.ones(3, 1), m[:, None], s[:, None], y)
    torch.testing.assert_close(got, crps(Normal(m, s), y, reduction="none"))


def test_distribution_distances_match_gaussian_closed_forms():
    p = report_from_gaussian(torch.tensor([0.0, 0.0, 1.0]), torch.tensor([1.0, 0.01, 0.5]))
    q = report_from_gaussian(torch.tensor([0.5, 0.001, 1.2]), torch.tensor([1.0, 0.02, 0.3]))
    d = distribution_distances(p, q)
    m1, s1, m2, s2 = p.means[:, 0], p.stds[:, 0], q.means[:, 0], q.stds[:, 0]
    kl = torch.log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2 * s2**2) - 0.5
    bc = torch.sqrt(2 * s1 * s2 / (s1**2 + s2**2)) * torch.exp(
        -0.25 * (m1 - m2) ** 2 / (s1**2 + s2**2)
    )
    torch.testing.assert_close(d["kl_pq"], kl, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(d["hellinger"], torch.sqrt(1 - bc), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        d["wasserstein2"], torch.sqrt((m1 - m2) ** 2 + (s1 - s2) ** 2), rtol=5e-3, atol=0
    )
    torch.testing.assert_close(d["wasserstein1"][0], torch.tensor(0.5), rtol=1e-6, atol=0)
    torch.testing.assert_close(d["mean_diff"], m1 - m2)


def test_label_scores_are_calibrated_for_the_true_predictive():
    torch.manual_seed(0)
    n = 20000
    mu, sd = torch.randn(n), torch.full((n,), 0.3)
    sig = torch.full((n,), 0.2)
    lab = mu + sd * torch.randn(n) + 0.1 + sig * torch.randn(n)
    lab[:10] = math.nan
    head = GaussianMeasurement(1, learn_scatter=False, scatter_init=0.0)
    with torch.no_grad():
        head.bias.fill_(0.1)
    sc = label_scores(head, lab, mean=mu, std=sd, noise_std=sig)
    assert torch.isnan(sc["pit"][:10]).all()
    ok = slice(10, None)
    assert kolmogorov_smirnov_uniform_statistic(sc["pit"][ok]) < 0.015
    v = sd[ok] ** 2 + sig[ok] ** 2
    exact = 0.5 * (lab[ok] - mu[ok] - 0.1) ** 2 / v + 0.5 * torch.log(2 * math.pi * v)
    torch.testing.assert_close(sc["log_score"][ok], exact, rtol=1e-6, atol=1e-6)
    ref = crps(Normal(mu[ok] + 0.1, v.sqrt()), lab[ok], reduction="none")
    torch.testing.assert_close(
        sc["crps"][ok], torch.as_tensor(ref, dtype=sc["crps"].dtype), rtol=1e-6, atol=1e-8
    )


def test_moments_of_nodes_and_stacks():
    nodes = gaussian_nodes(torch.tensor([0.0, 1.0]), torch.tensor([0.5, 2.0]), 20)
    mom = node_moments(nodes)
    torch.testing.assert_close(mom["variance"][:, 0], torch.tensor([0.25, 4.0]))
    torch.testing.assert_close(mom["excess_kurtosis"][:, 0], torch.zeros(2), atol=1e-9, rtol=0)
    pop = stacked_moments(nodes)
    torch.testing.assert_close(pop["mean"], torch.tensor([0.5]))
    torch.testing.assert_close(pop["variance"], torch.tensor([0.5 * (0.25 + 4.0) + 0.25]))
    rep = report_from_gaussian(torch.tensor([0.0, 1.0, math.nan]), torch.tensor([0.5, 2.0, 1.0]))
    torch.testing.assert_close(stacked_moments(rep)["variance"], pop["variance"][0])


def test_pruned_grid_report_keeps_density_and_drops_empty_bins():
    c = torch.linspace(-4, 5, 300)
    dens = torch.exp(-0.5 * ((c - torch.tensor([[0.0], [1.0], [0.0]])) / 0.1) ** 2)
    observed = torch.tensor([True, True, False])
    full = report_from_grid(c, dens, observed, prune=None)
    small = report_from_grid(c, dens, observed)
    assert small.weights.shape[-1] < 60 < full.weights.shape[-1]
    y = torch.linspace(-1, 2, 50).expand(3, -1)
    torch.testing.assert_close(
        small.log_prob(y)[:2].exp(), full.log_prob(y)[:2].exp(), atol=1e-9, rtol=1e-9
    )
    torch.testing.assert_close(small.weights.sum(-1), torch.ones(3))


def test_aliased_grid_report_matches_a_fine_grid_integral_at_order_12():
    # each report has a main peak and an alias 1.0 away; before the split into
    # pieces, the main peak's window swallowed the alias (0.1 to 0.4 nats lost)
    from torchregress.experimental.latent import LatentNodes

    torch.manual_seed(0)
    n = 40
    mu, sd = torch.randn(n), torch.full((n,), 0.25)
    obs = mu + 0.25 * torch.randn(n)
    c = torch.linspace(-4, 5, 300)
    like = 0.8 * torch.exp(-0.5 * ((obs[:, None] - c) / 0.1) ** 2)
    like = like + 0.2 * torch.exp(-0.5 * ((obs[:, None] - c - 1.0) / 0.1) ** 2)
    rep = report_from_grid(c, like)
    head = ReportedMeasurement(learn_bias=False, learn_scatter=False, scatter_init=0.08)
    loss = LatentLabelNLL({"r": head}, reduction="none")
    nodes = loss.adaptive_nodes(mu, sd, {"r": rep}, order=12)
    assert nodes.pieces is not None and int(nodes.pieces["r"][0].max()) == 1
    yy = torch.linspace(-5, 6, 4401)
    lw = _lp(yy[None], mu[:, None], sd[:, None] ** 2) + math.log(float(yy[1] - yy[0]))
    grid = LatentNodes(yy.expand(n, -1).unsqueeze(-1), lw)
    torch.testing.assert_close(loss(nodes, {"r": rep}), loss(grid, {"r": rep}), atol=1e-7, rtol=0)


def test_trimodal_report_is_exact_with_two_pieces_and_a_remainder():
    loss = LatentLabelNLL({"r": _fixed_report_head()}, reduction="none")
    w = torch.tensor([[0.5, 0.3, 0.2]])
    m = torch.tensor([[0.0, 1.0, 2.2]])
    rep = report_from_mixture(w, m, torch.full((1, 3), 0.02))
    mu, sd = torch.tensor([0.8]), torch.tensor([1.0])
    exact = -torch.logsumexp(w.log()[0] + _lp(m[0], 0.8, 1 + 0.02**2), 0)
    got = loss(loss.adaptive_nodes(mu, sd, {"r": rep}, order=12), {"r": rep})
    assert abs(float(got) - float(exact)) < 1e-7


def test_report_pieces_do_not_double_count_rows_without_a_report():
    loss = LatentLabelNLL({"r": _fixed_report_head()}, reduction="none")
    rep = report_from_mixture(
        torch.tensor([[0.7, 0.3], [0.5, 0.5]]),
        torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        torch.full((2, 2), 0.05),
        observed=torch.tensor([True, False]),
    )
    nll = loss(loss.adaptive_nodes(torch.zeros(2), torch.ones(2), {"r": rep}), {"r": rep})
    assert abs(float(nll[1])) < 1e-9


def test_interim_prior_narrower_than_placeholders_keeps_gradients_finite():
    # Rows without a report carry std-1 placeholders, wider than this interim prior.
    rep = report_from_gaussian(torch.tensor([0.3, math.nan, -0.1]), torch.tensor([0.1, 1.0, 0.2]))
    head = ReportedMeasurement(interim_prior=(0.0, 0.5), learn_bias=False, scatter_init=0.05)
    loss = LatentLabelNLL({"r": head})
    mu = torch.zeros(3, requires_grad=True)
    nodes = loss.adaptive_nodes(mu, torch.ones(3), {"r": rep}, order=12)
    value = loss(nodes, {"r": rep})
    value.backward()
    assert torch.isfinite(value)
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    assert mu.grad is not None and torch.isfinite(mu.grad).all()


class _ConstLogit(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, ctx):
        return torch.full((ctx.shape[0],), self.value, dtype=ctx.dtype)


def test_label_scores_use_the_context_dependent_outlier_rate():
    from torchregress.experimental.latent import OutlierMixtureMeasurement

    torch.manual_seed(1)
    n = 200
    mu, sd = torch.randn(n), torch.full((n,), 0.5)
    lab = mu + 0.5 * torch.randn(n)
    lab[::10] += 8.0
    ctx = torch.zeros(n, 1)

    def head(rate, net=None):
        base = GaussianMeasurement(1, learn_bias=False, learn_scatter=False, scatter_init=0.1)
        return OutlierMixtureMeasurement(base, rate=rate, rate_net=net)

    with_net = label_scores(head(0.02, _ConstLogit(3.0)), lab, mean=mu, std=sd, context=ctx)
    logit = math.log(0.02 / 0.98) + 3.0
    plain = label_scores(head(1 / (1 + math.exp(-logit))), lab, mean=mu, std=sd)
    for key in ("pit", "crps", "z"):
        torch.testing.assert_close(with_net[key], plain[key], rtol=1e-6, atol=1e-6)


def test_half_given_uniform_outlier_range_is_refused():
    from torchregress.experimental.latent import OutlierMixtureMeasurement

    with pytest.raises(ValueError, match="both low and high"):
        OutlierMixtureMeasurement(GaussianMeasurement(1), low=0.0)


def test_reported_distribution_to_moves_the_mask_with_a_positional_device():
    rep = report_from_gaussian(torch.tensor([0.1, math.nan]), torch.tensor([0.2, 1.0]))
    moved = rep.to("cpu", torch.float32)
    assert moved.observed.device == moved.means.device
    assert moved.observed.dtype == torch.bool and moved.means.dtype == torch.float32


def test_point_masses_stay_finite_in_float32():
    from torchregress.experimental.latent import mixture_moments

    w = torch.ones(2, 1, dtype=torch.float32)
    m = torch.tensor([[0.5], [1.0]], dtype=torch.float32)
    zero = torch.zeros(2, 1, dtype=torch.float32)
    crps = gaussian_mixture_crps(w, m, zero, torch.tensor([0.5, 1.0]))
    assert torch.isfinite(crps).all() and float(crps.abs().max()) < 1e-6
    mom = mixture_moments(w, m, zero)
    assert torch.isfinite(mom["mean"]).all() and bool((mom["variance"] == 0).all())
    assert torch.isnan(mom["skewness"]).all()  # undefined for a point mass, documented
    spread = mixture_moments(w, m, torch.full_like(zero, 1e-12))  # small but positive
    assert torch.isfinite(spread["excess_kurtosis"]).all()
