"""Orthogonal physics residual, forward-model source and leave-one-source-out tests."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from torchregress.experimental.latent import (
    ConstantSelection,
    ForwardModelMeasurement,
    GaussianMeasurement,
    LatentLabelNLL,
    LogisticSelection,
    OrthogonalResidualForward,
    OutlierMixtureMeasurement,
    gaussian_nodes,
    jacobian_rows,
    leave_one_source_out,
    source_holdout_scores,
)

WAVE = torch.linspace(-3, 3, 40)


def line_profile(theta, context=None):
    """Absorption line with depth theta[:, 0] and width theta[:, 1]."""
    depth, width = theta[:, :1], theta[:, 1:2]
    return 1 - depth * torch.exp(-0.5 * WAVE.square() / width.square())


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, len(WAVE)))

    def forward(self, theta, context=None):
        return self.net(theta)


def _theta(n=5):
    torch.manual_seed(1)
    return torch.stack([torch.rand(n) * 0.5 + 0.2, torch.rand(n) * 0.5 + 0.5], -1)


def test_jacobian_rows_match_autograd():
    theta = _theta()
    jac = jacobian_rows(line_profile, theta)
    for i in range(theta.shape[0]):
        ref = torch.autograd.functional.jacobian(lambda t: line_profile(t[None])[0], theta[i])
        torch.testing.assert_close(jac[i], ref)


@pytest.mark.parametrize("weighted", [False, True])
def test_projected_residual_is_orthogonal_to_jacobian_in_noise_metric(weighted):
    theta = _theta()
    model = OrthogonalResidualForward(line_profile, Residual(), ridge=0.0)
    noise = torch.rand(5, len(WAVE)) * 0.05 + 0.01 if weighted else None
    comp = model.components(theta, noise_std=noise)
    w = 1.0 if noise is None else noise.square().reciprocal()
    score = (comp.jacobian * (w * comp.residual).unsqueeze(-1)).sum(1)  # J^T W r_perp
    scale = (comp.jacobian.abs() * (w * comp.residual.abs()).unsqueeze(-1)).sum(1)
    assert (score.abs() / scale).max() < 1e-8
    torch.testing.assert_close(comp.prediction, comp.physics + comp.residual)


def test_parallel_discrepancy_is_removed_and_fraction_reported():
    theta = _theta()
    jac = jacobian_rows(line_profile, theta)
    parallel = (jac @ torch.tensor([0.05, -0.1])).detach()
    model = OrthogonalResidualForward(line_profile, lambda t, c: parallel, ridge=0.0)
    torch.testing.assert_close(model(theta), line_profile(theta), atol=1e-9, rtol=0)
    torch.testing.assert_close(
        model.parallel_fraction(theta, parallel), torch.ones(5), atol=1e-7, rtol=0
    )
    model2 = OrthogonalResidualForward(line_profile, Residual(), ridge=0.0)
    orth = model2.components(theta).residual.detach()
    torch.testing.assert_close(
        model.parallel_fraction(theta, orth), torch.zeros(5), atol=1e-8, rtol=0
    )


def test_gradients_reach_theta_and_residual_parameters():
    theta = _theta().requires_grad_(True)
    res = Residual()
    out = OrthogonalResidualForward(line_profile, res)(theta).square().sum()
    out.backward()
    assert theta.grad is not None and torch.isfinite(theta.grad).all()
    assert all(p.grad is not None for p in res.parameters())


def test_jacobian_parallel_discrepancy_biases_theta_exactly_as_documented():
    """Without anchors the parallel part of the missing physics becomes a label offset."""
    torch.manual_seed(0)
    a = torch.randn(30, 2)

    def linear(theta, context=None):
        return theta @ a.T

    theta_true = torch.tensor([[0.3, -0.7]])
    c = torch.tensor([0.2, 0.1])
    delta_orth = torch.randn(1, 30)
    delta_orth = delta_orth - (a @ torch.linalg.lstsq(a, delta_orth.T).solution).T
    obs = linear(theta_true) + (a @ c)[None] + delta_orth
    # residual network that learned the *whole* discrepancy perfectly
    model = OrthogonalResidualForward(linear, lambda t, ctx: (a @ c)[None] + delta_orth, ridge=0.0)
    theta = torch.zeros(1, 2, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (obs - model(theta)).square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    torch.testing.assert_close(theta.detach(), theta_true + c, atol=1e-5, rtol=0)


def test_forward_model_measurement_matches_manual_gaussian():
    fwd = OrthogonalResidualForward(line_profile, Residual())
    head = ForwardModelMeasurement(fwd)
    loss = LatentLabelNLL({"spectrum": head}, reduction="none")
    theta_mean, theta_std = _theta(3), torch.full((3, 2), 0.05)
    nodes = gaussian_nodes(theta_mean, theta_std, order=4)
    noise = torch.full((3, len(WAVE)), 0.02)
    obs = line_profile(theta_mean) + 0.02 * torch.randn(3, len(WAVE))
    got = -loss(nodes, {"spectrum": obs}, noise_std={"spectrum": noise})
    b, q, d = nodes.values.shape
    pred = fwd(nodes.values.reshape(b * q, d)).reshape(b, q, -1)
    lp = (
        -0.5 * ((obs[:, None] - pred) / 0.02) ** 2 - math.log(0.02) - 0.5 * math.log(2 * math.pi)
    ).sum(-1)
    torch.testing.assert_close(got, torch.logsumexp(lp + nodes.log_weights, 1))


def test_source_holdout_scores_on_calibrated_predictions():
    torch.manual_seed(0)
    n = 20000
    mean, std = torch.randn(n), torch.full((n,), 0.5)
    noise = torch.full((n,), 0.2)
    obs = mean + 0.1 + torch.randn(n) * math.hypot(0.5, 0.2)
    obs[:100] = math.nan
    s = source_holdout_scores(mean, std, obs, noise)
    assert s["n"] == n - 100
    assert abs(s["bias"] - 0.1) < 0.02 and abs(s["z_std"] - 1) < 0.03
    assert abs(s["coverage_68"] - 0.68) < 0.02 and abs(s["coverage_95"] - 0.95) < 0.01
    assert s["outlier_fraction"] < 1e-3
    assert math.isnan(source_holdout_scores(mean[:3], std[:3], torch.full((3,), math.nan))["bias"])


def test_leave_one_source_out_calls_fit_and_score_once_per_source():
    calls = []

    def fit(held_out):
        calls.append(held_out)
        return {"held": held_out}

    def score(model, held_out):
        assert model["held"] == held_out
        return {"bias": {"a": 1.0, "b": 3.0}[held_out], "nll": math.nan if held_out == "a" else 2.0}

    res = leave_one_source_out(["a", "b"], fit, score)
    assert calls == ["a", "b"]
    assert res.mean == {"bias": 2.0, "nll": 2.0}
    assert res.table()[0] == {"source": "a", "bias": 1.0, "nll": math.nan} or math.isnan(
        res.table()[0]["nll"]
    )


def _train(net, loss_fn, params, n, epochs=40):
    opt = torch.optim.Adam(params, lr=3e-3)
    for _ in range(epochs):
        for rows in torch.randperm(n).split(256):
            opt.zero_grad()
            loss_fn(*net(rows), rows).backward()
            opt.step()


def test_fit_recovers_the_truth_behind_a_selected_and_a_biased_source():
    """``anchor`` labels low values more often and is wrong in 5% of its rows; ``cheap`` is off by
    0.4. The fit finds the curve, the offset, the selection and the wrong labels."""
    torch.manual_seed(0)
    n = 2000
    x = torch.rand(n, 1) * 4 - 2
    curve = torch.sin(1.5 * x[:, 0]) + 0.5 * x[:, 0]
    y = curve + 0.25 * torch.randn(n)
    wrong = torch.rand(n) < 0.05
    anchor = torch.where(wrong, 8 * torch.rand(n) - 4, y + 0.05 * torch.randn(n))
    anchor[torch.rand(n) > torch.sigmoid(1 - 2.5 * y)] = math.nan
    cheap = y + 0.4 + 0.3 * torch.randn(n)
    cheap[torch.rand(n) > 0.6] = math.nan
    obs = {"anchor": anchor, "cheap": cheap}
    sigma = {"anchor": torch.full((n,), 0.05), "cheap": torch.full((n,), 0.3)}

    def fit(objective, extra=()):
        torch.manual_seed(0)
        net = nn.Sequential(
            nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )

        def head(rows):
            out = net(x[rows])
            return out[:, 0], nn.functional.softplus(out[:, 1]) + 1e-3

        _train(head, objective, [*net.parameters(), *extra], n)
        with torch.no_grad():
            mean, std = head(slice(None))
        return mean, std, float((mean - curve).square().mean().sqrt())

    def ignored(mean, std, rows):  # every label taken as it is
        labels = torch.stack([v[rows] for v in obs.values()])
        z = (labels.nan_to_num(0.0) - mean) / std
        return (0.5 * z.square() + std.log())[labels.isfinite()].mean()

    heads = {
        "anchor": OutlierMixtureMeasurement(
            GaussianMeasurement(1, learn_bias=False), rate=0.02, low=-4.0, high=4.0
        ),
        "cheap": GaussianMeasurement(1),
    }
    selection = {
        "anchor": LogisticSelection(1, depends_on_latent=True),
        "cheap": ConstantSelection(0.5),
    }
    loss_fn = LatentLabelNLL(heads, selection)

    def pick(values, rows):
        return {k: v[rows] for k, v in values.items()}

    def latent(mean, std, rows):
        labels, errors = pick(obs, rows), pick(sigma, rows)
        nodes = loss_fn.adaptive_nodes(mean, std, labels, noise_std=errors, order=12)
        return loss_fn(nodes, labels, noise_std=errors)

    mean, std, error = fit(latent, loss_fn.parameters())
    assert error < 0.5 * fit(ignored)[2]
    assert abs(loss_fn.measurement["cheap"].bias.item() - 0.4) < 0.08
    assert loss_fn.selection["anchor"].net.weight[0, 0].item() < -0.5
    with torch.no_grad():
        nodes = loss_fn.adaptive_nodes(mean, std, obs, noise_std=sigma, order=12)
        found = loss_fn.posterior(nodes, obs, noise_std=sigma).outlier_probability["anchor"]
    seen = anchor.isfinite()
    bad, good = found[seen & wrong], found[seen & ~wrong]
    assert (bad[:, None] > good).double().mean() > 0.85


def test_source_holdout_scores_broadcast_a_per_row_predictive_over_label_dims():
    from torchregress.experimental.latent import source_holdout_scores

    torch.manual_seed(0)
    mu, sd = torch.randn(50), torch.full((50,), 0.3)
    obs = mu.unsqueeze(-1) + 0.3 * torch.randn(50, 2)
    out = source_holdout_scores(mu, sd, obs, noise_std=torch.full((50,), 0.01))
    assert out["n"] == 100.0 and math.isfinite(out["nll"])
