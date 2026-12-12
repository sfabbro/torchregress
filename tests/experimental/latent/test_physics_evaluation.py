"""Orthogonal physics residual, forward-model source and leave-one-source-out tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from torchregress.experimental.latent import (
    ForwardModelMeasurement,
    LatentLabelNLL,
    OrthogonalResidualForward,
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


def test_synthetic_example_recovers_ground_truth():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))
    try:
        import latent_label_selection as ex
    finally:
        sys.path.pop(0)
    torch.set_default_dtype(torch.float32)
    out = ex.main(n=2000, epochs=40, run_loso=False)
    assert out["rmse_latent"] < 0.5 * out["rmse_naive_spec"]
    assert out["rmse_latent"] < 0.5 * out["rmse_naive_pooled"]
    assert abs(out["phot_bias"] - ex.TRUE["phot_bias"]) < 0.08
    assert out["spec_slope"] < -0.5  # the y-dependent selection is detected with the right sign
    assert out["outlier_auc"] > 0.85


def test_distributional_example_runs_end_to_end():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "examples"))
    try:
        import latent_label_distributional as ex
    finally:
        sys.path.pop(0)
    torch.set_default_dtype(torch.float32)
    out = ex.main(n=400, epochs=3)
    expected = {"naive_spec", "naive_pooled", "latent_no_prior", "latent", "latent_without_pdf"}
    assert expected | {"pdf_scores_held_out", "pdf_scores_in_sample"} == set(out)
    for name in expected:
        assert all(math.isfinite(v) for v in out[name].values()), name
    assert {"pdf_bias", "pdf_extra_scatter", "spec_outlier_rate"} <= set(out["latent"])
    assert math.isfinite(out["pdf_scores_held_out"]["log_score"])


def test_source_holdout_scores_broadcast_a_per_row_predictive_over_label_dims():
    from torchregress.experimental.latent import source_holdout_scores

    torch.manual_seed(0)
    mu, sd = torch.randn(50), torch.full((50,), 0.3)
    obs = mu.unsqueeze(-1) + 0.3 * torch.randn(50, 2)
    out = source_holdout_scores(mu, sd, obs, noise_std=torch.full((50,), 0.01))
    assert out["n"] == 100.0 and math.isfinite(out["nll"])
