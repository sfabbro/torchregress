"""The five operators: mixture, convolve, censor, truncate and marginal.

Closed forms are checked against the generic path or scipy, the wrappers
against Monte Carlo, and the censored and truncated Normal CRPS against
scoringrules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scoringrules as sr
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from scipy import stats
from torch.func import vmap

import torchregress.metrics as M
from torchregress.distributions import (
    Empirical,
    SinhArcsinh,
    SkewNormal,
    StudentTMixture,
    censor,
    contains,
    convolve,
    interval,
    marginal,
    mixture,
    propagate,
    tree_map,
    truncate,
)
from torchregress.distributions._affine import AffineTransformed
from torchregress.distributions.operators import Censored, Convolved, Mixture, Truncated

F64 = torch.float64


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _r(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=_g(seed), dtype=F64)


def _pos(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.rand(*shape, generator=_g(seed), dtype=F64) + 0.5


def _tril(*batch: int, p: int = 3, seed: int = 0) -> torch.Tensor:
    a = _r(*batch, p, p, seed=seed)
    return torch.linalg.cholesky(a @ a.transpose(-1, -2) + p * torch.eye(p, dtype=F64))


# --------------------------------------------------------------------- mixture


def test_mixture_of_one_family_is_mixture_same_family() -> None:
    comps = [D.Normal(_r(4, seed=i), _pos(4, seed=i)) for i in range(3)]
    logits = _r(3, seed=9)
    mix = mixture(comps, logits)
    assert isinstance(mix, D.MixtureSameFamily) and mix.batch_shape == (4,)
    y = _r(4, seed=5)
    expected = torch.logsumexp(
        torch.stack([c.log_prob(y) for c in comps], -1) + logits.log_softmax(-1), -1
    )
    torch.testing.assert_close(mix.log_prob(y), expected)
    torch.manual_seed(0)
    assert mix.sample((7,)).shape == (7, 4)  # shared weights are expanded, so sampling works


def test_mixture_along_a_member_axis() -> None:
    members = D.Normal(_r(5, 3), _pos(5, 3))  # 5 members, 3 rows
    mix = mixture(members, dim=0)
    assert mix.batch_shape == (3,)
    y = _r(3, seed=4)
    expected = torch.logsumexp(members.log_prob(y), 0) - math.log(5)
    torch.testing.assert_close(mix.log_prob(y), expected)
    with pytest.raises(ValueError, match="dim="):
        mixture(members)


def test_mixture_of_mixed_families_against_monte_carlo() -> None:
    comps = [D.Normal(_r(3), _pos(3)), D.StudentT(4.0 + _pos(3), _r(3, seed=1), _pos(3, seed=1))]
    comps.append(D.Laplace(_r(3, seed=2), _pos(3, seed=2)))
    logits = torch.tensor([0.2, -0.3, 0.1], dtype=F64)
    mix = mixture(comps, logits)
    assert isinstance(mix, Mixture)
    torch.manual_seed(0)
    draws = mix.sample((200_000,))
    assert draws.shape == (200_000, 3)
    y = torch.tensor([0.1, -0.4, 0.7], dtype=F64)
    torch.testing.assert_close(mix.cdf(y), (draws <= y).to(F64).mean(0), atol=4e-3, rtol=0)
    torch.testing.assert_close(mix.mean, draws.mean(0), atol=2e-2, rtol=0)
    torch.testing.assert_close(mix.variance, draws.var(0), atol=5e-2, rtol=2e-2)
    q = torch.tensor([0.1, 0.5, 0.9], dtype=F64)
    torch.testing.assert_close(mix.cdf(mix.icdf(q)), q, atol=1e-6, rtol=0)
    # The density integrates to one.
    grid = torch.linspace(-40, 40, 40_001, dtype=F64).unsqueeze(-1)
    mass = torch.trapezoid(mix.log_prob(grid).exp(), grid.squeeze(-1), dim=0)
    torch.testing.assert_close(mass, torch.ones(3, dtype=F64), atol=2e-3, rtol=0)


def test_mixture_of_vector_events() -> None:
    a = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    b = D.Independent(D.Laplace(_r(4, 3, seed=1), _pos(4, 3)), 1)
    mix = mixture([a, b])
    assert isinstance(mix, Mixture) and mix.event_shape == (3,)
    torch.manual_seed(0)
    draws = mix.sample((100_000,))
    assert draws.shape == (100_000, 4, 3)
    torch.testing.assert_close(mix.mean, draws.mean(0), atol=3e-2, rtol=0)


def test_mixture_wrapper_is_a_pytree() -> None:
    mix = mixture([D.Normal(_r(4), _pos(4)), D.StudentT(5.0 + _pos(4), _r(4), _pos(4))])
    y = _r(4, seed=3)
    rows = tree_map(lambda t: t[1:3], mix)
    torch.testing.assert_close(rows.log_prob(y[1:3]), mix.log_prob(y)[1:3])
    stacked = tree_map(lambda *t: torch.stack(t), mix, mix)
    out = vmap(lambda m: m.log_prob(y))(stacked)
    torch.testing.assert_close(out, torch.stack([mix.log_prob(y)] * 2))


# -------------------------------------------------------------------- convolve


def test_convolve_closed_forms_match_quadrature() -> None:
    d, e = D.Normal(_r(5), _pos(5)), D.Normal(0.1 * _r(5, seed=1), _pos(5, seed=1))
    exact = convolve(d, e)
    assert isinstance(exact, D.Normal)
    generic = Convolved(d, e, n_points=48)
    y = _r(5, seed=2)
    torch.testing.assert_close(exact.log_prob(y), generic.log_prob(y), atol=1e-8, rtol=0)
    torch.testing.assert_close(exact.cdf(y), generic.cdf(y), atol=1e-8, rtol=0)


def test_convolve_gaussian_vectors() -> None:
    mvn = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    noise_mvn = D.MultivariateNormal(torch.zeros(3, dtype=F64), scale_tril=_tril(seed=1))
    out = convolve(mvn, noise_mvn)
    assert isinstance(out, D.MultivariateNormal)
    torch.testing.assert_close(
        out.covariance_matrix, mvn.covariance_matrix + noise_mvn.covariance_matrix
    )
    sigma = _pos(4, 3, seed=2)
    diag = D.Independent(D.Normal(torch.zeros(4, 3, dtype=F64), sigma), 1)
    out = convolve(mvn, diag)
    torch.testing.assert_close(
        out.covariance_matrix,
        mvn.covariance_matrix + torch.diag_embed(sigma.square()).to(device=sigma.device, dtype=F64),
    )
    lowrank = D.LowRankMultivariateNormal(_r(4, 3), _r(4, 3, 2), _pos(4, 3))
    out = convolve(lowrank, diag)
    assert isinstance(out, D.LowRankMultivariateNormal)
    torch.testing.assert_close(
        out.covariance_matrix,
        lowrank.covariance_matrix
        + torch.diag_embed(sigma.square()).to(device=sigma.device, dtype=F64),
    )
    both = convolve(D.Independent(D.Normal(_r(4, 3), _pos(4, 3)), 1), diag)
    assert isinstance(both, D.Independent) and isinstance(both.base_dist, D.Normal)
    shared = D.LowRankMultivariateNormal(_r(3), _r(3, 1, seed=5), _pos(3))  # for every row
    for d, family in ((lowrank, D.LowRankMultivariateNormal), (mvn, D.MultivariateNormal)):
        for out in (convolve(d, shared), convolve(shared, d)):
            assert isinstance(out, family) and out.batch_shape == (4,)
            torch.testing.assert_close(
                out.covariance_matrix, d.covariance_matrix + shared.covariance_matrix
            )


@pytest.mark.parametrize("model", ["low_rank", "diagonal"])
def test_known_noise_covariance_per_row_with_missing_targets(model: str) -> None:
    """A model covariance plus a known one per row, scored on the observed targets."""
    n, d = 6, 4
    mean, y, noise = _r(n, d), _r(n, d, seed=1), _tril(n, p=d, seed=2)
    if model == "low_rank":
        pred = D.LowRankMultivariateNormal(mean, _r(n, d, 2, seed=3), _pos(n, d))
        cov = pred.covariance_matrix
    else:
        pred = D.Independent(D.Normal(mean, _pos(n, d)), 1)
        cov = torch.diag_embed(pred.variance)
    observed = convolve(pred, D.MultivariateNormal(torch.zeros(d, dtype=F64), scale_tril=noise))
    total, seen = (cov + noise @ noise.mT).numpy(), _r(n, d, seed=4) > -0.5
    seen[0] = True
    want = [
        -stats.multivariate_normal(mean[i, m].numpy(), total[i][np.ix_(m, m)]).logpdf(y[i, m])
        for i, m in enumerate(seen.numpy())
    ]
    got = M.nll(observed, torch.where(seen, y, math.nan), mask=seen, reduction="none")
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-10)


def test_convolve_gaussian_mixture_per_row_noise() -> None:
    mix = D.MixtureSameFamily(D.Categorical(logits=_r(6, 3)), D.Normal(_r(6, 3), _pos(6, 3)))
    sigma = _pos(6, seed=4)
    out = convolve(mix, D.Normal(torch.zeros(6, dtype=F64), sigma))
    assert isinstance(out, D.MixtureSameFamily)
    torch.testing.assert_close(
        out.component_distribution.scale,
        torch.sqrt(mix.component_distribution.scale.square() + sigma.unsqueeze(-1).square()),
    )
    y = _r(6, seed=8)
    generic = Convolved(mix, D.Normal(torch.zeros(6, dtype=F64), sigma), n_points=48)
    torch.testing.assert_close(out.log_prob(y), generic.log_prob(y), atol=1e-8, rtol=0)


def test_convolve_quadrature_against_monte_carlo() -> None:
    base = SinhArcsinh(_r(3), _pos(3), _r(3, seed=1), _pos(3, seed=1))
    noise = D.Normal(torch.zeros(3, dtype=F64), 0.5 * _pos(3, seed=2))
    conv = convolve(base, noise)
    assert isinstance(conv, Convolved)
    torch.manual_seed(0)
    draws = conv.sample((400_000,))
    y = torch.tensor([-0.3, 0.2, 0.9], dtype=F64)
    torch.testing.assert_close(conv.cdf(y), (draws <= y).to(F64).mean(0), atol=3e-3, rtol=0)
    grid = torch.linspace(-15, 15, 30_001, dtype=F64).unsqueeze(-1)
    dens = conv.log_prob(grid).exp()
    mass = torch.trapezoid(dens, grid.squeeze(-1), dim=0)
    torch.testing.assert_close(mass, torch.ones(3, dtype=F64), atol=1e-4, rtol=0)
    mean = torch.trapezoid(dens * grid, grid.squeeze(-1), dim=0)
    torch.testing.assert_close(mean, draws.mean(0), atol=1e-2, rtol=0)


def test_convolve_monte_carlo_needs_n_samples() -> None:
    base = D.Independent(SkewNormal(_r(2, 3), _pos(2, 3), _r(2, 3, seed=1)), 1)
    noise = D.Independent(D.Laplace(torch.zeros(2, 3, dtype=F64), _pos(2, 3)), 1)
    with pytest.raises(ValueError, match="n_samples"):
        convolve(base, noise)
    torch.manual_seed(0)
    conv = convolve(base, noise, n_samples=20_000)
    y = _r(2, 3, seed=5)
    shifts = noise.sample((200_000,))
    reference = torch.logsumexp(base.log_prob(y - shifts), 0) - math.log(200_000)
    torch.testing.assert_close(conv.log_prob(y), reference, atol=3e-2, rtol=0)


def test_convolve_trains_the_noise_free_distribution() -> None:
    """Deconvolution: fit Normal(mu, s) to y = f + e with known per-row noise."""
    torch.manual_seed(0)
    n = 20_000
    sigma = 0.2 + 1.5 * torch.rand(n, dtype=F64)
    y = 1.0 + 0.5 * torch.randn(n, dtype=F64) + sigma * torch.randn(n, dtype=F64)
    mu = torch.zeros((), dtype=F64, requires_grad=True)
    log_s = torch.zeros((), dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([mu, log_s], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        model = D.Normal(mu, log_s.exp())
        loss = -convolve(model, D.Normal(0.0, sigma)).log_prob(y).mean()
        loss.backward()
        opt.step()
    assert abs(mu.item() - 1.0) < 0.05
    assert abs(log_s.exp().item() - 0.5) < 0.05


def _gaussian_mixture(stm: StudentTMixture, noise_cov: torch.Tensor) -> D.MixtureSameFamily:
    """The convolution of a Gaussian-component StudentTMixture, written out."""
    tril = stm.scale_tril
    cov = tril @ tril.transpose(-1, -2) + noise_cov
    return D.MixtureSameFamily(
        D.Categorical(logits=stm.log_weights), D.MultivariateNormal(stm.loc, cov)
    )


def test_convolve_gaussian_mdn_head_is_exact() -> None:
    """An MDN head (StudentTMixture, df = inf) + Gaussian noise stays a StudentTMixture."""
    logits, loc = _r(6, 3), _r(6, 3, 2, seed=1)
    sigma = 0.5 * _pos(6, 2, seed=2)
    diag_noise = D.Independent(D.Normal(torch.zeros(6, 2, dtype=F64), sigma), 1)
    y = _r(6, 2, seed=3)
    for head in (
        StudentTMixture(logits, loc, scale_diag=_pos(6, 3, 2, seed=4), df=math.inf),
        StudentTMixture(logits, loc, scale_tril=_tril(6, 3, p=2, seed=5), df=math.inf),
    ):
        exact = convolve(head, diag_noise)
        assert isinstance(exact, StudentTMixture)
        reference = _gaussian_mixture(
            head,
            torch.diag_embed(sigma.square())
            .to(device=sigma.device, dtype=sigma.dtype)
            .unsqueeze(-3),
        )
        torch.testing.assert_close(exact.log_prob(y), reference.log_prob(y))
    full_noise = D.MultivariateNormal(torch.zeros(2, dtype=F64), scale_tril=_tril(p=2, seed=6))
    exact = convolve(head, full_noise)
    assert isinstance(exact, StudentTMixture)
    reference = _gaussian_mixture(head, full_noise.covariance_matrix)
    torch.testing.assert_close(exact.log_prob(y), reference.log_prob(y))
    # One target: the closed form agrees with the one-coordinate quadrature.
    one = StudentTMixture(logits, loc[..., :1], scale_diag=_pos(6, 3, 1, seed=7), df=math.inf)
    noise = D.Independent(D.Normal(torch.zeros(6, 1, dtype=F64), sigma[:, :1]), 1)
    torch.testing.assert_close(
        convolve(one, noise).log_prob(y[:, :1]),
        Convolved(one, noise, n_points=64).log_prob(y[:, :1]),
        atol=1e-8,
        rtol=0,
    )


def test_convolve_student_t_mdn_head_needs_quadrature_or_draws() -> None:
    logits, loc = _r(4, 2), _r(4, 2, 2, seed=1)
    heavy = StudentTMixture(logits, loc, scale_diag=_pos(4, 2, 2, seed=2), df=5.0)
    noise = D.Independent(D.Normal(torch.zeros(4, 2, dtype=F64), _pos(4, 2, seed=3)), 1)
    with pytest.raises(ValueError, match="n_samples"):
        convolve(heavy, noise)
    # One target: Gauss-Hermite quadrature over the noise, no draws needed.
    one = StudentTMixture(logits, loc[..., :1], scale_diag=_pos(4, 2, 1, seed=2), df=5.0)
    noise = D.Independent(D.Normal(torch.zeros(4, 1, dtype=F64), _pos(4, 1, seed=3)), 1)
    conv = convolve(one, noise)
    assert isinstance(conv, Convolved)
    torch.manual_seed(0)
    shifts = noise.sample((200_000,))
    y = _r(4, 1, seed=4)
    reference = torch.logsumexp(one.log_prob(y - shifts), 0) - math.log(200_000)
    torch.testing.assert_close(conv.log_prob(y), reference, atol=1e-2, rtol=0)


def test_convolve_one_element_event_matches_the_scalar_event() -> None:
    params = (_r(3), _pos(3), _r(3, seed=1), _pos(3, seed=1))
    sigma = 0.5 * _pos(3, seed=2)
    scalar = convolve(SinhArcsinh(*params), D.Normal(torch.zeros(3, dtype=F64), sigma))
    vector = convolve(
        D.Independent(SinhArcsinh(*(t.unsqueeze(-1) for t in params)), 1),
        D.Independent(D.Normal(torch.zeros(3, 1, dtype=F64), sigma.unsqueeze(-1)), 1),
    )
    assert isinstance(vector, Convolved)
    y = _r(4, 6, 3, seed=3)  # sample axes in front of the batch
    torch.testing.assert_close(vector.log_prob(y.unsqueeze(-1)), scalar.log_prob(y))


def test_convolve_flow_head_with_label_noise_and_gross_errors() -> None:
    """Known label noise on a normalizing-flow head, plus a wide component for wrong labels."""
    from torchregress.losses import NormalizingFlowLoss
    from torchregress.models import create_flow_model

    torch.manual_seed(1)
    head = NormalizingFlowLoss(create_flow_model(1, 4, n_transforms=2, hidden_dims=(16, 16)))
    context = torch.randn(12, 4, requires_grad=True)
    y = torch.randn(12, 1)
    pred = head.distribution(context)
    zero = D.Independent(D.Normal(torch.zeros(12, 1), 0.0, validate_args=False), 1)
    torch.testing.assert_close(convolve(pred, zero).log_prob(y), pred.log_prob(y))
    sigma = 0.1
    observed = convolve(pred, D.Independent(D.Normal(torch.zeros(12, 1), sigma), 1))
    x, w = np.polynomial.hermite.hermgauss(32)
    shifted = torch.stack([pred.log_prob(y - math.sqrt(2.0) * sigma * float(t)) for t in x])
    reference = torch.logsumexp(
        shifted + torch.tensor(np.log(w) - 0.5 * math.log(math.pi), dtype=y.dtype)[:, None], 0
    )
    torch.testing.assert_close(observed.log_prob(y), reference)
    bad = D.Independent(D.StudentT(3.0, torch.zeros(12, 1), 2.0), 1)
    contaminated = mixture([observed, bad], logits=torch.tensor([0.95, 0.05]).log())
    loss = M.nll(contaminated, y)
    loss.backward()
    assert context.grad is not None and torch.isfinite(context.grad).all()


def test_mixture_with_a_wide_component_is_the_contamination_likelihood() -> None:
    y = torch.tensor([[4.0]], dtype=F64)
    clean = D.Independent(D.Normal(torch.zeros(1, 1, dtype=F64), 1.0), 1)
    bad = D.Independent(D.StudentT(3.0, torch.zeros(1, 1, dtype=F64), 2.0), 1)
    observed = mixture([clean, bad], logits=torch.tensor([0.9, 0.1], dtype=F64).log())
    expected = torch.logaddexp(math.log(0.9) + clean.log_prob(y), math.log(0.1) + bad.log_prob(y))
    torch.testing.assert_close(observed.log_prob(y), expected)


# ---------------------------------------------------------------------- censor


def test_censor_log_prob_is_the_tobit_likelihood() -> None:
    base = D.Normal(_r(4), _pos(4))
    low = torch.tensor([-0.5, -math.inf, 0.0, -1.0], dtype=F64)
    high = torch.tensor([math.inf, 1.0, 2.0, 0.5], dtype=F64)
    d = censor(base, low, high)
    y = torch.tensor([-0.5, 1.0, 1.3, -2.0], dtype=F64)  # at low, at high, inside, below low
    expected = torch.stack(
        [
            torch.log(base.cdf(low))[0],
            torch.log1p(-base.cdf(high))[1],
            base.log_prob(y)[2],
            torch.log(base.cdf(low))[3],
        ]
    )
    torch.testing.assert_close(d.log_prob(y), expected)


def test_censor_masses_against_monte_carlo() -> None:
    base = D.StudentT(4.0, _r(3), _pos(3))
    low, high = torch.tensor([-0.5, -1.0, 0.0], dtype=F64), torch.tensor(1.0, dtype=F64)
    d = censor(base, low, high)
    torch.manual_seed(0)
    draws = d.sample((300_000,))
    at_low = (draws == low).to(F64).mean(0)
    at_high = (draws == high).to(F64).mean(0)
    loc, scale = base.loc.numpy(), base.scale.numpy()
    ref_low = stats.t.cdf(low.numpy(), 4.0, loc, scale)
    ref_high = stats.t.sf(1.0, 4.0, loc, scale)
    np.testing.assert_allclose(at_low.numpy(), ref_low, atol=3e-3)
    np.testing.assert_allclose(at_high.numpy(), ref_high, atol=3e-3)
    np.testing.assert_allclose(
        d.log_prob(low).numpy(), stats.t.logcdf(low.numpy(), 4.0, loc, scale), rtol=1e-9
    )


def test_censored_normal_crps_matches_scoringrules() -> None:
    loc, scale = _r(6), _pos(6)
    low = torch.tensor([-0.5, -math.inf, -1.0, 0.2, -2.0, -0.1], dtype=F64)
    high = torch.tensor([1.0, 0.7, math.inf, 3.0, 2.0, 0.4], dtype=F64)
    y = torch.tensor([-0.5, 0.7, 0.3, 1.1, 2.5, 0.0], dtype=F64)
    d = censor(D.Normal(loc, scale), low, high)
    expected = sr.crps_cnormal(y.numpy(), loc.numpy(), scale.numpy(), low.numpy(), high.numpy())
    np.testing.assert_allclose(
        M.crps(d, y, reduction="none").numpy(), expected, rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(M.crps(d, y, reduction="none").numpy(), expected, rtol=1e-9)


def test_censor_gradients_stay_finite_with_open_bounds() -> None:
    loc = _r(3).requires_grad_()
    d = censor(D.Normal(loc, 1.0), low=torch.tensor([-math.inf, 0.0, -math.inf], dtype=F64))
    y = torch.tensor([0.3, 0.0, -0.2], dtype=F64)
    (-d.log_prob(y).sum() + M.crps(d, y)).backward()
    assert torch.isfinite(loc.grad).all()


def test_censor_independent_is_per_component() -> None:
    base = D.Independent(D.Normal(_r(2, 3), _pos(2, 3)), 1)
    d = censor(base, high=torch.tensor([0.0, 1.0, 2.0], dtype=F64))
    assert isinstance(d, D.Independent) and isinstance(d.base_dist, Censored)
    y = torch.tensor([[0.0, 0.5, 2.0], [-1.0, 1.0, 0.1]], dtype=F64)
    assert d.log_prob(y).shape == (2,)


def test_interval_censoring_is_the_log_mass_of_a_truncation() -> None:
    """A target known only to lie in ``[low, high]``, far in either tail as well."""
    mean = torch.zeros(3, dtype=F64, requires_grad=True)
    low = torch.tensor([-1.0, 7.0, -12.0], dtype=F64)
    high = torch.tensor([1.0, 8.0, -11.0], dtype=F64)
    got = truncate(D.Normal(mean, 1.0), low=low, high=high).log_mass
    want = [
        stats.norm.cdf(1.0) - stats.norm.cdf(-1.0),
        stats.norm.sf(7.0) - stats.norm.sf(8.0),
        stats.norm.cdf(-11.0) - stats.norm.cdf(-12.0),
    ]
    np.testing.assert_allclose(got.detach().numpy(), np.log(want), rtol=1e-8)
    got.sum().backward()
    assert torch.isfinite(mean.grad).all()

    y, width = _r(4), 2e-6  # a narrow interval is an exact observation
    d = D.Normal(_r(4, seed=1), _pos(4))
    torch.testing.assert_close(
        truncate(d, y - width / 2, y + width / 2).log_mass - math.log(width),
        d.log_prob(y),
        atol=1e-6,
        rtol=0,
    )


# -------------------------------------------------------------------- truncate


def test_truncated_normal_matches_scipy() -> None:
    loc, scale = _r(5), _pos(5)
    low = torch.tensor([-1.0, 0.0, -math.inf, 0.5, -3.0], dtype=F64)
    high = torch.tensor([1.0, math.inf, 0.3, 4.0, -2.0], dtype=F64)
    d = truncate(D.Normal(loc, scale), low, high)
    a, b = ((low - loc) / scale).numpy(), ((high - loc) / scale).numpy()
    ref = stats.truncnorm(a, b, loc.numpy(), scale.numpy())
    y = torch.clamp(_r(5, seed=7), low + 1e-3, high - 1e-3)
    np.testing.assert_allclose(d.log_prob(y).numpy(), ref.logpdf(y.numpy()), rtol=1e-8)
    np.testing.assert_allclose(d.cdf(y).numpy(), ref.cdf(y.numpy()), atol=1e-10)
    np.testing.assert_allclose(d.mean.numpy(), ref.mean(), rtol=1e-8)
    np.testing.assert_allclose(d.variance.numpy(), ref.var(), rtol=1e-7)
    u = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=F64)
    np.testing.assert_allclose(d.icdf(u).numpy(), ref.ppf(u.numpy()), rtol=1e-6, atol=1e-8)
    assert torch.isinf(d.log_prob(high + 1.0)).all()


def test_truncate_far_tail_keeps_precision() -> None:
    d = truncate(D.Normal(torch.zeros((), dtype=F64), 1.0), low=9.0)
    torch.testing.assert_close(d.log_mass, torch.special.log_ndtr(torch.tensor(-9.0, dtype=F64)))
    torch.testing.assert_close(
        d.log_prob(torch.tensor(9.0, dtype=F64)).exp(),
        torch.tensor(9.0, dtype=F64),
        rtol=2e-2,
        atol=0,
    )


@pytest.mark.parametrize(
    ("low", "high"),
    [(5.0, None), (30.0, None), (None, -30.0), (8.0, 8.2), (-8.2, -8.0), (0.1, 0.101), (-9.0, 9.0)],
)
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_truncated_normal_in_the_tails(low, high, dtype) -> None:
    ref = stats.truncnorm(-math.inf if low is None else low, math.inf if high is None else high)
    d = truncate(D.Normal(torch.zeros((), dtype=dtype), 1.0), low, high)
    spread, tol = ref.std(), 5e-3 if dtype == torch.float32 else 1e-6
    u = torch.tensor([0.01, 0.3, 0.5, 0.9], dtype=dtype)
    y = torch.as_tensor(ref.ppf(u.numpy()), dtype=dtype)
    np.testing.assert_allclose((d.icdf(u) - y).numpy() / spread, 0.0, atol=tol)
    np.testing.assert_allclose(d.cdf(y).numpy(), u.numpy(), atol=tol)
    np.testing.assert_allclose((float(d.mean) - ref.mean()) / spread, 0.0, atol=tol)
    # SciPy's variance cancels for the narrow interval.
    np.testing.assert_allclose(float(d.stddev) / spread, 1.0, rtol=max(tol, 1e-5))
    x, w = np.polynomial.legendre.leggauss(200)

    def integral(fn, a, b):
        return 0.5 * (b - a) * (w @ fn(a + 0.5 * (b - a) * (x + 1.0)))

    first, last = ref.ppf(1e-13), ref.isf(1e-13)
    crps = [
        integral(lambda t: ref.cdf(t) ** 2, first, v) + integral(lambda t: ref.sf(t) ** 2, v, last)
        for v in y.double().numpy()
    ]
    np.testing.assert_allclose(M.crps(d, y, reduction="none").numpy(), crps, rtol=tol)
    torch.manual_seed(0)
    draws = d.sample((20_000,)).double()
    assert bool(draws.isfinite().all())
    np.testing.assert_allclose((draws.mean() - ref.mean()) / spread, 0.0, atol=0.03)


def test_truncate_samples_against_moments() -> None:
    d = truncate(
        D.Gamma(2.0 * _pos(3), _pos(3)), low=0.5, high=torch.tensor([2.0, 3.0, 4.0], dtype=F64)
    )
    torch.manual_seed(0)
    draws = d.sample((100_000,))
    assert bool((draws >= 0.5).all()) and bool(
        (draws <= torch.tensor([2.0, 3.0, 4.0], dtype=F64)).all()
    )
    grid = torch.linspace(0.5, 4.0, 20_001, dtype=F64).unsqueeze(-1)
    dens = d.log_prob(grid).exp()
    mean = torch.trapezoid(dens * grid, grid.squeeze(-1), dim=0)
    torch.testing.assert_close(draws.mean(0), mean, atol=1e-2, rtol=0)


def test_truncated_normal_crps_matches_scoringrules() -> None:
    loc, scale = _r(5), _pos(5)
    low = torch.tensor([-1.0, 0.0, -math.inf, 0.5, -3.0], dtype=F64)
    high = torch.tensor([1.0, math.inf, 0.3, 4.0, 2.0], dtype=F64)
    y = torch.tensor([0.2, 0.4, -0.5, 4.0, -3.5], dtype=F64)
    d = truncate(D.Normal(loc, scale), low, high)
    expected = sr.crps_tnormal(y.numpy(), loc.numpy(), scale.numpy(), low.numpy(), high.numpy())
    np.testing.assert_allclose(
        M.crps(d, y, reduction="none").numpy(), expected, rtol=1e-8, atol=1e-12
    )


def test_truncate_gradients_stay_finite_with_open_bounds() -> None:
    loc = _r(3).requires_grad_()
    d = truncate(D.Normal(loc, 1.0), low=torch.tensor([-math.inf, 0.0, -1.0], dtype=F64))
    y = torch.tensor([0.3, 0.1, -0.2], dtype=F64)
    (-d.log_prob(y).sum() + M.crps(d, y)).backward()
    assert torch.isfinite(loc.grad).all()


def test_censored_and_truncated_are_pytrees() -> None:
    low = torch.tensor([-0.5, -math.inf, 0.0, -1.0], dtype=F64)
    y = torch.tensor([0.1, 0.3, 0.0, 0.2], dtype=F64)
    for make in (censor, truncate):
        d = make(D.Normal(_r(4), _pos(4)), low=low, high=2.0)
        assert type(d) in (Censored, Truncated)
        rows = tree_map(lambda t: t[1:3], d)
        torch.testing.assert_close(rows.log_prob(y[1:3]), d.log_prob(y)[1:3])
        leaves, spec = pytree.tree_flatten(d)
        assert len(leaves) == 4  # loc, scale, low, high


def test_operators_nest_when_one_part_has_more_batch_axes() -> None:
    """The inner result is expanded, whichever operator made it."""
    normal, family = D.Normal(_r(4), _pos(4)), SkewNormal(_r(4), _pos(4), _r(4))
    inner = {
        Mixture: mixture([normal, family]),
        Convolved: convolve(family, normal),
        Censored: censor(normal, low=-1.0),
        Truncated: truncate(family, high=2.0),
        AffineTransformed: propagate(D.AffineTransform(1.0, 2.0), D.Gamma(_pos(4), _pos(4))),
    }
    y, bound = 1.5 + _pos(4), torch.tensor([[-math.inf], [1.0]], dtype=F64)
    for kind, d in inner.items():
        assert type(d) is kind
        both = truncate(d, low=bound)
        assert both.batch_shape == (2, 4)
        expected = torch.stack([d.log_prob(y), truncate(d, low=1.0).log_prob(y)])
        torch.testing.assert_close(both.log_prob(y), expected)


# ------------------------------------------------------ one target in any layout


def _flat(family: str) -> D.Distribution:
    """A prediction of one target with batch shape ``[N]``."""
    loc, scale = _r(6), _pos(6, seed=1)
    if family == "normal":
        return D.Normal(loc, scale)
    if family == "student":
        return D.StudentT(5.0, loc, scale)
    parts = D.Normal(_r(6, 2, seed=2), _pos(6, 2, seed=3))
    return D.MixtureSameFamily(D.Categorical(logits=_r(6, 2, seed=4)), parts)


def _in_layouts(family: str) -> dict[str, D.Distribution]:
    """The same prediction with batch shape ``[N]``, with ``[N, 1]`` and with event shape ``[1]``."""
    flat = _flat(family)
    column = tree_map(lambda t: t.unsqueeze(1), flat)
    vector: D.Distribution = D.Independent(column, 1)
    if family == "mixture":  # what an MDN head returns
        parts, weights = flat.component_distribution, flat.mixture_distribution.logits
        loc, scale = parts.loc.unsqueeze(-1), parts.scale.unsqueeze(-1)
        vector = StudentTMixture(weights, loc, scale_diag=scale, df=math.inf)
    return {"[N]": flat, "[N, 1]": column, "event [1]": vector}


_OPERATORS = {
    "convolve": lambda d, r: convolve(d, D.Normal(0.0, r.exp())),
    "censor": lambda d, r: censor(d, low=r),
    "truncate": lambda d, r: truncate(d, low=r - 2.0, high=r + 2.0),
    "propagate": lambda d, r: propagate(D.AffineTransform(r, r.exp()), d),
    "mixture": lambda d, r: mixture([D.Laplace(r, 1.0), d]),
    "weighted mixture": lambda d, r: mixture([d, D.Normal(0.0, 1.0)], torch.stack([r, -r], -1)),
}


@pytest.mark.parametrize("operator", list(_OPERATORS))
@pytest.mark.parametrize("family", ["normal", "student", "mixture"])
def test_rows_stay_rows_in_every_layout_of_one_target(family: str, operator: str) -> None:
    """One value per row, ``[N]`` or ``[N, 1]``, meets its own row of any prediction."""
    op, rows, y = _OPERATORS[operator], _r(6, seed=5), _r(6, seed=6)
    y = torch.maximum(torch.minimum(y, rows + 2.0), rows - 2.0)
    expected = M.nll(op(_flat(family), rows), y, reduction="none")
    for layout, d in _in_layouts(family).items():
        for value in (rows, rows.unsqueeze(1)):
            out = op(d, value)
            assert len(out.event_shape) == (layout == "event [1]")
            assert out.batch_shape in ((6,), (6, 1))
            if operator != "mixture":  # the layout of the prediction
                assert out.batch_shape == d.batch_shape
            got = M.nll(out, y, reduction="none")
            torch.testing.assert_close(got.reshape(-1), expected)


def test_flow_of_one_target_censored_and_mixed() -> None:
    from torchregress.losses import NormalizingFlowLoss
    from torchregress.models import create_flow_model

    torch.manual_seed(0)
    head = NormalizingFlowLoss(create_flow_model(1, 4, n_transforms=2, hidden_dims=(16, 16)))
    flow = head.distribution(torch.randn(6, 4))
    limit = torch.linspace(-1.0, 1.0, 6)
    y = torch.where(torch.arange(6) % 2 == 0, limit, limit + 0.5)
    log_f = flow.log_prob(y.unsqueeze(1))
    below = marginal(flow, 0).cdf(limit).log()
    censored = censor(flow, low=limit)
    torch.testing.assert_close(
        censored.log_prob(y.unsqueeze(1)), torch.where(y == limit, below, log_f)
    )
    normal = D.Normal(torch.zeros(6, 1), 1.0)
    pool = mixture([flow, normal, D.Normal(0.0, 1.0)])
    assert pool.batch_shape == (6,) and pool.event_shape == (1,)
    each = torch.stack([log_f, *2 * [normal.log_prob(y.unsqueeze(1)).squeeze(1)]])
    torch.testing.assert_close(pool.log_prob(y.unsqueeze(1)), each.logsumexp(0) - math.log(3.0))


def test_operators_refuse_predictions_of_different_targets() -> None:
    joint = D.MultivariateNormal(torch.zeros(6, 3), torch.eye(3))
    each = D.Normal(torch.zeros(6, 3), 1.0)
    for combine in (convolve, lambda d, e: mixture([d, e])):
        for d, e in ((joint, each), (each, joint), (joint, D.Independent(each, 2))):
            with pytest.raises(ValueError, match=r"same event shape.*Independent\(dist, 1\)"):
                combine(d, e)
        assert combine(joint, D.Independent(each, 1)).event_shape == (3,)
    # Three predictions of one target against one of three targets.
    with pytest.raises(ValueError, match="same event shape"):
        mixture(
            [D.Independent(D.Normal(torch.zeros(3, 1), 1.0), 1), D.Normal(torch.zeros(3, 3), 1.0)]
        )


# -------------------------------------------------------------------- marginal


def test_marginal_of_gaussians() -> None:
    mvn = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    one = marginal(mvn, 1)
    assert isinstance(one, D.Normal)
    torch.testing.assert_close(one.scale.square(), mvn.covariance_matrix[..., 1, 1])
    two = marginal(mvn, [2, 0])
    assert isinstance(two, D.MultivariateNormal) and two.event_shape == (2,)
    torch.testing.assert_close(
        two.covariance_matrix, mvn.covariance_matrix[..., [2, 0]][..., [2, 0], :]
    )
    lowrank = D.LowRankMultivariateNormal(_r(4, 3), _r(4, 3, 2), _pos(4, 3))
    torch.testing.assert_close(
        marginal(lowrank, [0, 2]).covariance_matrix,
        lowrank.covariance_matrix[..., [0, 2]][..., [0, 2], :],
    )
    torch.testing.assert_close(marginal(lowrank, -1).variance, lowrank.variance[..., -1])


def test_marginal_of_independent_mixture_and_draws() -> None:
    ind = D.Independent(D.Laplace(_r(4, 3), _pos(4, 3)), 1)
    y = _r(4, 3, seed=1)
    torch.testing.assert_close(
        marginal(ind, 1).log_prob(y[..., 1]), ind.base_dist.log_prob(y)[..., 1]
    )
    torch.testing.assert_close(
        marginal(ind, [0, 2]).log_prob(y[..., [0, 2]]),
        ind.base_dist.log_prob(y)[..., [0, 2]].sum(-1),
    )
    mix = D.MixtureSameFamily(
        D.Categorical(logits=_r(4, 2)), D.MultivariateNormal(_r(4, 2, 3), scale_tril=_tril(4, 2))
    )
    m = marginal(mix, 0)
    assert isinstance(m, D.MixtureSameFamily) and m.event_shape == ()
    torch.manual_seed(0)
    draws = mix.sample((200_000,))
    torch.testing.assert_close(
        m.cdf(y[..., 0]), (draws[..., 0] <= y[..., 0]).to(F64).mean(0), atol=4e-3, rtol=0
    )
    emp = Empirical(draws, event_dims=1)
    torch.testing.assert_close(
        marginal(emp, 0).cdf(y[..., 0]), (draws[..., 0] <= y[..., 0]).to(F64).mean(0)
    )


@pytest.mark.parametrize("form", ["scale_tril", "scale_diag", "precision_tril"])
def test_marginal_of_student_t_mixture(form: str) -> None:
    factor = _pos(4, 2, 3) if form == "scale_diag" else _tril(4, 2)
    d = StudentTMixture(_r(4, 2), _r(4, 2, 3), df=_pos(4, 2) + 3.0, **{form: factor})
    one = marginal(d, 1)
    keep = marginal(d, [1])
    y = _r(4, seed=3)
    torch.testing.assert_close(one.log_prob(y), keep.log_prob(y.unsqueeze(-1)))
    torch.manual_seed(0)
    draws = d.sample((200_000,))
    grid = torch.linspace(-60, 0, 60_001, dtype=F64).unsqueeze(-1) + y  # [G, 4], ending at y
    cdf = torch.trapezoid(one.log_prob(grid).exp(), grid, dim=0)
    torch.testing.assert_close(cdf, (draws[..., 1] <= y).to(F64).mean(0), atol=4e-3, rtol=0)


def test_marginal_of_convolution_and_mixture_wrapper() -> None:
    base = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    noise = D.Independent(D.Laplace(torch.zeros(4, 3, dtype=F64), _pos(4, 3)), 1)
    conv = convolve(base, noise, n_samples=64)
    m = marginal(conv, 2)
    assert isinstance(m, Convolved) and m.event_shape == ()
    mix = mixture([base, noise])
    assert isinstance(marginal(mix, [0, 1]), Mixture)


def test_operators_name_what_is_not_a_distribution() -> None:
    law, y = D.Normal(torch.zeros(3), 1.0), torch.zeros(3)
    slips = {
        "convolve(dist, noise)": lambda: convolve(law, 0.1),
        "propagate(fn, dist)": lambda: propagate(law, D.AffineTransform(0.0, 2.0)),
        "mixture(components)": lambda: mixture([y, y]),
        "truncate(dist, low, high)": lambda: truncate(y, 0.0),
        "marginal(dist, dims)": lambda: marginal(y, 0),
        "interval(dist, alpha)": lambda: interval(y),
        "contains(dist, y)": lambda: contains(interval(law), y),
    }
    for call, slip in slips.items():
        with pytest.raises(TypeError) as error:
            slip()
        assert f"{call} needs a torch.distributions.Distribution, got " in str(error.value)
    with pytest.raises(ValueError, match="pass a list of distributions"):
        mixture(law, law)


def test_marginal_rejects_what_it_cannot_do() -> None:
    with pytest.raises(ValueError, match="no event axis"):
        marginal(D.Normal(0.0, 1.0), 0)
    with pytest.raises(ValueError, match="out of range"):
        marginal(D.MultivariateNormal(torch.zeros(2), torch.eye(2, dtype=torch.float32)), 2)
    with pytest.raises(NotImplementedError, match="no closed-form marginals"):
        marginal(D.Dirichlet(torch.ones(3)), 0)
