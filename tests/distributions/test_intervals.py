"""``interval(dist, alpha)``: central prediction intervals of any distribution.

Closed-form quantiles against scipy, bisected ones against the CDF they invert,
gradients of bisected quantiles against finite differences, per-target intervals of
vector events from their marginals, and the rule registry that lets calibrated
outputs return their own prediction set.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D
from scipy import stats

import torchregress.metrics as M
from torchregress.distributions import (
    Empirical,
    censor,
    contains,
    interval,
    marginal,
    mixture,
    truncate,
)
from torchregress.distributions import intervals as intervals_module
from torchregress.joint import GaussianJoint
from torchregress.losses import MixtureDensityLoss

F64 = torch.float64


def _r(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=F64)


def _mixture(loc: torch.Tensor, log_scale: torch.Tensor, logits: torch.Tensor) -> D.Distribution:
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Normal(loc, log_scale.exp()))


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.32])
def test_normal_matches_scipy(alpha: float) -> None:
    loc, scale = _r(4), _r(4, seed=1).exp()
    lo, hi = interval(D.Normal(loc, scale), alpha)
    torch.testing.assert_close(lo, torch.as_tensor(stats.norm.ppf(alpha / 2, loc, scale)))
    torch.testing.assert_close(hi, torch.as_tensor(stats.norm.ppf(1 - alpha / 2, loc, scale)))


def test_student_t_by_bisection_matches_scipy() -> None:
    df = torch.tensor([2.5, 4.0, 30.0], dtype=F64)
    loc, scale = _r(3), _r(3, seed=1).exp()
    lo, hi = interval(D.StudentT(df, loc, scale), alpha=0.1)
    ref = stats.t(df.numpy(), loc.numpy(), scale.numpy())
    torch.testing.assert_close(lo, torch.as_tensor(ref.ppf(0.05)), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(hi, torch.as_tensor(ref.ppf(0.95)), rtol=1e-9, atol=1e-9)


def test_mixture_bounds_invert_its_cdf() -> None:
    dist = _mixture(_r(5, 3) * 3, _r(5, 3, seed=1) * 0.3, _r(5, 3, seed=2))
    lo, hi = interval(dist, alpha=0.2)
    torch.testing.assert_close(dist.cdf(lo), torch.full((5,), 0.1, dtype=F64))
    torch.testing.assert_close(dist.cdf(hi), torch.full((5,), 0.9, dtype=F64))


def test_mixed_family_mixture_and_wrappers() -> None:
    mixed = mixture([D.Normal(_r(3), 1.0), D.Laplace(_r(3, seed=1), 0.5)])
    lo, hi = interval(mixed, alpha=0.1)
    torch.testing.assert_close(mixed.cdf(hi) - mixed.cdf(lo), torch.full((3,), 0.9, dtype=F64))

    base = D.Normal(torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64))
    lo, hi = interval(truncate(base, low=0.0), alpha=0.1)
    ref = stats.truncnorm(0.0, float("inf"))
    torch.testing.assert_close(lo, torch.full((2,), ref.ppf(0.05), dtype=F64))
    torch.testing.assert_close(hi, torch.full((2,), ref.ppf(0.95), dtype=F64))

    # Censoring piles the tail below -1 (mass 0.159) at the bound, so the 10% quantile
    # is the bound itself.
    lo, hi = interval(censor(base, low=-1.0), alpha=0.2)
    torch.testing.assert_close(lo, torch.full((2,), -1.0, dtype=F64))
    torch.testing.assert_close(hi, torch.full((2,), stats.norm.ppf(0.9), dtype=F64))


def test_independent_gives_per_component_intervals() -> None:
    loc, scale = _r(4, 3), _r(4, 3, seed=1).exp()
    lo, hi = interval(D.Independent(D.Normal(loc, scale), 1), alpha=0.1)
    ref_lo, ref_hi = interval(D.Normal(loc, scale), alpha=0.1)
    assert lo.shape == (4, 3)
    torch.testing.assert_close(lo, ref_lo)
    torch.testing.assert_close(hi, ref_hi)


def test_vector_events_give_marginal_intervals() -> None:
    """One axis of targets: each target's interval from its marginal, not a joint region."""
    cov = torch.tensor([[1.0, 0.6, 0.0], [0.6, 4.0, 0.3], [0.0, 0.3, 0.25]], dtype=F64)
    loc = _r(2, 3)
    lo, hi = interval(D.MultivariateNormal(loc, cov), alpha=0.1)
    assert lo.shape == (2, 3)
    ref_lo, ref_hi = interval(D.Normal(loc, cov.diagonal().sqrt()), alpha=0.1)
    torch.testing.assert_close(lo, ref_lo)
    torch.testing.assert_close(hi, ref_hi)

    draws = _r(400, 4, 2, seed=3)  # Empirical draws of two targets: sample quantiles
    lo, hi = interval(Empirical(draws, event_dims=1), alpha=0.2)
    torch.testing.assert_close(lo, torch.quantile(draws, 0.1, dim=0))
    torch.testing.assert_close(hi, torch.quantile(draws, 0.9, dim=0))


def test_student_t_mixture_marginals_are_exact_and_differentiable() -> None:
    loss = MixtureDensityLoss(n_components=3, n_features=2, df=4.0)
    out = _r(4, loss.expected_output_size)

    def objective(o: torch.Tensor) -> torch.Tensor:
        lo, hi = interval(loss.distribution(o), alpha=0.1)
        return hi.sum() + 2.0 * lo.sum()

    mix = loss.distribution(out)
    lo, hi = interval(mix, alpha=0.1)
    exact = mix.marginal_quantile([0.05, 0.95])
    assert torch.equal(lo, exact[..., 0]) and torch.equal(hi, exact[..., 1])

    leaf = out.clone().requires_grad_()
    objective(leaf).backward()
    assert leaf.grad is not None
    eps, numeric = 1e-6, torch.zeros_like(out)
    for i in range(out.numel()):
        plus, minus = out.clone(), out.clone()
        plus.view(-1)[i] += eps
        minus.view(-1)[i] -= eps
        with torch.no_grad():
            numeric.view(-1)[i] = (objective(plus) - objective(minus)) / (2 * eps)
    torch.testing.assert_close(leaf.grad, numeric, rtol=1e-5, atol=1e-6)


def test_gaussian_mixture_head_marginals_use_normal_components() -> None:
    loss = MixtureDensityLoss(n_components=2, n_features=2)  # df = inf
    mix = loss.distribution(_r(4, loss.expected_output_size))
    part = marginal(mix, 1)
    assert isinstance(part, D.MixtureSameFamily)
    assert isinstance(part.component_distribution, D.Normal)
    lo, hi = interval(mix, alpha=0.1)
    torch.testing.assert_close(part.cdf(lo[:, 1]), torch.full((4,), 0.05, dtype=F64))
    torch.testing.assert_close(part.cdf(hi[:, 1]), torch.full((4,), 0.95, dtype=F64))


def test_student_t_component_mixture_by_bisection_matches_scipy() -> None:
    """Univariate Student-t components have no cdf in torch; the mixture still has one."""
    w = torch.tensor([0.3, 0.7], dtype=F64)
    df, loc = torch.tensor([3.0, 8.0], dtype=F64), torch.tensor([-1.0, 2.0], dtype=F64)
    scale = torch.tensor([0.5, 1.5], dtype=F64)
    lo, hi = interval(
        D.MixtureSameFamily(D.Categorical(probs=w), D.StudentT(df, loc, scale)), alpha=0.1
    )

    def cdf(x: float) -> float:
        return sum(
            w[k].item() * stats.t.cdf(x, df[k].item(), loc[k].item(), scale[k].item())
            for k in range(2)
        )

    assert abs(cdf(lo.item()) - 0.05) < 1e-9
    assert abs(cdf(hi.item()) - 0.95) < 1e-9


def test_joint_predictives_larger_events_and_bad_alpha_raise() -> None:
    joint = GaussianJoint.from_covariance(
        torch.zeros(2, 3), torch.eye(3, dtype=torch.get_default_dtype()).expand(2, 3, 3)
    )
    with pytest.raises(TypeError, match="joint region"):
        interval(joint)
    with pytest.raises(TypeError, match="univariate"):
        interval(Empirical(_r(50, 2, 3, 4), event_dims=2))
    for alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            interval(D.Normal(0.0, 1.0), alpha)


def test_bisected_bounds_carry_the_implicit_gradient() -> None:
    params = [
        torch.tensor([[-1.0, 2.0], [0.5, 0.7]], dtype=F64),
        torch.tensor([[0.1, -0.3], [0.0, 0.2]], dtype=F64),
        torch.tensor([[0.3, -0.2], [1.0, 0.0]], dtype=F64),
    ]

    def objective(*p: torch.Tensor) -> torch.Tensor:
        lo, hi = interval(_mixture(*p), alpha=0.1)
        return hi.sum() + 2.0 * lo.sum()

    leaves = [p.clone().requires_grad_() for p in params]
    objective(*leaves).backward()
    eps = 1e-6
    for k, leaf in enumerate(leaves):
        assert leaf.grad is not None
        numeric = torch.zeros_like(leaf)
        for i in range(leaf.numel()):
            plus = [p.clone() for p in params]
            minus = [p.clone() for p in params]
            plus[k].view(-1)[i] += eps
            minus[k].view(-1)[i] -= eps
            with torch.no_grad():
                numeric.view(-1)[i] = (objective(*plus) - objective(*minus)) / (2 * eps)
        torch.testing.assert_close(leaf.grad, numeric, rtol=1e-6, atol=1e-7)


def test_implicit_gradient_leaves_values_unchanged() -> None:
    df = torch.tensor([3.0, 10.0], dtype=F64, requires_grad=True)
    dist = D.StudentT(df, torch.zeros(2, dtype=F64), torch.tensor([1.0, 2.0], dtype=F64))
    lo, hi = interval(dist, alpha=0.05)
    with torch.no_grad():
        lo0, hi0 = interval(dist, alpha=0.05)
    assert torch.equal(lo.detach(), lo0)
    assert torch.equal(hi.detach(), hi0)
    hi.sum().backward()
    assert df.grad is not None and bool((df.grad < 0).all())  # heavier tails, wider


def test_censored_bound_gets_no_gradient() -> None:
    df = torch.tensor([4.0], dtype=F64, requires_grad=True)
    dist = censor(D.StudentT(df, torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64)), low=-1.0)
    lo, _ = interval(dist, alpha=0.2)
    lo.sum().backward()
    assert df.grad is not None
    assert float(df.grad.abs().max()) == 0.0


class _Band:
    """A stand-in for the set of a level-set conformal output: ``|y| <= alpha``."""

    alphas = (0.1, 0.25)

    def interval(self, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full((2,), -alpha), torch.full((2,), alpha)

    def contains(self, y: torch.Tensor, alpha: float) -> torch.Tensor:
        return y.abs() <= alpha


def test_a_carried_set_takes_precedence() -> None:
    dist = D.Normal(torch.zeros(2), torch.ones(2))
    setattr(dist, intervals_module._SET_ATTR, _Band())
    lo, hi = interval(dist, alpha=0.25)
    torch.testing.assert_close(hi, torch.full((2,), 0.25))
    torch.testing.assert_close(lo, torch.full((2,), -0.25))
    assert contains(dist, torch.tensor([0.2, 0.3]), alpha=0.25).tolist() == [True, False]
    with pytest.raises(ValueError, match="several levels"):
        interval(dist)
    # Another level is an interval of the distribution itself.
    _, hi = interval(dist, alpha=0.5)
    torch.testing.assert_close(hi, torch.full((2,), 0.6745), atol=1e-4, rtol=0)
    # Plain Normals are untouched.
    _, hi = interval(D.Normal(torch.zeros(2), torch.ones(2)), alpha=0.25)
    assert float(hi[0]) > 1.0


def test_contains_is_membership_in_the_closed_central_interval() -> None:
    dist = D.Normal(torch.zeros(3), torch.ones(3))
    lo, hi = interval(dist, alpha=0.1)
    assert contains(dist, lo).all() and contains(dist, hi).all()
    y = torch.tensor([[0.0, 1.0, 2.0], [-2.0, 0.0, 1.7]])  # [S, n]
    assert contains(dist, y).tolist() == [[True, True, False], [False, True, False]]
    assert contains(dist, y[0].unsqueeze(-1)).tolist() == [True, True, False]  # [n, 1]
    with pytest.raises(ValueError, match="y has shape"):
        contains(dist, torch.zeros(4))


def test_interval_metrics_use_it() -> None:
    dist = D.StudentT(torch.full((50,), 3.0, dtype=F64), _r(50), _r(50, seed=1).exp())
    y = _r(50, seed=2) * 2
    lo, hi = interval(dist, alpha=0.1)
    torch.testing.assert_close(
        M.interval_score(dist, y, alpha=0.1), M.interval_score((lo, hi), y, alpha=0.1)
    )
    torch.testing.assert_close(M.coverage(dist, y, alpha=0.1), M.coverage((lo, hi), y, alpha=0.1))
