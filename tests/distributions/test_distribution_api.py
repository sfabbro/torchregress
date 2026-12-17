"""0.6 distribution API: losses and metrics take ``torch.distributions`` objects.

Checks that the packed path and the distribution path agree, that closed forms
match sample estimators and fixed reference values, and that partial masks give
the exact marginal.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import (
    Categorical,
    Independent,
    Laplace,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    StudentT,
)

import torchregress.losses as L
import torchregress.metrics as M
from torchregress.distributions import Empirical, Histogram, QuantileDistribution
from torchregress.distributions.crps import crps

B = 6


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=_g(seed), dtype=torch.float64)


def _rand(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.rand(*shape, generator=_g(seed), dtype=torch.float64)


def _counts(seed: int = 0) -> torch.Tensor:
    return torch.poisson(2.0 * torch.ones(B, dtype=torch.float64), generator=_g(seed))


# (loss, packed prediction, target): every NLL loss whose packed output encodes a distribution.
NLL_CASES = {
    "GaussianNLLLoss": lambda: (
        L.GaussianNLLLoss(),
        (_randn(B, 1), _rand(B, 1, seed=1) + 0.3),
        _randn(B, 1, seed=2),
    ),
    "MultivariateGaussianLoss": lambda: (
        L.MultivariateGaussianLoss(),
        (_randn(B, 3), 1.5 * torch.eye(3, dtype=torch.float64) + 0.2),
        _randn(B, 3, seed=2),
    ),
    "LowRankGaussianLoss": lambda: (
        L.LowRankGaussianLoss(),
        (_randn(B, 3), 0.3 * _randn(B, 3, 2, seed=1), _rand(B, 3, seed=3) + 0.2),
        _randn(B, 3, seed=2),
    ),
    "SkewNormalNLLLoss": lambda: (L.SkewNormalNLLLoss(), _randn(B, 3), _randn(B, seed=2)),
    "SkewTLoss": lambda: (L.SkewTLoss(), _randn(B, 4), _randn(B, seed=2)),
    "JohnsonSUNLLLoss": lambda: (L.JohnsonSUNLLLoss(), _randn(B, 4), _randn(B, seed=2)),
    "SinhArcsinhNLLLoss": lambda: (L.SinhArcsinhNLLLoss(), 0.3 * _randn(B, 4), _randn(B, seed=2)),
    "GEVNLLLoss": lambda: (L.GEVNLLLoss(), 0.1 * _randn(B, 3), 0.3 * _randn(B, seed=2)),
    "AsymmetricLaplaceNLLLoss": lambda: (
        L.AsymmetricLaplaceNLLLoss(),
        _randn(B, 3),
        _randn(B, seed=2),
    ),
    "BetaRegressionNLLLoss": lambda: (
        L.BetaRegressionNLLLoss(),
        _randn(B, 2),
        0.8 * _rand(B, seed=2) + 0.1,
    ),
    "ZeroInflatedPoissonNLLLoss": lambda: (
        L.ZeroInflatedPoissonNLLLoss(),
        (_randn(B), _randn(B, seed=1)),
        _counts(),
    ),
    "NegativeBinomialNLLLoss": lambda: (
        L.NegativeBinomialNLLLoss(),
        (_randn(B), _rand(B, seed=1) + 0.5),
        _counts(),
    ),
    "StudentTLoss": lambda: (L.StudentTLoss(), _randn(B, 1), _randn(B, 1, seed=2)),
    "MixtureDensityLoss": lambda: (
        L.MixtureDensityLoss(n_components=2, n_features=1),
        _randn(B, 6),
        _randn(B, 1, seed=2),
    ),
}


def _shape_like(y: torch.Tensor, dist: torch.distributions.Distribution) -> torch.Tensor:
    want = len(dist.batch_shape) + len(dist.event_shape)
    if y.dim() == want + 1 and y.shape[-1] == 1:
        return y.squeeze(-1)
    if y.dim() == want - 1:
        return y.unsqueeze(-1)
    return y


@pytest.mark.parametrize("name", sorted(NLL_CASES))
def test_packed_equals_distribution_equals_nll(name: str) -> None:
    loss, packed, y = NLL_CASES[name]()
    dist = loss.distribution(packed)
    from_packed = loss(packed, y)
    from_dist = loss(dist, y)
    by_hand = -dist.log_prob(_shape_like(y, dist)).mean()
    torch.testing.assert_close(from_packed, from_dist, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(from_packed, by_hand, rtol=1e-6, atol=1e-6)


def test_gaussian_packed_matches_hand_built_normal() -> None:
    mean, log_var, y = _randn(B, 1), _randn(B, 1, seed=1), _randn(B, 1, seed=2)
    loss = L.GaussianNLLLoss(eps=0.0)
    dist = Normal(mean, (0.5 * log_var).exp())
    torch.testing.assert_close(loss((mean, log_var), y), loss(dist, y))
    torch.testing.assert_close(loss((mean, log_var), y), M.nll(dist, y))
    var = log_var.exp()
    raw = L.GaussianNLLLoss(eps=0.0, log_variance=False)
    torch.testing.assert_close(raw((mean, var), y), M.nll(dist, y))


def test_gaussian_crps_loss_matches_closed_form() -> None:
    mean, log_var, y = _randn(B, 1), _randn(B, 1, seed=1), _randn(B, 1, seed=2)
    expected = crps(Normal(mean, (0.5 * log_var).exp()), y).mean()
    torch.testing.assert_close(L.GaussianCRPSLoss(eps=0.0)((mean, log_var), y), expected)


def test_wrong_distribution_type_is_rejected() -> None:
    with pytest.raises(TypeError):
        L.GaussianNLLLoss()(Laplace(torch.zeros(3), torch.ones(3)), torch.zeros(3))


# --------------------------------------------------------------------------- #
# CRPS: fixed reference values and closed form against the fair sample estimator
# --------------------------------------------------------------------------- #
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


@pytest.mark.parametrize(
    ("dist", "y", "expected"),
    [
        # N(0, 1): sigma * [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]
        (Normal(0.0, 1.0), 0.0, 2 / math.sqrt(2 * math.pi) - _INV_SQRT_PI),
        (Normal(0.0, 1.0), 1.0, 0.6826894921370859 + 2 * 0.24197072451914337 - _INV_SQRT_PI),
        (Normal(1.0, 2.0), 1.0, 2.0 * (2 / math.sqrt(2 * math.pi) - _INV_SQRT_PI)),
        # Laplace(mu, b): |y - mu| + b exp(-|y - mu| / b) - 3 b / 4
        (Laplace(0.0, 1.0), 0.0, 0.25),
        (Laplace(0.0, 2.0), 1.0, 1.0 + 2.0 * math.exp(-0.5) - 1.5),
    ],
)
def test_crps_fixed_values(
    dist: torch.distributions.Distribution, y: float, expected: float
) -> None:
    got = M.crps(dist, torch.tensor(y), reduction="none")
    assert float(got) == pytest.approx(expected, abs=1e-6)


def _closed_form_cases() -> dict[str, torch.distributions.Distribution]:
    loc, scale = _randn(4), _rand(4, seed=1) + 0.5
    mix = MixtureSameFamily(
        Categorical(probs=torch.tensor([[0.3, 0.7]] * 4, dtype=torch.float64)),
        Normal(torch.stack([loc - 1, loc + 1], -1), torch.stack([scale, 0.5 * scale], -1)),
    )
    edges = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64)
    return {
        "normal": Normal(loc, scale),
        "laplace": Laplace(loc, scale),
        "student_t": StudentT(torch.full_like(loc, 5.0), loc, scale),
        "normal_mixture": mix,
        "histogram": Histogram(edges, _rand(4, 12, seed=2) + 0.1),
        "quantiles": QuantileDistribution(
            [0.05, 0.25, 0.5, 0.75, 0.95],
            loc[:, None]
            + scale[:, None] * torch.tensor([-1.64, -0.67, 0.0, 0.67, 1.64], dtype=torch.float64),
        ),
    }


@pytest.mark.parametrize("name", sorted(_closed_form_cases()))
def test_crps_closed_form_matches_sample_estimator(name: str) -> None:
    dist = _closed_form_cases()[name]
    y = _randn(4, seed=5)
    exact = crps(dist, y)
    torch.manual_seed(0)
    draws = dist.sample((40_000,))
    sampled = crps(Empirical(draws), y)
    torch.testing.assert_close(exact, sampled, rtol=0.03, atol=0.01)


def test_crps_without_closed_form_needs_n_samples() -> None:
    from torchregress.distributions import SkewNormal

    dist = SkewNormal(torch.zeros(3), torch.ones(3), torch.ones(3))
    with pytest.raises(NotImplementedError, match="n_samples"):
        M.crps(dist, torch.zeros(3))
    assert torch.isfinite(M.crps(dist, torch.zeros(3), n_samples=256))


# --------------------------------------------------------------------------- #
# Partial masks give the exact marginal
# --------------------------------------------------------------------------- #
def _mvn() -> MultivariateNormal:
    a = _randn(B, 3, 3, seed=7)
    cov = a @ a.transpose(-1, -2) + 0.5 * torch.eye(3, dtype=torch.float64)
    return MultivariateNormal(_randn(B, 3, seed=8), covariance_matrix=cov)


def test_masked_mvn_nll_equals_dropped_dimensions() -> None:
    dist, y = _mvn(), _randn(B, 3, seed=9)
    mask = torch.ones(B, 3, dtype=torch.bool)
    mask[:, 1] = False
    keep = [0, 2]
    sub = MultivariateNormal(
        dist.loc[:, keep], covariance_matrix=dist.covariance_matrix[:, keep][:, :, keep]
    )
    expected = -sub.log_prob(y[:, keep])
    got = M.nll(dist, y, mask=mask, reduction="none")
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(L.MultivariateGaussianLoss()(dist, y, mask=mask), expected.mean())


def test_row_specific_masks_and_fully_masked_rows() -> None:
    dist, y = _mvn(), _randn(B, 3, seed=9)
    mask = torch.tensor(
        [[1, 1, 1], [1, 0, 1], [0, 0, 1], [0, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=torch.bool
    )
    per_row = M.nll(dist, y, mask=mask, reduction="none")
    for i in range(B):
        keep = mask[i].nonzero().flatten()
        if keep.numel() == 0:
            assert per_row[i] == 0
            continue
        sub = MultivariateNormal(
            dist.loc[i, keep], covariance_matrix=dist.covariance_matrix[i][keep][:, keep]
        )
        torch.testing.assert_close(per_row[i], -sub.log_prob(y[i, keep]))
    # The fully masked row is left out of the mean.
    observed = mask.any(-1)
    torch.testing.assert_close(M.nll(dist, y, mask=mask), per_row[observed].mean())


def test_masked_independent_normal_drops_entries() -> None:
    loc, scale, y = _randn(B, 3), _rand(B, 3, seed=1) + 0.3, _randn(B, 3, seed=2)
    mask = _rand(B, 3, seed=4) > 0.4
    mask[:, 0] = True
    got = M.nll(Independent(Normal(loc, scale), 1), y, mask=mask, reduction="none")
    expected = -(Normal(loc, scale).log_prob(y) * mask).sum(-1)
    torch.testing.assert_close(got, expected)


# --------------------------------------------------------------------------- #
# HPD and variogram: exact paths against sampling
# --------------------------------------------------------------------------- #
def test_hpd_level_normal_exact_matches_sampling() -> None:
    loc, scale, y = _randn(B), _rand(B, seed=1) + 0.5, _randn(B, seed=2)
    exact = M.hpd_level(Normal(loc, scale), y)
    # A one-component mixture has no exact path, so it goes through sampling.
    one = MixtureSameFamily(
        Categorical(probs=torch.ones(B, 1, dtype=torch.float64)),
        Normal(loc[:, None], scale[:, None]),
    )
    torch.manual_seed(0)
    sampled = M.hpd_level(one, y, n_samples=40_000)
    torch.testing.assert_close(exact, sampled, rtol=0.0, atol=0.01)


def test_hpd_level_mvn_exact_is_chi2_cdf() -> None:
    dist, y = _mvn(), _randn(B, 3, seed=9)
    diff = (y - dist.loc).unsqueeze(-1)
    maha = (diff.transpose(-1, -2) @ torch.linalg.solve(dist.covariance_matrix, diff)).flatten()
    expected = torch.special.gammainc(torch.tensor(1.5, dtype=torch.float64), maha / 2)
    torch.testing.assert_close(M.hpd_level(dist, y), expected)


@pytest.mark.parametrize("p", [1.0, 2.0])
def test_variogram_gaussian_exact_matches_samples(p: float) -> None:
    loc, scale, y = _randn(4, 3), _rand(4, 3, seed=1) + 0.5, _randn(4, 3, seed=2)
    dist = Independent(Normal(loc, scale), 1)
    exact = M.variogram_score(dist, y, p=p, reduction="none")
    torch.manual_seed(0)
    sampled = M.variogram_score(
        Empirical(dist.sample((40_000,)), event_dims=1), y, p=p, reduction="none"
    )
    torch.testing.assert_close(exact, sampled, rtol=0.05, atol=0.05)


def test_energy_score_reduces_to_crps_in_one_dimension() -> None:
    draws, y = _randn(200, B), _randn(B, seed=3)
    es = M.energy_score(
        Empirical(draws.unsqueeze(-1), event_dims=1), y.unsqueeze(-1), reduction="none"
    )
    torch.testing.assert_close(es, M.crps(Empirical(draws), y, reduction="none"))


# --------------------------------------------------------------------------- #
# Weights, masks and stateful accumulation
# --------------------------------------------------------------------------- #
def test_weights_and_masks_follow_the_loss_convention() -> None:
    dist, y = Normal(_randn(B), _rand(B, seed=1) + 0.5), _randn(B, seed=2)
    per_row = M.crps(dist, y, reduction="none")
    w = _rand(B, seed=3)
    torch.testing.assert_close(M.crps(dist, y, weights=w), (w * per_row).sum() / w.sum())
    mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.bool)
    torch.testing.assert_close(M.crps(dist, y, mask=mask), per_row[mask].mean())
    torch.testing.assert_close(M.crps(dist, y, mask=mask, reduction="sum"), per_row[mask].sum())
    with pytest.raises(ValueError):
        M.crps(dist, y, weights=-w)


@pytest.mark.parametrize(
    ("cls", "fn"),
    [
        (M.NLLScore, M.nll),
        (M.ContinuousRankedProbabilityScore, M.crps),
        (M.DawidSebastianiScore, M.dawid_sebastiani),
    ],
)
def test_stateful_metric_accumulates_like_one_batch(cls: type, fn: object) -> None:
    loc, scale, y = _randn(2 * B), _rand(2 * B, seed=1) + 0.5, _randn(2 * B, seed=2)
    w = _rand(2 * B, seed=3)
    metric = cls()
    metric.update(Normal(loc[:B], scale[:B]), y[:B], weights=w[:B])
    metric.update(Normal(loc[B:], scale[B:]), y[B:], weights=w[B:])
    expected = fn(Normal(loc, scale), y, weights=w)  # type: ignore[operator]
    torch.testing.assert_close(metric.compute(), expected.to(metric.compute()))


def test_interval_metrics_take_tuples_or_distributions() -> None:
    dist, y = Normal(_randn(B), _rand(B, seed=1) + 0.5), _randn(B, seed=2)
    bounds = (dist.icdf(torch.tensor(0.05)), dist.icdf(torch.tensor(0.95)))
    torch.testing.assert_close(M.interval_score(dist, y, alpha=0.1), M.interval_score(bounds, y))
    torch.testing.assert_close(M.coverage(dist, y, alpha=0.1), M.coverage(bounds, y))
    torch.testing.assert_close(M.interval_width(dist, alpha=0.1), M.interval_width(bounds))


def test_interval_metrics_on_a_mixture_without_icdf() -> None:
    """MixtureSameFamily has no icdf; interval metrics bisect its cdf."""
    from torch.distributions import Categorical, MixtureSameFamily, Normal

    from torchregress.metrics import coverage, interval_width

    torch.manual_seed(0)
    logits = torch.zeros(5, 2)
    comp = Normal(torch.tensor([[-2.0, 2.0]]).expand(5, 2), torch.ones(5, 2))
    mix = MixtureSameFamily(Categorical(logits=logits), comp)
    width = interval_width(mix, alpha=0.1, reduction="none")
    draws = mix.sample((200_000,))
    lo, hi = torch.quantile(draws, 0.05, dim=0), torch.quantile(draws, 0.95, dim=0)
    torch.testing.assert_close(width, hi - lo, atol=0.03, rtol=0)
    y = mix.sample((1,)).squeeze(0)
    assert 0.0 <= float(coverage(mix, y, alpha=0.1)) <= 1.0
