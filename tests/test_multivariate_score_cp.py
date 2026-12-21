"""Unit tests for multivariate scalar-score conformal regions (ICLR MTTA)."""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Independent, MultivariateNormal, Normal

from torchregress.conformal.predictors import MultivariateScoreConformal
from torchregress.distributions import contains


def _diagonal(mu: torch.Tensor, var: torch.Tensor) -> Independent:
    return Independent(Normal(mu, var.sqrt()), 1)


def test_known_gaussian_joint_region() -> None:
    """d=2, known covariance, n=2000 calibration: joint coverage within 1% of 0.90."""
    torch.manual_seed(0)
    d = 2
    cov = torch.tensor([[1.0, 0.6], [0.6, 1.0]])
    n = 2000
    mu_cal = torch.zeros(n, d)
    y_cal = MultivariateNormal(mu_cal, covariance_matrix=cov.expand(n, d, d)).sample()
    mcp = MultivariateScoreConformal(0.10).fit(MultivariateNormal(mu_cal, cov), y_cal)

    n_test = 200_000
    test = MultivariateNormal(torch.zeros(n_test, d), covariance_matrix=cov.expand(n_test, d, d))
    covered = contains(mcp(test), test.sample())
    emp = float(covered.float().mean())
    assert abs(emp - 0.90) < 0.01, emp


def test_uniform_weights_reduce_to_split_cp() -> None:
    torch.manual_seed(1)
    n, d = 500, 3
    pred = _diagonal(torch.zeros(n, d), torch.ones(n, d))
    y = torch.randn(n, d)
    mcp_w = MultivariateScoreConformal(0.1).fit(pred, y, weights=torch.ones(n))
    mcp_n = MultivariateScoreConformal(0.1).fit(pred, y)
    assert float(mcp_w.threshold_) == float(mcp_n.threshold_)


def test_diagonal_radius_matches_chi_square() -> None:
    """Identity covariance: radius^2 sits at the finite-sample chi2(2) quantile."""
    import scipy.stats as stats

    torch.manual_seed(2)
    n, d = 4000, 2
    y = torch.randn(n, d)
    pred = _diagonal(torch.zeros(n, d), torch.ones(n, d))
    mcp = MultivariateScoreConformal(0.1).fit(pred, y, weights=torch.ones(n))
    r = float(mcp.threshold_)
    k = min(math.ceil((n + 1) * 0.9), n)
    expected = float(stats.chi2.ppf((k - 1) / (n - 1), df=2))
    assert abs(r - expected) < 0.25, (r, expected)


def test_nll_score_is_affine_in_mahalanobis() -> None:
    """NLL = 0.5*(d log 2pi + logdet) + 0.5*maha, hence r_nll = c + r_maha/2."""
    torch.manual_seed(3)
    d = 2
    cov = torch.tensor([[1.0, 0.5], [0.5, 1.0]])
    n = 800
    pred = MultivariateNormal(torch.zeros(n, d), covariance_matrix=cov.expand(n, d, d))
    y = pred.sample()
    r_maha = float(MultivariateScoreConformal(0.1).fit(pred, y).threshold_)
    r_nll = float(MultivariateScoreConformal(0.1, score_fn="nll").fit(pred, y).threshold_)
    const = 0.5 * (d * math.log(2.0 * math.pi) + float(torch.logdet(cov)))
    assert abs(r_nll - (const + 0.5 * r_maha)) < 1e-4


def test_covariance_shape_flexibility_and_errors() -> None:
    torch.manual_seed(4)
    n, d = 60, 2
    mu = torch.zeros(n, d)
    y = torch.randn(n, d)
    a = torch.randn(n, d, d)
    spd_batch = a @ a.transpose(-1, -2) + 0.5 * torch.eye(d, dtype=a.dtype)
    # a shared covariance, a per-row one, and diagonal variances
    for pred in (
        MultivariateNormal(mu, torch.eye(d, dtype=mu.dtype)),
        MultivariateNormal(mu, spd_batch),
        _diagonal(mu, torch.ones(n, d)),
    ):
        out = MultivariateScoreConformal(0.1).fit(pred, y)(pred)
        assert contains(out, y).dtype == torch.bool
    with pytest.raises(RuntimeError, match="fit"):
        MultivariateScoreConformal(0.1)(_diagonal(mu, torch.ones(n, d)))
    with pytest.raises(ValueError):
        MultivariateScoreConformal(0.1, score_fn="bogus")
    with pytest.raises(ValueError, match="event shape"):
        MultivariateScoreConformal(0.1).fit(Normal(mu, 1.0), y)  # d univariate targets
