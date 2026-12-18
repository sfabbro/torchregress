"""Tests for the WALDO Wald-statistic confidence regions."""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import (
    Categorical,
    Independent,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
)

import torchregress.inference.waldo as waldo_mod
from torchregress.calibration import VarianceTemperatureScaler
from torchregress.distributions import Empirical, contains, interval, tree_map
from torchregress.inference import (
    CriticalValueRegressor,
    WaldoConformal,
    WaldoCriticalValueRegressor,
    waldo_statistic,
)


def _gaussian_rows(n: int, d: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Means, full covariances and targets drawn from them (float64)."""
    g = torch.Generator().manual_seed(seed)
    a = 0.3 * torch.randn(n, d, d, generator=g, dtype=torch.float64)
    cov = a @ a.transpose(-1, -2) + 0.5 * torch.eye(d, dtype=torch.float64)
    mean = torch.randn(n, d, generator=g, dtype=torch.float64)
    noise = torch.randn(n, d, 1, generator=g, dtype=torch.float64)
    y = mean + (torch.linalg.cholesky(cov) @ noise).squeeze(-1)
    return mean, cov, y


def _heteroscedastic(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scalar rows whose errors grow with the target, so C(y) is not constant."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(n, generator=g, dtype=torch.float64)
    std = 0.3 + 0.5 * torch.rand(n, generator=g, dtype=torch.float64)
    y = mean + std * (1.0 + 0.5 * mean.abs()) * torch.randn(n, generator=g, dtype=torch.float64)
    return mean, std, y


def test_waldo_statistic_shapes() -> None:
    mean = torch.zeros(4, 2)
    target = torch.ones(4, 2)
    var = torch.ones(4, 2)
    assert torch.allclose(waldo_statistic(mean, target, var), torch.full((4,), 2.0))
    cov = torch.eye(2, dtype=mean.dtype, device=mean.device).expand(4, 2, 2)
    assert torch.allclose(
        waldo_statistic(mean, target, cov, covariance_type="full"), torch.full((4,), 2.0)
    )
    assert torch.allclose(waldo_statistic(mean, target), torch.full((4,), 2.0))


def test_waldo_scalar_coverage_and_exact_interval() -> None:
    torch.manual_seed(0)
    mean, std = torch.randn(800), torch.full((800,), 0.5)
    cp = WaldoConformal(alpha=0.1).fit(Normal(mean, std), mean + std * torch.randn(800))
    assert cp.threshold is not None and cp.threshold is cp.q_hat
    test_mean = torch.randn(500)
    test_target = test_mean + 0.5 * torch.randn(500)
    calibrated = cp(Normal(test_mean, 0.5))
    assert 0.82 < float(contains(calibrated, test_target).double().mean()) < 0.98
    # A constant critical value gives an interval of the ellipsoid in closed form.
    lo, hi = interval(calibrated)
    assert lo.shape == hi.shape == (500,)
    half = (cp.q_hat * 0.25).sqrt()
    torch.testing.assert_close(lo, test_mean - half)
    torch.testing.assert_close(hi, test_mean + half)


def test_waldo_threshold_is_finite_sample_order_statistic() -> None:
    """q_hat is the ceil((n+1)(1-alpha))-th smallest score, not an interpolated quantile."""
    torch.manual_seed(1)
    n, d, alpha = 50, 2, 0.1
    mean = torch.zeros(n, d, dtype=torch.float64)
    target = torch.randn(n, d, dtype=torch.float64)
    var = torch.ones(n, d, dtype=torch.float64)
    cp = WaldoConformal(alpha=alpha).fit(Independent(Normal(mean, var.sqrt()), 1), target)
    scores = waldo_statistic(mean, target, var)
    k = math.ceil((n + 1) * (1 - alpha))
    assert cp.q_hat is not None
    assert torch.equal(cp.q_hat, torch.sort(scores).values[k - 1])
    assert cp.q_hat > torch.quantile(scores, 1 - alpha)


def test_waldo_interval_with_a_critical_value_matches_a_dense_grid() -> None:
    mean, std, y = _heteroscedastic(2000, seed=3)
    reg = WaldoCriticalValueRegressor(alpha=0.1, n_bins=6, min_samples_per_bin=10)
    cp = WaldoConformal(alpha=0.1, critical_value_regressor=reg).fit(Normal(mean, std), y)
    test_mean = torch.linspace(-2.0, 2.0, 7, dtype=torch.float64)
    calibrated = cp(Normal(test_mean, 0.5))
    lo, hi = interval(calibrated)
    grid = torch.linspace(-10.0, 10.0, 200_001, dtype=torch.float64)  # step 1e-4
    inside = contains(calibrated, grid[:, None].expand(-1, 7))
    assert inside.shape == (200_001, 7)
    ref_lo = torch.stack([grid[inside[:, j]].min() for j in range(7)])
    ref_hi = torch.stack([grid[inside[:, j]].max() for j in range(7)])
    torch.testing.assert_close(lo, ref_lo, rtol=0.0, atol=2e-4)
    torch.testing.assert_close(hi, ref_hi, rtol=0.0, atol=2e-4)
    # C(y) varies, so the intervals are not those of the constant threshold.
    widths = hi - lo
    assert float(widths.max() - widths.min()) > 0.1
    assert bool(contains(calibrated, test_mean).all())  # tau = 0 at the mean


def test_waldo_multi_target_regions() -> None:
    mean, cov, y = _gaussian_rows(600, 3, seed=4)
    pred = MultivariateNormal(mean, cov)
    cp = WaldoConformal(alpha=0.1).fit(tree_map(lambda t: t[:300], pred), y[:300])
    calibrated = cp(tree_map(lambda t: t[300:], pred))
    assert 0.82 < float(contains(calibrated, y[300:]).double().mean()) < 0.98
    lo, hi = interval(calibrated)  # the bounding boxes of the ellipsoids
    assert lo.shape == hi.shape == (300, 3)
    half = (cp.q_hat * cov[300:].diagonal(0, -2, -1)).sqrt()
    torch.testing.assert_close(hi - lo, 2 * half, rtol=1e-6, atol=1e-6)
    # A region on a grid of candidates: one answer per candidate and row.
    grid = torch.randn(20, 3, dtype=torch.float64)
    region = contains(calibrated, grid[:, None, :].expand(-1, 300, -1))
    assert region.shape == (20, 300) and region.dtype == torch.bool
    # Rows selected by tree_map keep their regions.
    sub = tree_map(lambda t: t[:5], calibrated)
    torch.testing.assert_close(interval(sub)[0], lo[:5])
    # A target-dependent critical value: membership, but no box for vector targets.
    reg = WaldoCriticalValueRegressor(alpha=0.1, n_bins=5)
    binned = WaldoConformal(alpha=0.1, critical_value_regressor=reg).fit(pred, y)
    assert contains(binned(pred), y).shape == (600,)
    with pytest.raises(TypeError, match="contains"):
        interval(binned(pred))


def test_waldo_from_draws_matches_their_moments() -> None:
    mean, cov, y = _gaussian_rows(400, 2, seed=5)
    draws = MultivariateNormal(mean, cov).sample((64,))  # [S, n, d]
    cp = WaldoConformal(alpha=0.1).fit(Empirical(draws, event_dims=1), y)
    centred = draws - draws.mean(0)
    sample_cov = torch.einsum("sni,snj->nij", centred, centred) / 63
    ref = WaldoConformal(alpha=0.1).fit(MultivariateNormal(draws.mean(0), sample_cov), y)
    torch.testing.assert_close(cp.q_hat, ref.q_hat)
    # Diagonal moments use the variance of each target alone.
    diag = WaldoConformal(alpha=0.1, covariance_type="diagonal").fit(
        Empirical(draws, event_dims=1), y
    )
    ref_diag = WaldoConformal(alpha=0.1).fit(
        Independent(Normal(draws.mean(0), draws.var(0).sqrt()), 1), y
    )
    torch.testing.assert_close(diag.q_hat, ref_diag.q_hat)


def test_waldo_draw_moments_in_row_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    mean, cov, y = _gaussian_rows(103, 2, seed=6)
    pred = Empirical(MultivariateNormal(mean, cov).sample((16,)), event_dims=1)
    whole = contains(WaldoConformal(alpha=0.2).fit(pred, y)(pred), y)
    monkeypatch.setattr(waldo_mod, "_SAMPLE_BUDGET", 16 * 7)  # 7 rows per chunk
    chunked = WaldoConformal(alpha=0.2).fit(pred, y)
    torch.testing.assert_close(contains(chunked(pred), y), whole)


def test_waldo_samples_distributions_without_moments() -> None:
    mean, _, y = _gaussian_rows(500, 2, seed=7)
    components = Independent(Normal(torch.stack([mean, mean + 0.5], 1), 0.5), 1)
    mix = MixtureSameFamily(
        Categorical(logits=torch.zeros(500, 2, dtype=torch.float64)), components
    )
    torch.manual_seed(0)
    cp = WaldoConformal(alpha=0.1, n_samples=128).fit(mix, y)
    assert cp.q_hat is not None and bool(torch.isfinite(cp.q_hat))
    assert contains(cp(mix), y).shape == (500,)


def test_waldo_conformal_with_regressor_coverage() -> None:
    torch.manual_seed(0)
    n = 600
    target = torch.randn(n) * 1.5
    std = (0.4 + 0.2 * target.abs()).clamp_min(0.05).sqrt()
    reg = WaldoCriticalValueRegressor(alpha=0.1, n_bins=6, min_samples_per_bin=10)
    cp = WaldoConformal(alpha=0.1, critical_value_regressor=reg)
    cp.fit(Normal(torch.zeros(300), std[:300]), target[:300])
    inside = contains(cp(Normal(torch.zeros(300), std[300:])), target[300:])
    assert inside.shape == (300,)
    assert 0.75 <= inside.float().mean().item() <= 1.0
    assert cp.critical_value(target[:5]).shape == (5,)
    torch.testing.assert_close(
        cp.critical_value(target[:5]), reg.predict_critical(target[:5, None])
    )


def test_waldo_critical_value_regressor_fit_predict() -> None:
    torch.manual_seed(0)
    features = torch.linspace(-2, 2, 300).reshape(-1, 1)
    # Heteroscedastic score: critical value grows with |target|.
    scores = 1.0 + 0.5 * features[:, 0] + 0.1 * torch.randn(300)
    reg = WaldoCriticalValueRegressor(alpha=0.1, n_bins=8, min_samples_per_bin=5)
    reg.fit(features, scores)
    pred = reg.predict_critical(features)
    assert pred.shape == (300,)
    assert torch.isfinite(pred).all()
    # Local quantiles should track the heteroscedastic trend.
    assert pred[-10:].mean() > pred[:10].mean()


def test_waldo_tiny_bins_give_inf_not_nan_with_a_warning() -> None:
    """Bins too small for alpha give +inf thresholds; interpolation must not give nan."""
    torch.manual_seed(2)
    target = torch.randn(40, 1, dtype=torch.float64)
    scores = target[:, 0].square()
    reg = WaldoCriticalValueRegressor(alpha=0.01, n_bins=4, min_samples_per_bin=5)
    with pytest.warns(UserWarning, match="too few rows"):
        reg.fit(target, scores)  # ~10 points per bin < 1/alpha
    crit = reg.predict_critical(torch.linspace(-2, 2, 9, dtype=torch.float64).reshape(-1, 1))
    assert not torch.isnan(crit).any()
    assert torch.isinf(crit).all()


def test_waldo_takes_the_lf2i_regressor() -> None:
    mean, std, y = _heteroscedastic(1500, seed=8)
    reg = CriticalValueRegressor(0.1, method="knn")
    cp = WaldoConformal(alpha=0.1, critical_value_regressor=reg).fit(Normal(mean, std), y)
    torch.testing.assert_close(cp.critical_value(y[:5]), reg.predict(y[:5, None]))
    lo, hi = interval(cp(Normal(mean[:4], std[:4])))
    assert bool((lo < hi).all())


def test_waldo_errors() -> None:
    pred = Normal(torch.zeros(10), 1.0)
    with pytest.raises(ValueError, match="too few"):
        WaldoConformal(alpha=0.05).fit(pred, torch.randn(10))
    with pytest.raises(RuntimeError, match="fit"):
        WaldoConformal()(pred)
    with pytest.raises(ValueError, match="same level"):
        WaldoConformal(alpha=0.1, critical_value_regressor=WaldoCriticalValueRegressor(alpha=0.2))
    with pytest.raises(ValueError, match="not both"):
        WaldoConformal(critical_value_fn=lambda t: t[:, 0], critical_value_regressor=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Independent"):
        WaldoConformal().fit(Normal(torch.zeros(30, 2), 1.0), torch.zeros(30, 2))
    with pytest.raises(TypeError, match="distributions"):
        WaldoConformal().fit(torch.zeros(30), torch.zeros(30))  # type: ignore[arg-type]
    # Fewer draws than targets: a singular sample covariance.
    draws = torch.randn(2, 30, 3)
    with pytest.raises(ValueError, match="positive definite"):
        WaldoConformal(alpha=0.2).fit(Empirical(draws, event_dims=1), torch.zeros(30, 3))


def test_waldo_refuses_rows_used_upstream() -> None:
    torch.manual_seed(0)
    mean, y = torch.randn(200), torch.randn(200)
    vts = VarianceTemperatureScaler().fit(Normal(mean, 1.0), y)
    with pytest.raises(ValueError, match="already used"):
        WaldoConformal().fit(vts(Normal(mean, 1.0)), y)
