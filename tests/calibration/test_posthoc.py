"""Deep unit tests for torchregress.calibration.posthoc calibrators.

Extends the basic happy-path coverage in test_constraints_calibration.py with
edge cases, error paths, and internal-algorithm invariants (PAVA, temperature
optimisation, PIT mapping).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from sklearn.isotonic import IsotonicRegression
from torch.distributions import Independent, Laplace, Normal, Poisson, StudentT

from torchregress.calibration.posthoc import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.distributions import interval, tree_map


def _n(mean, var):
    """The Gaussian predictive with this mean and variance."""
    return Normal(mean, torch.as_tensor(var).sqrt(), validate_args=False)


def _var(scaler, var, mean=None):
    """Calibrated variance of a Gaussian prediction."""
    mean = torch.zeros_like(var) if mean is None else mean
    return scaler(_n(mean, var)).variance


# ── VarianceTemperatureScaler ────────────────────────────────────────


def test_vts_fit_call_basic():
    torch.manual_seed(1)
    mean = torch.randn(200)
    target = mean + 0.3 * torch.randn(200)
    var = torch.full_like(mean, 0.04)

    scaler = VarianceTemperatureScaler(temperature=2.0)
    scaler.fit(_n(mean, var), target, max_iter=100)
    var_scaled = _var(scaler, var)
    assert var_scaled.shape == var.shape
    assert torch.all(var_scaled > 0)
    # Temperature should have moved from initial 2.0
    assert scaler.temperature != pytest.approx(2.0)


def test_vts_call_without_fit_uses_default():
    """Calling before fit() uses the default temperature (1.0)."""
    scaler = VarianceTemperatureScaler()
    var = torch.full((10,), 0.01)
    var_scaled = _var(scaler, var)
    assert torch.all(var_scaled > 0)
    # With temperature=1.0 and eps=1e-8, var_scaled ≈ var
    torch.testing.assert_close(var_scaled, var.clamp_min(1e-8))


def test_vts_takes_distributions_and_shaped_targets():
    scaler = VarianceTemperatureScaler()
    with pytest.raises(ValueError, match="y has shape"):
        scaler.fit(_n(torch.randn(10), torch.ones(10)), torch.randn(15))
    with pytest.raises(TypeError, match="Distribution"):
        scaler.fit(torch.randn(10), torch.randn(10))
    with pytest.raises(TypeError, match="Distribution"):
        scaler(torch.randn(10))


def test_vts_keeps_the_family_and_rescales_about_the_mean():
    torch.manual_seed(0)
    loc, y = torch.randn(4000), torch.randn(4000)
    scaler = VarianceTemperatureScaler().fit(Normal(loc, 0.5), loc + 2.0 * y)
    t = scaler.temperature
    out = scaler(Laplace(loc, torch.full_like(loc, 0.5)))
    assert type(out) is Laplace
    torch.testing.assert_close(out.loc, loc)
    torch.testing.assert_close(out.scale, torch.full_like(loc, 0.5 * math.sqrt(t)))
    st = scaler(StudentT(torch.full_like(loc, 5.0), loc, torch.ones_like(loc)))
    assert type(st) is StudentT and torch.equal(st.df, torch.full_like(loc, 5.0))
    # Independent components are rescaled one by one
    ind = scaler(Independent(Normal(loc.reshape(-1, 2), torch.ones(2000, 2)), 1))
    assert type(ind) is Independent and ind.event_shape == (2,)
    torch.testing.assert_close(ind.variance, torch.full((2000, 2), t))
    # a skewed family is rescaled about its mean, not its location
    from torchregress.distributions import SkewNormal

    skew = SkewNormal(torch.zeros(3), torch.ones(3), torch.full((3,), 4.0))
    out = scaler(skew)
    torch.testing.assert_close(out.mean, skew.mean)
    torch.testing.assert_close(out.variance, t * skew.variance)


def test_vts_fit_with_large_noise_produces_finite_temperature():
    """Large noise + tiny variance → optimizer drives temperature high."""
    torch.manual_seed(0)
    mean = torch.randn(500)
    target = mean + 5.0 * torch.randn(500)  # large noise
    var = torch.full_like(mean, 1e-6)  # tiny variance

    scaler = VarianceTemperatureScaler()
    scaler.fit(_n(mean, var), target, max_iter=500, lr=0.1)
    assert scaler.temperature > 0.0
    assert math.isfinite(scaler.temperature)


def test_vts_fit_reduces_nll():
    """After fitting, NLL with scaled variance should be ≤ NLL with raw variance."""
    torch.manual_seed(2)
    mean = torch.randn(200)
    target = mean + 0.5 * torch.randn(200)
    var = torch.full_like(mean, 0.001)  # overly confident

    scaler = VarianceTemperatureScaler(eps=1e-8)
    scaler.fit(_n(mean, var), target, max_iter=200)

    def nll(v):
        vc = v.clamp_min(1e-8)
        return 0.5 * (torch.log(vc) + ((target - mean) ** 2) / vc + math.log(2 * math.pi))

    raw_nll = nll(var).mean().item()
    scaled_nll = nll(_var(scaler, var)).mean().item()
    assert scaled_nll < raw_nll - 0.001  # strict NLL improvement


def test_vts_refit_updates_temperature():
    scaler = VarianceTemperatureScaler(temperature=3.0)
    t_before = scaler.temperature

    mean = torch.randn(100)
    target = mean + 0.1 * torch.randn(100)
    scaler.fit(_n(mean, torch.ones_like(mean)), target, max_iter=50)
    assert scaler.temperature != pytest.approx(t_before)


def _contaminated(n=20000, t_true=4.0, p_in=0.8, seed=0):
    """Inliers with variance t_true * pred_var; the rest uniform over +-40."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(n, generator=g, dtype=torch.float64)
    var = torch.exp(torch.randn(n, generator=g, dtype=torch.float64) * 0.5)
    inl = torch.rand(n, generator=g, dtype=torch.float64) < p_in
    y = mean + torch.where(
        inl,
        (t_true * var).sqrt() * torch.randn(n, generator=g, dtype=torch.float64),
        80.0 * torch.rand(n, generator=g, dtype=torch.float64) - 40.0,
    )
    return mean, var, y


def test_vts_inlier_prob_recovers_temperature_under_contamination():
    mean, var, y = _contaminated()
    plain = VarianceTemperatureScaler().fit(_n(mean, var), y)
    mix = VarianceTemperatureScaler().fit(_n(mean, var), y, inlier_prob=torch.full_like(y, 0.8))
    assert plain.temperature > 20.0  # the outliers set the plain scale
    assert mix.temperature == pytest.approx(4.0, rel=0.05)
    # the known outlier density gives the same answer
    known = VarianceTemperatureScaler().fit(
        _n(mean, var), y, inlier_prob=torch.full_like(y, 0.8), outlier_density=1.0 / 80.0
    )
    assert known.temperature == pytest.approx(4.0, rel=0.05)


def test_vts_inlier_prob_one_matches_the_closed_form():
    mean, var, y = _contaminated(p_in=1.0)
    plain = VarianceTemperatureScaler().fit(_n(mean, var), y)
    mix = VarianceTemperatureScaler().fit(_n(mean, var), y, inlier_prob=torch.ones_like(y))
    assert mix.temperature == pytest.approx(plain.temperature, rel=1e-6)


def test_vts_inlier_prob_with_floor_uses_the_mixture_likelihood():
    g = torch.Generator().manual_seed(1)
    n = 20000
    mean = torch.zeros(n, dtype=torch.float64)
    var = torch.exp(torch.randn(n, generator=g, dtype=torch.float64))
    inl = torch.rand(n, generator=g, dtype=torch.float64) < 0.7
    sd = (2.0 * var + 0.5).sqrt()
    y = torch.where(
        inl,
        sd * torch.randn(n, generator=g, dtype=torch.float64),
        60.0 * torch.rand(n, generator=g, dtype=torch.float64) - 30.0,
    )
    s = VarianceTemperatureScaler().fit(
        _n(mean, var), y, fit_floor=True, inlier_prob=torch.full_like(y, 0.7), max_iter=2000
    )
    assert s.temperature == pytest.approx(2.0, rel=0.1)
    assert s.variance_floor == pytest.approx(0.5, rel=0.25)


def test_vts_inlier_prob_validation():
    mean, var, y = _contaminated(n=100)
    with pytest.raises(ValueError, match="share shape"):
        VarianceTemperatureScaler().fit(_n(mean, var), y, inlier_prob=torch.ones(3))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        VarianceTemperatureScaler().fit(_n(mean, var), y, inlier_prob=torch.full_like(y, 1.5))
    with pytest.raises(ValueError, match="needs inlier_prob"):
        VarianceTemperatureScaler().fit(_n(mean, var), y, outlier_density=0.1)
    with pytest.raises(ValueError, match="positive"):
        VarianceTemperatureScaler().fit(
            _n(mean, var), y, inlier_prob=torch.ones_like(y), outlier_density=0.0
        )


def _power_t(n=40000, df=None, seed=2):
    """True variance 2 * v ** 0.7 (power c = -0.3 about v0 = 1), Gaussian or t noise."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.zeros(n, dtype=torch.float64)
    var = torch.exp(2.0 * torch.randn(n, generator=g, dtype=torch.float64))
    scale = (2.0 * var**0.7).sqrt()
    if df is None:
        eps = torch.randn(n, generator=g, dtype=torch.float64)
    else:
        eps = torch.distributions.StudentT(df).sample((n,)).double()
    return mean, var, scale * eps, scale**2


def test_vts_fit_power_recovers_the_exponent():
    torch.manual_seed(0)
    mean, var, y, true_var = _power_t()
    s = VarianceTemperatureScaler().fit(_n(mean, var), y, fit_power=True)
    assert s.power == pytest.approx(-0.3, abs=0.02)
    ratio = _var(s, var) / true_var
    assert float(ratio.median()) == pytest.approx(1.0, rel=0.05)
    assert float(ratio.max() / ratio.min()) < 1.3  # the exponent, not one scale
    plain = VarianceTemperatureScaler().fit(_n(mean, var), y)
    plain_ratio = _var(plain, var) / true_var
    assert float(plain_ratio.max() / plain_ratio.min()) > 5


def test_vts_student_t_tails_match_both_levels():
    torch.manual_seed(0)
    mean, var, y, true_var = _power_t(df=4.0)
    t = VarianceTemperatureScaler().fit(_n(mean, var), y, fit_power=True, tails="student_t")
    assert t.df == pytest.approx(4.0, rel=0.2)
    assert t.power == pytest.approx(-0.3, abs=0.03)
    g = VarianceTemperatureScaler().fit(_n(mean, var), y, fit_power=True)
    calibrated = t(_n(mean, var))
    assert type(calibrated) is StudentT
    for level in (0.6826894921370859, 0.95):
        lo, hi = interval(calibrated, alpha=1.0 - level)
        assert float(((y > lo) & (y < hi)).double().mean()) == pytest.approx(level, abs=0.01)
    # the Gaussian fit matches the variance, so its 68 % interval is far too wide
    lo, hi = interval(g(_n(mean, var)), alpha=1.0 - 0.6826894921370859)
    assert float(((y > lo) & (y < hi)).double().mean()) > 0.74


def test_vts_power_and_t_with_inlier_prob():
    torch.manual_seed(0)
    mean, var, y, _ = _power_t(df=4.0, seed=3)
    g = torch.Generator().manual_seed(4)
    out = torch.rand(y.shape, generator=g, dtype=torch.float64) < 0.25
    y = torch.where(out, 200.0 * torch.rand(y.shape, generator=g, dtype=torch.float64) - 100.0, y)
    s = VarianceTemperatureScaler().fit(
        _n(mean, var), y, fit_power=True, tails="student_t", inlier_prob=torch.full_like(y, 0.75)
    )
    assert s.df == pytest.approx(4.0, rel=0.25)
    assert s.power == pytest.approx(-0.3, abs=0.04)


def test_vts_defaults_stay_gaussian_and_refit_resets():
    mean, var, y, _ = _power_t(n=2000)
    s = VarianceTemperatureScaler().fit(_n(mean, var), y, fit_power=True, tails="student_t")
    assert s.power != 0.0 and math.isfinite(s.df)
    s.fit(_n(mean, var), y)
    assert s.power == 0.0 and math.isinf(s.df)
    out = s(_n(mean, var))
    assert type(out) is Normal
    lo, hi = interval(out, alpha=1.0 - 0.6826894921370859)
    torch.testing.assert_close(hi - mean, _var(s, var).sqrt())
    torch.testing.assert_close(mean - lo, _var(s, var).sqrt())


def test_vts_power_and_tails_validation():
    mean, var, y, _ = _power_t(n=100)
    with pytest.raises(ValueError, match="tails"):
        VarianceTemperatureScaler().fit(_n(mean, var), y, tails="cauchy")


# ── IsotonicMeanCalibrator (PAVA) ────────────────────────────────────


class TestPAVA:
    """Pool Adjacent Violators Algorithm edge cases."""

    def test_empty_input(self):
        x, y = IsotonicMeanCalibrator._pava(
            np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        )
        assert x.size == 0
        assert y.size == 0

    def test_single_element(self):
        x = np.array([3.0])
        y = np.array([7.0])
        rx, ry = IsotonicMeanCalibrator._pava(x, y)
        assert rx == pytest.approx(np.array([3.0]))
        assert ry == pytest.approx(np.array([7.0]))

    def test_already_monotonic(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 2.0, 3.0])
        rx, ry = IsotonicMeanCalibrator._pava(x, y)
        assert rx == pytest.approx(np.array([0.0, 1.0, 2.0, 3.0]))
        assert ry == pytest.approx(np.array([0.0, 1.0, 2.0, 3.0]))

    def test_reverse_sorted(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([3.0, 2.0, 1.0, 0.0])
        rx, ry = IsotonicMeanCalibrator._pava(x, y)
        # All violations → everything merges into one block, stored by its
        # first and last x (sklearn X_thresholds_), both at mean([3,2,1,0]) = 1.5
        assert rx == pytest.approx(np.array([0.0, 3.0]))
        assert ry == pytest.approx(np.array([1.5, 1.5]))

    def test_partial_violations(self):
        """Only some blocks violate monotonic order."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.0, 2.0, 0.5, 3.0, 4.0])  # 0.5 < 2.0 at index 2 is a violation
        rx, ry = IsotonicMeanCalibrator._pava(x, y)
        # Block [1.0, 2.0] with means [2.0, 0.5] merge → mean = 1.25; the block
        # keeps both end points, so the thresholds are all of x here.
        assert np.all(np.diff(ry) >= -1e-10)  # monotonic
        assert rx == pytest.approx(x)
        assert ry == pytest.approx(np.array([0.0, 1.25, 1.25, 3.0, 4.0]))

    def test_preserves_monotonicity_invariant(self):
        rng = np.random.RandomState(42)
        for _ in range(10):
            x = rng.randn(30)
            y = rng.randn(30)
            rx, ry = IsotonicMeanCalibrator._pava(x, y)
            assert np.all(np.diff(ry) >= -1e-12)


class TestIsotonicMeanCalibrator:
    """Fit / call / validation tests."""

    def test_fit_call_basic(self):
        cal = IsotonicMeanCalibrator()
        pred = torch.linspace(-3, 3, 100)
        target = pred + 0.2 * torch.randn(100)
        cal.fit(pred, target)
        out = cal(pred)
        assert out.shape == pred.shape

    def test_call_before_fit_raises(self):
        cal = IsotonicMeanCalibrator()
        with pytest.raises(ValueError, match="fitted before use"):
            cal(torch.randn(10))

    def test_fit_shape_mismatch_raises(self):
        cal = IsotonicMeanCalibrator()
        with pytest.raises(ValueError, match="y has shape"):
            cal.fit(torch.randn(10), torch.randn(15))

    def test_call_preserves_shape(self):
        cal = IsotonicMeanCalibrator().fit(torch.randn(50), torch.randn(50))
        for shape in [(10,), (10, 1), (3, 4)]:
            out = cal(torch.randn(shape))
            assert out.shape == shape

    def test_distributions_are_shifted_to_the_calibrated_mean(self):
        torch.manual_seed(0)
        pred = torch.rand(400)
        y = pred**2 + 0.05 * torch.randn(400)
        point = IsotonicMeanCalibrator().fit(pred, y)
        dist = IsotonicMeanCalibrator().fit(Normal(pred, 0.3), y)
        torch.testing.assert_close(dist._x, point._x)  # the fit uses the mean
        test = torch.rand(5)
        out = dist(Normal(test, torch.full((5,), 0.3)))
        assert type(out) is Normal
        torch.testing.assert_close(out.loc, point(test))
        torch.testing.assert_close(out.scale, torch.full((5,), 0.3))
        skew = dist(Laplace(test, 1.0))
        assert type(skew) is Laplace
        torch.testing.assert_close(skew.mean, point(test))

    def test_out_of_bounds_clip(self):
        cal = IsotonicMeanCalibrator(out_of_bounds="clip")
        x = torch.tensor([0.0, 1.0, 2.0])
        y = torch.tensor([0.0, 2.0, 4.0])
        cal.fit(x, y)
        # Extrapolation clipped to nearest endpoint
        out = cal(torch.tensor([-1.0, 3.0]))
        # -1.0 → clipped to y at x=0 → 0.0
        # 3.0 → clipped to y at x=2 → 4.0
        torch.testing.assert_close(out, torch.tensor([0.0, 4.0]))

    def test_out_of_bounds_noclip_extrapolates(self):
        """With out_of_bounds='linear', extrapolation is unclipped."""
        cal = IsotonicMeanCalibrator(out_of_bounds="linear")
        x = torch.tensor([0.0, 1.0, 2.0])
        y = torch.tensor([0.0, 2.0, 4.0])
        cal.fit(x, y)
        out = cal(torch.tensor([-1.0, 3.0]))
        # Linear extrapolation: slope = 2.0
        # -1.0 → 0.0 + 2.0 * (-1.0) = -2.0
        # 3.0 → 2.0 + 2.0 * (3.0 - 1.0) = 6.0
        torch.testing.assert_close(out, torch.tensor([-2.0, 6.0]))


# ── PITCalibrator ────────────────────────────────────────────────────


def _overconfident(n: int, seed: int, scale: float = 2.0):
    """Model N(mu, 1) for targets N(mu, scale**2)."""
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(n, generator=g, dtype=torch.float64)
    y = mu + scale * torch.randn(n, generator=g, dtype=torch.float64)
    return Normal(mu, torch.ones_like(mu)), y


class TestPITCalibrator:
    """Recalibrated distributions: CDF R(F(y)), coverage, shapes and errors."""

    def test_recalibrated_pit_is_uniform_on_held_out_rows(self):
        model, y = _overconfident(4000, 0)
        cal = PITCalibrator().fit(model, y)
        test, yt = _overconfident(20000, 1)
        out = cal(test)
        assert out.batch_shape == test.batch_shape
        u = out.cdf(yt)
        for level in (0.1, 0.25, 0.5, 0.75, 0.9):
            assert float((u <= level).double().mean()) == pytest.approx(level, abs=0.015)
        lo, hi = interval(out, alpha=0.1)
        assert float(((yt >= lo) & (yt <= hi)).double().mean()) == pytest.approx(0.9, abs=0.01)
        # the true predictive is N(mu, 4): moments of the recalibrated one come close
        torch.testing.assert_close(out.mean, test.mean, atol=0.1, rtol=0)
        assert float(out.variance.mean()) == pytest.approx(4.0, rel=0.08)

    def test_cdf_icdf_and_density_agree(self):
        model, y = _overconfident(3000, 2)
        out = PITCalibrator().fit(model, y)(Normal(torch.zeros(3, dtype=torch.float64), 1.0))
        q = torch.tensor([0.01, 0.3, 0.5, 0.97], dtype=torch.float64)[:, None].expand(4, 3)
        torch.testing.assert_close(out.cdf(out.icdf(q)), q, atol=1e-6, rtol=0)
        grid = torch.linspace(-15.0, 15.0, 30001, dtype=torch.float64)[:, None].expand(-1, 3)
        dens = out.log_prob(grid).exp()
        mass = torch.trapezoid(dens, grid, dim=0)
        torch.testing.assert_close(mass, torch.ones(3, dtype=torch.float64), atol=2e-3, rtol=0)
        assert float(out.cdf(torch.full((3,), -50.0, dtype=torch.float64)).max()) == 0.0
        assert float(out.cdf(torch.full((3,), 50.0, dtype=torch.float64)).min()) == 1.0
        draws = out.sample((5000,))
        assert draws.shape == (5000, 3)
        assert float(draws.std()) == pytest.approx(2.0, rel=0.1)

    def test_maps_are_monotone_and_shared_by_rows(self):
        torch.manual_seed(0)
        cal = PITCalibrator().fit(Normal(torch.zeros(500), 1.0), torch.randn(500) * 0.5)
        out = cal(Normal(torch.zeros(1), 1.0))
        y = torch.linspace(-4, 4, 200)[:, None]
        cdf = out.cdf(y)
        assert torch.all(cdf[1:] - cdf[:-1] >= 0)
        # overly wide model: the recalibrated 68 % interval is narrower
        lo, hi = interval(out, alpha=0.3173)
        assert float(hi - lo) < 1.4

    def test_independent_components_share_one_map(self):
        model, y = _overconfident(4000, 3)
        joint = Independent(Normal(model.loc.reshape(-1, 2), 1.0), 1)
        cal = PITCalibrator().fit(joint, y.reshape(-1, 2))
        out = cal(joint)
        assert type(out) is Independent and out.event_shape == (2,)
        u = out.base_dist.cdf(y.reshape(-1, 2))
        assert float((u <= 0.25).double().mean()) == pytest.approx(0.25, abs=0.03)

    def test_rows_survive_tree_map(self):
        model, y = _overconfident(1000, 4)
        out = PITCalibrator().fit(model, y)(model)
        part = tree_map(lambda t: t[:10], out)
        torch.testing.assert_close(part.cdf(y[:10]), out.cdf(y)[:10])
        assert part.maps == out.maps

    def test_errors(self):
        cal = PITCalibrator()
        with pytest.raises(ValueError, match="fitted before use"):
            cal(Normal(0.0, 1.0))
        with pytest.raises(TypeError, match="discrete"):
            cal.fit(Poisson(torch.ones(10)), torch.ones(10))
        with pytest.raises(TypeError, match="marginal"):
            mvn = torch.distributions.MultivariateNormal(
                torch.zeros(5, 2), torch.eye(2, dtype=torch.float32)
            )
            cal.fit(mvn, torch.zeros(5, 2))
        with pytest.raises(ValueError, match="y has shape"):
            cal.fit(Normal(torch.zeros(10), 1.0), torch.zeros(9))
        with pytest.raises(TypeError, match="Distribution"):
            cal.fit(torch.rand(10), torch.rand(10))


# ── VarianceTemperatureScaler: floor, noisy targets, clipping ────────


def _floored_problem(n: int = 4000, seed: int = 0):
    """Reported variances too small by T=4 *and* missing a floor, noisy targets."""
    g = torch.Generator().manual_seed(seed)
    reported = torch.exp(torch.empty(n).uniform_(-3.0, 1.0, generator=g))  # var
    true_var = 4.0 * reported + 0.5
    target_var = torch.full((n,), 0.25)
    mean = torch.randn(n, generator=g)
    truth = mean + torch.sqrt(true_var) * torch.randn(n, generator=g)
    target = truth + torch.sqrt(target_var) * torch.randn(n, generator=g)
    return mean, reported, target, target_var


def test_vts_fits_temperature_and_floor_with_noisy_targets():
    mean, var, target, target_var = _floored_problem()
    scaler = VarianceTemperatureScaler().fit(
        _n(mean, var), target, target_var=target_var, fit_floor=True, max_iter=600
    )
    assert scaler.temperature == pytest.approx(4.0, rel=0.2)
    assert scaler.variance_floor == pytest.approx(0.5, rel=0.3)
    calibrated = _var(scaler, var) + target_var
    inside = ((target - mean).abs() <= calibrated.sqrt()).float().mean()
    assert float(inside) == pytest.approx(0.683, abs=0.03)


def test_vts_temperature_only_cannot_fix_a_floor():
    """Without the floor, the best single T leaves coverage uneven across scales."""
    mean, var, target, target_var = _floored_problem(seed=1)
    scaler = VarianceTemperatureScaler().fit(
        _n(mean, var), target, target_var=target_var, max_iter=600
    )
    assert scaler.variance_floor == 0.0
    total = _var(scaler, var) + target_var
    inside = (target - mean).abs() <= total.sqrt()
    small = var < var.median()
    gap = inside[small].float().mean() - inside[~small].float().mean()
    assert abs(float(gap)) > 0.05


def test_vts_ignores_target_noise_in_its_output():
    mean, var, target, target_var = _floored_problem(seed=2)
    scaler = VarianceTemperatureScaler().fit(
        _n(mean, var), target, target_var=target_var, fit_floor=True
    )
    torch.testing.assert_close(
        _var(scaler, var), (var * scaler.temperature + scaler.variance_floor)
    )


def test_vts_clip_ignores_catastrophic_outliers():
    g = torch.Generator().manual_seed(3)
    n = 2000
    var = torch.full((n,), 0.01)
    mean = torch.zeros(n)
    target = 0.3 * torch.randn(n, generator=g)  # true variance 0.09 -> T = 9
    target[:40] += 50.0  # 2% catastrophic failures
    clipped = VarianceTemperatureScaler().fit(_n(mean, var), target, clip=5.0, max_iter=600)
    unclipped = VarianceTemperatureScaler().fit(_n(mean, var), target, max_iter=600)
    assert clipped.temperature == pytest.approx(9.0, rel=0.15)
    assert unclipped.temperature > 15.0


def test_vts_rejects_bad_target_var_and_clip():
    scaler = VarianceTemperatureScaler()
    x = torch.randn(10)
    with pytest.raises(ValueError, match="target_var"):
        scaler.fit(_n(x, x.abs() + 0.1), x, target_var=torch.ones(5))
    with pytest.raises(ValueError, match="clip"):
        scaler.fit(_n(x, x.abs() + 0.1), x, clip=0.0)


def test_vts_scale_invariance_of_temperature():
    """T is dimensionless: rescaling targets and variances leaves it unchanged."""
    g = torch.Generator().manual_seed(4)
    n = 1000
    var = torch.full((n,), 1.0)
    target = 2.0 * torch.randn(n, generator=g)
    mean = torch.zeros(n)
    unit = VarianceTemperatureScaler().fit(_n(mean, var), target, max_iter=400)
    tiny = VarianceTemperatureScaler().fit(
        _n(mean * 1e-5, var * 1e-10), target * 1e-5, max_iter=400
    )
    assert tiny.temperature == pytest.approx(unit.temperature, rel=1e-3)


# ── BinnedPITCalibrator ──────────────────────────────────────────────


def _heteroscedastic(n: int, seed: int):
    """Truth N(0, 1); predictive sd 0.6 + 1.2 c: too narrow at small c, too wide at large c."""
    g = torch.Generator().manual_seed(seed)
    c = torch.rand(n, generator=g, dtype=torch.float64)
    y = torch.randn(n, generator=g, dtype=torch.float64)
    return Normal(torch.zeros_like(y), 0.6 + 1.2 * c), y, c


def _cov68(u: torch.Tensor) -> float:
    return float(((u >= 0.16) & (u <= 0.84)).double().mean())


class TestBinnedPITCalibrator:
    def test_binned_map_restores_coverage_where_a_global_map_cannot(self):
        model_cal, y_cal, c_cal = _heteroscedastic(20000, 0)
        model, y, c = _heteroscedastic(20000, 1)
        glob = PITCalibrator().fit(model_cal, y_cal)(model).cdf(y)
        binned = BinnedPITCalibrator(n_bins=8).fit(model_cal, y_cal, c_cal)(model, c).cdf(y)
        low, high = c < 0.25, c > 0.75
        assert _cov68(glob) == pytest.approx(0.68, abs=0.02)  # marginally fine ...
        assert _cov68(glob[low]) < 0.6 and _cov68(glob[high]) > 0.75  # ... not by c
        for m in (low, high):
            assert _cov68(binned[m]) == pytest.approx(0.68, abs=0.03)
        assert binned.dtype == y.dtype and binned.shape == y.shape

    def test_cells_widen_narrow_predictions_and_narrow_wide_ones(self):
        model_cal, y_cal, c_cal = _heteroscedastic(5000, 2)
        cal = BinnedPITCalibrator(n_bins=(2,), min_count=50).fit(model_cal, y_cal, c_cal[:, None])
        model, _, c = _heteroscedastic(1000, 7)
        out = cal(model, c[:, None])
        lo, hi = interval(out, alpha=0.3173)
        lo0, hi0 = interval(model, alpha=0.3173)
        ratio = (hi - lo) / (hi0 - lo0)
        assert float(ratio[c < 0.5].mean()) > 1.1 and float(ratio[c >= 0.5].mean()) < 0.9
        q = torch.full((1000,), 0.16, dtype=torch.float64)
        torch.testing.assert_close(out.cdf(out.icdf(q)), q, atol=1e-6, rtol=0)

    def test_nested_cells_hold_equal_counts_for_correlated_covariates(self):
        model_cal, y_cal, c_cal = _heteroscedastic(8000, 4)
        g = torch.Generator().manual_seed(5)
        # second covariate tracks the first: a product grid leaves off-diagonal cells empty
        c2 = c_cal + 0.02 * torch.randn(c_cal.shape, generator=g, dtype=torch.float64)
        cov = torch.stack([c_cal, c2], 1)
        with pytest.raises(ValueError, match="min_count"):
            BinnedPITCalibrator(n_bins=(4, 4), min_count=200).fit(model_cal, y_cal, cov)
        cal = BinnedPITCalibrator(n_bins=(4, 4), min_count=200, nested=True)
        cal.fit(model_cal, y_cal, cov)
        counts = torch.bincount(cal.cells(cov), minlength=16)
        assert int(counts.min()) >= 490 and int(counts.max()) <= 510
        model, y, c = _heteroscedastic(20000, 6)
        c2t = c + 0.02 * torch.randn(c.shape, generator=g, dtype=torch.float64)
        u = cal(model, torch.stack([c, c2t], 1)).cdf(y)
        for m in (c < 0.25, c > 0.75):
            assert _cov68(u[m]) == pytest.approx(0.68, abs=0.03)
        one = BinnedPITCalibrator(n_bins=(3, 1), min_count=50, nested=True)
        one.fit(model_cal, y_cal, cov)
        assert int(one.cells(cov).max()) == 2

    def test_fails_closed(self):
        model, y, c = _heteroscedastic(300, 3)
        with pytest.raises(ValueError, match="min_count"):
            BinnedPITCalibrator(n_bins=10, min_count=100).fit(model, y, c)
        with pytest.raises(ValueError, match="fitted"):
            BinnedPITCalibrator()(model, c)
        cal = BinnedPITCalibrator(n_bins=2, min_count=10).fit(model, y, c)
        with pytest.raises(ValueError, match="covariate columns"):
            cal(model, torch.stack([c, c], 1))
        with pytest.raises(ValueError, match="finite"):
            cal(model, torch.full_like(c, float("nan")))
        with pytest.raises(ValueError, match="covariate rows"):
            cal(model, c[:10])
        with pytest.raises(ValueError, match="n_bins"):
            BinnedPITCalibrator(n_bins=(2, 2)).fit(model, y, c)
        with pytest.raises(TypeError, match="scalar-event"):
            cal(Independent(Normal(torch.zeros(150, 2), 1.0), 1), c[:150])


# ── closed-form temperature and isotonic references ──────────────────


def _vts_data(t_true: float, n: int = 4000, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(n, generator=g)
    var = torch.rand(n, generator=g) * 0.5 + 0.1
    y = mean + torch.randn(n, generator=g) * torch.sqrt(var * t_true)
    return mean, var, y


@pytest.mark.parametrize("t_true", [0.01, 1.0, 15.0, 50.0])
def test_vts_reaches_the_closed_form_unclamped(t_true):
    mean, var, y = _vts_data(t_true)
    mle = float(((y.double() - mean.double()) ** 2 / var.double()).mean())
    s = VarianceTemperatureScaler().fit(Normal(mean, var.sqrt()), y)
    assert s.temperature == pytest.approx(mle, rel=1e-6)
    mt, vt, yt = _vts_data(t_true, seed=1)
    cover = ((yt - mt).abs() <= 1.6448536 * s(Normal(mt, vt.sqrt())).stddev).float().mean()
    assert float(cover) == pytest.approx(0.90, abs=0.02)


def test_vts_optional_bounds():
    mean, var, y = _vts_data(50.0)
    pred = Normal(mean, var.sqrt())
    s = VarianceTemperatureScaler().fit(pred, y, temperature_bounds=(0.05, 20.0))
    assert s.temperature == pytest.approx(20.0)
    s = VarianceTemperatureScaler().fit(
        pred, y, fit_floor=True, temperature_bounds=(0.05, 20.0), max_iter=50
    )
    assert s.temperature <= 20.0 + 1e-9
    with pytest.raises(ValueError, match="temperature_bounds"):
        VarianceTemperatureScaler().fit(pred, y, temperature_bounds=(2.0, 1.0))


def test_vts_floor_path_starts_from_the_closed_form():
    mean, var, y = _vts_data(15.0)
    s = VarianceTemperatureScaler().fit(Normal(mean, var.sqrt()), y, fit_floor=True, max_iter=500)
    assert s.temperature > 1.0


def test_isotonic_ties_and_training_points():
    got = IsotonicMeanCalibrator().fit(torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0.0, 2.0, 1.0]))
    np.testing.assert_allclose(got(torch.tensor([0.0, 1.0])).numpy(), [1.0, 1.0])
    x = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    cal = IsotonicMeanCalibrator().fit(x, torch.tensor([1.0, 0.0, 2.0], dtype=torch.float64))
    np.testing.assert_allclose(cal(x).numpy(), [0.5, 0.5, 2.0], atol=1e-12)


@pytest.mark.parametrize("ties", [False, True])
def test_isotonic_matches_sklearn(ties):
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    if ties:
        x = np.round(x, 1)
    y = x + rng.normal(size=300)
    xt = rng.normal(size=1000) * 1.5
    got = IsotonicMeanCalibrator().fit(torch.tensor(x), torch.tensor(y))(torch.tensor(xt))
    ref = IsotonicRegression(out_of_bounds="clip").fit(x, y).predict(xt)
    np.testing.assert_allclose(got.numpy(), ref, atol=1e-10)
