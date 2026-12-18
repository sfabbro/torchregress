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

from torchregress.calibration.posthoc import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)

# ── VarianceTemperatureScaler ────────────────────────────────────────


def test_vts_fit_transform_basic():
    torch.manual_seed(1)
    mean = torch.randn(200)
    target = mean + 0.3 * torch.randn(200)
    var = torch.full_like(mean, 0.04)

    scaler = VarianceTemperatureScaler(temperature=2.0)
    scaler.fit(mean, var, target, max_iter=100)
    var_scaled = scaler.transform(var)
    assert var_scaled.shape == var.shape
    assert torch.all(var_scaled > 0)
    # Temperature should have moved from initial 2.0
    assert scaler.temperature != pytest.approx(2.0)


def test_vts_transform_without_fit_uses_default():
    """transform() before fit() uses the default temperature (1.0)."""
    scaler = VarianceTemperatureScaler()
    var = torch.full((10,), 0.01)
    var_scaled = scaler.transform(var)
    assert torch.all(var_scaled > 0)
    # With temperature=1.0 and eps=1e-8, var_scaled ≈ var
    torch.testing.assert_close(var_scaled, var.clamp_min(1e-8))


def test_vts_fit_shape_mismatch_raises():
    scaler = VarianceTemperatureScaler()
    with pytest.raises(ValueError, match="share shape"):
        scaler.fit(torch.randn(10), torch.randn(10, 2), torch.randn(10))


def test_vts_fit_predictions_and_target_mismatch():
    scaler = VarianceTemperatureScaler()
    with pytest.raises(ValueError, match="share shape"):
        scaler.fit(torch.randn(10), torch.randn(10), torch.randn(15))


def test_vts_fit_with_large_noise_produces_finite_temperature():
    """Large noise + tiny variance → optimizer drives temperature high."""
    torch.manual_seed(0)
    mean = torch.randn(500)
    target = mean + 5.0 * torch.randn(500)  # large noise
    var = torch.full_like(mean, 1e-6)  # tiny variance

    scaler = VarianceTemperatureScaler()
    scaler.fit(mean, var, target, max_iter=500, lr=0.1)
    assert scaler.temperature > 0.0
    assert math.isfinite(scaler.temperature)


def test_vts_fit_reduces_nll():
    """After fitting, NLL with scaled variance should be ≤ NLL with raw variance."""
    torch.manual_seed(2)
    mean = torch.randn(200)
    target = mean + 0.5 * torch.randn(200)
    var = torch.full_like(mean, 0.001)  # overly confident

    scaler = VarianceTemperatureScaler(eps=1e-8)
    scaler.fit(mean, var, target, max_iter=200)

    def nll(v):
        vc = v.clamp_min(1e-8)
        return 0.5 * (torch.log(vc) + ((target - mean) ** 2) / vc + math.log(2 * math.pi))

    raw_nll = nll(var).mean().item()
    scaled_nll = nll(scaler.transform(var)).mean().item()
    assert scaled_nll < raw_nll - 0.001  # strict NLL improvement


def test_vts_refit_updates_temperature():
    scaler = VarianceTemperatureScaler(temperature=3.0)
    t_before = scaler.temperature

    mean = torch.randn(100)
    target = mean + 0.1 * torch.randn(100)
    scaler.fit(mean, torch.ones_like(mean), target, max_iter=50)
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
    plain = VarianceTemperatureScaler().fit(mean, var, y)
    mix = VarianceTemperatureScaler().fit(mean, var, y, inlier_prob=torch.full_like(y, 0.8))
    assert plain.temperature > 20.0  # the outliers set the plain scale
    assert mix.temperature == pytest.approx(4.0, rel=0.05)
    # the known outlier density gives the same answer
    known = VarianceTemperatureScaler().fit(
        mean, var, y, inlier_prob=torch.full_like(y, 0.8), outlier_density=1.0 / 80.0
    )
    assert known.temperature == pytest.approx(4.0, rel=0.05)


def test_vts_inlier_prob_one_matches_the_closed_form():
    mean, var, y = _contaminated(p_in=1.0)
    plain = VarianceTemperatureScaler().fit(mean, var, y)
    mix = VarianceTemperatureScaler().fit(mean, var, y, inlier_prob=torch.ones_like(y))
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
        mean, var, y, fit_floor=True, inlier_prob=torch.full_like(y, 0.7), max_iter=2000
    )
    assert s.temperature == pytest.approx(2.0, rel=0.1)
    assert s.variance_floor == pytest.approx(0.5, rel=0.25)


def test_vts_inlier_prob_validation():
    mean, var, y = _contaminated(n=100)
    with pytest.raises(ValueError, match="share shape"):
        VarianceTemperatureScaler().fit(mean, var, y, inlier_prob=torch.ones(3))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        VarianceTemperatureScaler().fit(mean, var, y, inlier_prob=torch.full_like(y, 1.5))
    with pytest.raises(ValueError, match="needs inlier_prob"):
        VarianceTemperatureScaler().fit(mean, var, y, outlier_density=0.1)
    with pytest.raises(ValueError, match="positive"):
        VarianceTemperatureScaler().fit(
            mean, var, y, inlier_prob=torch.ones_like(y), outlier_density=0.0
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
    s = VarianceTemperatureScaler().fit(mean, var, y, fit_power=True)
    assert s.power == pytest.approx(-0.3, abs=0.02)
    ratio = s.transform(var) / true_var
    assert float(ratio.median()) == pytest.approx(1.0, rel=0.05)
    assert float(ratio.max() / ratio.min()) < 1.3  # the exponent, not one scale
    plain = VarianceTemperatureScaler().fit(mean, var, y)
    assert (
        float((plain.transform(var) / true_var).max() / (plain.transform(var) / true_var).min()) > 5
    )


def test_vts_student_t_tails_match_both_levels():
    torch.manual_seed(0)
    mean, var, y, true_var = _power_t(df=4.0)
    t = VarianceTemperatureScaler().fit(mean, var, y, fit_power=True, tails="student_t")
    assert t.df == pytest.approx(4.0, rel=0.2)
    assert t.power == pytest.approx(-0.3, abs=0.03)
    g = VarianceTemperatureScaler().fit(mean, var, y, fit_power=True)
    for level in (0.6826894921370859, 0.95):
        lo, hi = t.interval(mean, var, level)
        assert float(((y > lo) & (y < hi)).double().mean()) == pytest.approx(level, abs=0.01)
    # the Gaussian fit matches the variance, so its 68 % interval is far too wide
    lo, hi = g.interval(mean, var)
    assert float(((y > lo) & (y < hi)).double().mean()) > 0.74


def test_vts_power_and_t_with_inlier_prob():
    torch.manual_seed(0)
    mean, var, y, _ = _power_t(df=4.0, seed=3)
    g = torch.Generator().manual_seed(4)
    out = torch.rand(y.shape, generator=g, dtype=torch.float64) < 0.25
    y = torch.where(out, 200.0 * torch.rand(y.shape, generator=g, dtype=torch.float64) - 100.0, y)
    s = VarianceTemperatureScaler().fit(
        mean, var, y, fit_power=True, tails="student_t", inlier_prob=torch.full_like(y, 0.75)
    )
    assert s.df == pytest.approx(4.0, rel=0.25)
    assert s.power == pytest.approx(-0.3, abs=0.04)


def test_vts_defaults_stay_gaussian_and_refit_resets():
    mean, var, y, _ = _power_t(n=2000)
    s = VarianceTemperatureScaler().fit(mean, var, y, fit_power=True, tails="student_t")
    assert s.power != 0.0 and math.isfinite(s.df)
    s.fit(mean, var, y)
    assert s.power == 0.0 and math.isinf(s.df)
    lo, hi = s.interval(mean, var)
    torch.testing.assert_close(hi - mean, s.transform(var).sqrt())
    torch.testing.assert_close(mean - lo, s.transform(var).sqrt())


def test_vts_power_and_tails_validation():
    mean, var, y, _ = _power_t(n=100)
    with pytest.raises(ValueError, match="tails"):
        VarianceTemperatureScaler().fit(mean, var, y, tails="cauchy")
    with pytest.raises(ValueError, match="level"):
        VarianceTemperatureScaler().interval(mean, var, 1.0)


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
    """Fit / transform / validation tests."""

    def test_fit_transform_basic(self):
        cal = IsotonicMeanCalibrator()
        pred = torch.linspace(-3, 3, 100)
        target = pred + 0.2 * torch.randn(100)
        cal.fit(pred, target)
        out = cal.transform(pred)
        assert out.shape == pred.shape

    def test_transform_before_fit_raises(self):
        cal = IsotonicMeanCalibrator()
        with pytest.raises(ValueError, match="fitted before transform"):
            cal.transform(torch.randn(10))

    def test_fit_shape_mismatch_raises(self):
        cal = IsotonicMeanCalibrator()
        with pytest.raises(ValueError, match="sample dimension"):
            cal.fit(torch.randn(10), torch.randn(15))

    def test_transform_preserves_shape(self):
        cal = IsotonicMeanCalibrator().fit(torch.randn(50), torch.randn(50))
        for shape in [(10,), (10, 1), (3, 4)]:
            out = cal.transform(torch.randn(shape))
            assert out.shape == shape

    def test_out_of_bounds_clip(self):
        cal = IsotonicMeanCalibrator(out_of_bounds="clip")
        x = torch.tensor([0.0, 1.0, 2.0])
        y = torch.tensor([0.0, 2.0, 4.0])
        cal.fit(x, y)
        # Extrapolation clipped to nearest endpoint
        out = cal.transform(torch.tensor([-1.0, 3.0]))
        # -1.0 → clipped to y at x=0 → 0.0
        # 3.0 → clipped to y at x=2 → 4.0
        torch.testing.assert_close(out, torch.tensor([0.0, 4.0]))

    def test_out_of_bounds_noclip_extrapolates(self):
        """With out_of_bounds='linear', extrapolation is unclipped."""
        cal = IsotonicMeanCalibrator(out_of_bounds="linear")
        x = torch.tensor([0.0, 1.0, 2.0])
        y = torch.tensor([0.0, 2.0, 4.0])
        cal.fit(x, y)
        out = cal.transform(torch.tensor([-1.0, 3.0]))
        # Linear extrapolation: slope = 2.0
        # -1.0 → 0.0 + 2.0 * (-1.0) = -2.0
        # 3.0 → 2.0 + 2.0 * (3.0 - 1.0) = 6.0
        torch.testing.assert_close(out, torch.tensor([-2.0, 6.0]))


# ── PITCalibrator ────────────────────────────────────────────────────


class TestPITCalibrator:
    """PIT computation, fit, transform, and validation."""

    def test_pit_from_gaussian_values_in_unit_interval(self):
        pred_mean = torch.randn(200)
        pred_std = torch.full_like(pred_mean, 0.5)
        target = pred_mean + pred_std * torch.randn(200)
        pit = PITCalibrator.pit_from_gaussian(pred_mean, pred_std, target)
        assert torch.all(pit > 0.0)
        assert torch.all(pit < 1.0)

    def test_pit_from_gaussian_zero_std_clamped(self):
        """Zero std is clamped internally, PIT stays in (0, 1)."""
        pred_mean = torch.tensor([0.0, 1.0, 2.0])
        pred_std = torch.zeros(3)
        target = torch.tensor([0.0, 1.0, 2.0])
        pit = PITCalibrator.pit_from_gaussian(pred_mean, pred_std, target)
        assert torch.all(pit > 0.0)
        assert torch.all(pit < 1.0)
        # At exact match with clamped std, PIT ≈ 0.5
        torch.testing.assert_close(pit, torch.full_like(pit, 0.5), atol=1e-4, rtol=0.0)

    def test_pit_from_gaussian_exact_zero_residual(self):
        """Zero residual → PIT = Φ(0) = 0.5."""
        pred_mean = torch.randn(100)
        target = pred_mean.clone()
        pit = PITCalibrator.pit_from_gaussian(pred_mean, torch.ones_like(pred_mean), target)
        torch.testing.assert_close(pit, torch.full_like(pit, 0.5))

    def test_fit_transform_basic(self):
        pit = torch.linspace(0.01, 0.99, 200)
        cal = PITCalibrator().fit(pit)
        out = cal.transform(pit)
        assert out.shape == pit.shape
        assert torch.all(out > 0.0)
        assert torch.all(out < 1.0)

    def test_transform_before_fit_raises(self):
        cal = PITCalibrator()
        with pytest.raises(ValueError, match="fitted before transform"):
            cal.transform(torch.rand(10))

    def test_transform_preserves_shape(self):
        cal = PITCalibrator().fit(torch.rand(100))
        for shape in [(10,), (10, 1), (3, 4)]:
            out = cal.transform(torch.rand(shape))
            assert out.shape == shape

    def test_pit_edge_values_clamped(self):
        """PIT values at exact 0 or 1 are clamped to [eps, 1-eps]."""
        cal = PITCalibrator(eps=1e-6)
        cal.fit(torch.linspace(0.1, 0.9, 100))
        out = cal.transform(torch.tensor([0.0, 1.0]))
        assert torch.all(out >= 1e-6)
        assert torch.all(out <= 1.0 - 1e-6)

    def test_pit_calibrator_monotonicity(self):
        """PIT calibration should be monotonically non-decreasing."""
        pit_raw = torch.rand(500)
        cal = PITCalibrator().fit(pit_raw)
        x = torch.linspace(0.01, 0.99, 50)
        y = cal.transform(x)
        diffs = y[1:] - y[:-1]
        assert torch.all(diffs >= -1e-6)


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
        mean, var, target, target_var=target_var, fit_floor=True, max_iter=600
    )
    assert scaler.temperature == pytest.approx(4.0, rel=0.2)
    assert scaler.variance_floor == pytest.approx(0.5, rel=0.3)
    calibrated = scaler.transform(var) + target_var
    inside = ((target - mean).abs() <= calibrated.sqrt()).float().mean()
    assert float(inside) == pytest.approx(0.683, abs=0.03)


def test_vts_temperature_only_cannot_fix_a_floor():
    """Without the floor, the best single T leaves coverage uneven across scales."""
    mean, var, target, target_var = _floored_problem(seed=1)
    scaler = VarianceTemperatureScaler().fit(mean, var, target, target_var=target_var, max_iter=600)
    assert scaler.variance_floor == 0.0
    total = scaler.transform(var) + target_var
    inside = (target - mean).abs() <= total.sqrt()
    small = var < var.median()
    gap = inside[small].float().mean() - inside[~small].float().mean()
    assert abs(float(gap)) > 0.05


def test_vts_ignores_target_noise_in_transform():
    mean, var, target, target_var = _floored_problem(seed=2)
    scaler = VarianceTemperatureScaler().fit(
        mean, var, target, target_var=target_var, fit_floor=True
    )
    torch.testing.assert_close(
        scaler.transform(var), (var * scaler.temperature + scaler.variance_floor)
    )


def test_vts_clip_ignores_catastrophic_outliers():
    g = torch.Generator().manual_seed(3)
    n = 2000
    var = torch.full((n,), 0.01)
    mean = torch.zeros(n)
    target = 0.3 * torch.randn(n, generator=g)  # true variance 0.09 -> T = 9
    target[:40] += 50.0  # 2% catastrophic failures
    clipped = VarianceTemperatureScaler().fit(mean, var, target, clip=5.0, max_iter=600)
    unclipped = VarianceTemperatureScaler().fit(mean, var, target, max_iter=600)
    assert clipped.temperature == pytest.approx(9.0, rel=0.15)
    assert unclipped.temperature > 15.0


def test_vts_rejects_bad_target_var_and_clip():
    scaler = VarianceTemperatureScaler()
    x = torch.randn(10)
    with pytest.raises(ValueError, match="target_var"):
        scaler.fit(x, x.abs() + 0.1, x, target_var=torch.ones(5))
    with pytest.raises(ValueError, match="clip"):
        scaler.fit(x, x.abs() + 0.1, x, clip=0.0)


def test_vts_scale_invariance_of_temperature():
    """T is dimensionless: rescaling targets and variances leaves it unchanged."""
    g = torch.Generator().manual_seed(4)
    n = 1000
    var = torch.full((n,), 1.0)
    target = 2.0 * torch.randn(n, generator=g)
    mean = torch.zeros(n)
    unit = VarianceTemperatureScaler().fit(mean, var, target, max_iter=400)
    tiny = VarianceTemperatureScaler().fit(mean * 1e-5, var * 1e-10, target * 1e-5, max_iter=400)
    assert tiny.temperature == pytest.approx(unit.temperature, rel=1e-3)


# ── BinnedPITCalibrator ──────────────────────────────────────────────


def _heteroscedastic_pit(n: int, seed: int):
    """Truth N(0, 1); predictive sd 0.6 + 1.2 c: too narrow at small c, too wide at large c."""
    g = torch.Generator().manual_seed(seed)
    c = torch.rand(n, generator=g, dtype=torch.float64)
    y = torch.randn(n, generator=g, dtype=torch.float64)
    sd = 0.6 + 1.2 * c
    return PITCalibrator.pit_from_gaussian(torch.zeros_like(y), sd, y), c


def _cov68(u: torch.Tensor) -> float:
    return float(((u >= 0.16) & (u <= 0.84)).double().mean())


class TestBinnedPITCalibrator:
    def test_binned_map_restores_coverage_where_a_global_map_cannot(self):
        pit_cal, c_cal = _heteroscedastic_pit(20000, 0)
        pit, c = _heteroscedastic_pit(20000, 1)
        glob = PITCalibrator().fit(pit_cal).transform(pit)
        binned = BinnedPITCalibrator(n_bins=8).fit(pit_cal, c_cal).transform(pit, c)
        low, high = c < 0.25, c > 0.75
        assert _cov68(glob) == pytest.approx(0.68, abs=0.02)  # marginally fine ...
        assert _cov68(glob[low]) < 0.6 and _cov68(glob[high]) > 0.75  # ... not by c
        for m in (low, high):
            assert _cov68(binned[m]) == pytest.approx(0.68, abs=0.03)
        assert binned.dtype == pit.dtype and binned.shape == pit.shape

    def test_levels_invert_the_cell_maps(self):
        pit_cal, c_cal = _heteroscedastic_pit(5000, 2)
        cal = BinnedPITCalibrator(n_bins=(2,), min_count=50).fit(pit_cal, c_cal[:, None])
        lv = cal.levels(torch.tensor([0.16, 0.84]))
        assert lv.shape == (2, 2)
        assert (lv[1, 1] - lv[1, 0]) < (lv[0, 1] - lv[0, 0])  # wide PDFs: narrower levels
        cell = cal.cells(c_cal)
        mapped = cal.transform(lv[cell, 0], c_cal)
        torch.testing.assert_close(mapped, torch.full_like(mapped, 0.16), atol=1e-3, rtol=0)

    def test_nested_cells_hold_equal_counts_for_correlated_covariates(self):
        pit_cal, c_cal = _heteroscedastic_pit(8000, 4)
        g = torch.Generator().manual_seed(5)
        # second covariate tracks the first: a product grid leaves off-diagonal cells empty
        c2 = c_cal + 0.02 * torch.randn(c_cal.shape, generator=g, dtype=torch.float64)
        cov = torch.stack([c_cal, c2], 1)
        with pytest.raises(ValueError, match="min_count"):
            BinnedPITCalibrator(n_bins=(4, 4), min_count=200).fit(pit_cal, cov)
        cal = BinnedPITCalibrator(n_bins=(4, 4), min_count=200, nested=True).fit(pit_cal, cov)
        counts = torch.bincount(cal.cells(cov), minlength=16)
        assert int(counts.min()) >= 490 and int(counts.max()) <= 510
        pit, c = _heteroscedastic_pit(20000, 6)
        c2t = c + 0.02 * torch.randn(c.shape, generator=g, dtype=torch.float64)
        u = cal.transform(pit, torch.stack([c, c2t], 1))
        for m in (c < 0.25, c > 0.75):
            assert _cov68(u[m]) == pytest.approx(0.68, abs=0.03)
        one = BinnedPITCalibrator(n_bins=(3, 1), min_count=50, nested=True).fit(pit_cal, cov)
        assert int(one.cells(cov).max()) == 2

    def test_fails_closed(self):
        pit_cal, c_cal = _heteroscedastic_pit(300, 3)
        with pytest.raises(ValueError, match="min_count"):
            BinnedPITCalibrator(n_bins=10, min_count=100).fit(pit_cal, c_cal)
        with pytest.raises(ValueError, match="fitted"):
            BinnedPITCalibrator().transform(pit_cal, c_cal)
        cal = BinnedPITCalibrator(n_bins=2, min_count=10).fit(pit_cal, c_cal)
        with pytest.raises(ValueError, match="covariate columns"):
            cal.transform(pit_cal, torch.stack([c_cal, c_cal], 1))
        with pytest.raises(ValueError, match="finite"):
            cal.transform(pit_cal, torch.full_like(c_cal, float("nan")))
        with pytest.raises(ValueError, match="n_bins"):
            BinnedPITCalibrator(n_bins=(2, 2)).fit(pit_cal, c_cal)
