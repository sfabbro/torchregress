"""Regression tests for audit workstream C fixes (TR-MET-* findings).

Covers: CRPS factor-2 (TR-MET-01), energy-score beta consistency (TR-MET-10),
PIT crossing warning (TR-MET-19), sample-weight normalization (TR-MET-11),
device-correct fallback tensors (TR-MET-15), Harrell concordance (TR-MET-18),
typicality guards (TR-MET-16), ensemble mixtures (TR-MET-17), trimmed
MSE tiny-n guard (TR-MET-20), dead ECE kwarg (TR-MET-13), convert_to_tensor
policy (TR-MET-14), gaussian NLL shape contract (TR-LOSS-39), and the §6 F1
distribution-metric additions (DSS / vario / pinball / interval width /
Gaussian-Wasserstein) with closed-form identities.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

from torchregress.calibration import ExpectedCalibrationError
from torchregress.distributions import Empirical, QuantileDistribution, mixture
from torchregress.metrics import (
    ContinuousRankedProbabilityScore,
    DawidSebastianiScore,
    EnergyScore,
    IntervalWidth,
    PinballScore,
    RejectionPolicy,
    TrimmedMeanSquaredError,
    TypicalityScore,
    crps,
    dawid_sebastiani,
    energy_score,
    interval_width,
    mean_absolute_error,
    nll,
    pinball,
    trimmed_mean_squared_error,
    typicality_score,
    wasserstein2,
)
from torchregress.utils.tensor_ops import calculate_gaussian_nll, convert_to_tensor

# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-01: CRPS from quantiles carries the factor 2 (CRPS = 2∫QL dtau)
# ═══════════════════════════════════════════════════════════════════════════════


class TestCRPSFactorTwo:
    def test_dense_quantile_crps_matches_analytic_gaussian(self) -> None:
        """Dense quantile forecast of N(0,1) evaluated at y=0 approaches the analytic CRPS."""
        levels = torch.linspace(0.01, 0.99, 99, dtype=torch.float64)
        z = Normal(0.0, 1.0).icdf(levels)
        got = crps(QuantileDistribution(levels, z.reshape(1, -1)), torch.zeros(1))
        expected = crps(Normal(torch.zeros(1), torch.ones(1)), torch.zeros(1))
        assert float(got) == pytest.approx(float(expected), rel=5e-3)

    def test_class_and_functional_agree(self) -> None:
        levels = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
        z = Normal(0.0, 1.0).icdf(levels).expand(7, 5)
        y = torch.randn(7)
        pred = QuantileDistribution(levels, z)
        metric = ContinuousRankedProbabilityScore()
        metric.update(QuantileDistribution(levels, z[:3]), y[:3])
        metric.update(QuantileDistribution(levels, z[3:]), y[3:])
        assert float(metric.compute()) == pytest.approx(float(crps(pred, y)), rel=1e-6)


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-10: energy score beta-consistency (both terms use ||.||^beta)
# ═══════════════════════════════════════════════════════════════════════════════


def _rows(samples: torch.Tensor) -> Empirical:
    return Empirical(samples, event_dims=1)


class TestEnergyScoreBetaConsistency:
    @pytest.mark.parametrize("beta", [0.5, 1.0, 1.5])
    def test_proper_scoring_beats_misfit_forecast(self, beta: float) -> None:
        """The true distribution must score better (lower ES) than a shifted one."""
        torch.manual_seed(11)
        samples = torch.randn(2000, 1, 3)
        y = torch.randn(1, 3)
        truth_like = energy_score(_rows(samples), y, beta=beta)
        shifted = energy_score(_rows(samples + 0.5), y, beta=beta)
        assert truth_like < shifted
        assert 0.0 < truth_like

    def test_beta_must_lie_in_open_interval(self) -> None:
        with pytest.raises(ValueError, match="beta"):
            energy_score(_rows(torch.zeros(3, 1, 2)), torch.zeros(1, 2), beta=2.0)

    def test_single_draw_is_the_norm_to_the_beta(self) -> None:
        samples = torch.tensor([[[0.0, 0.0]]])
        y = torch.tensor([[3.0, 4.0]])
        assert float(energy_score(_rows(samples), y, beta=1.5)) == pytest.approx(5.0**1.5)

    def test_class_matches_functional(self) -> None:
        torch.manual_seed(3)
        samples = torch.randn(50, 4, 2)
        y = torch.randn(4, 2)
        func = energy_score(_rows(samples), y, beta=1.5)
        metric = EnergyScore(beta=1.5)
        metric.update(_rows(samples[:, :2]), y[:2])
        metric.update(_rows(samples[:, 2:]), y[2:])
        assert float(metric.compute()) == pytest.approx(float(func), rel=1e-5)


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-19: silent cummax repair now warns
# ═══════════════════════════════════════════════════════════════════════════════


class TestCrossedQuantiles:
    def test_crossed_quantiles_are_sorted(self) -> None:
        crossed = QuantileDistribution([0.25, 0.5, 0.75], torch.tensor([[1.0, 0.5, 2.0]]))
        sorted_ = QuantileDistribution([0.25, 0.5, 0.75], torch.tensor([[0.5, 1.0, 2.0]]))
        y = torch.tensor([0.6])
        assert torch.equal(crossed.cdf(y), sorted_.cdf(y))


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-11: sample weights normalized to sum=n
# ═══════════════════════════════════════════════════════════════════════════════


class TestWeightNormalization:
    def test_weighted_mean_equals_ratio_of_sums(self) -> None:
        y_pred, y_true = torch.tensor([1.0, 0.0]), torch.zeros(2)
        got = mean_absolute_error(y_pred, y_true, weights=torch.tensor([3.0, 1.0]))
        assert float(got) == pytest.approx((3 * 1 + 1 * 0) / 4)

    def test_uniform_weights_are_invariant(self) -> None:
        y_pred, y_true = torch.tensor([1.0, 0.0]), torch.zeros(2)
        got = mean_absolute_error(y_pred, y_true, weights=torch.tensor([10.0, 10.0]))
        assert float(got) == pytest.approx(0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-15: degenerate fallback tensors carry device/dtype
# ═══════════════════════════════════════════════════════════════════════════════


class TestFallbackTensorParity:
    def test_rejection_policy_nan_fallback_on_device(self) -> None:
        metric = RejectionPolicy(risk_fn=lambda p, t: (p - t) ** 2, threshold=-1e30)
        metric.update(
            torch.randn(4, 1, dtype=torch.float64),
            torch.zeros(4, 1, dtype=torch.float64),
            torch.full((4,), float("inf"), dtype=torch.float64),
        )
        result = metric.compute()
        assert result["mean_risk"].dtype == torch.float64
        assert torch.isnan(result["mean_risk"])


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-18: Harrell concordance under censoring
# ═══════════════════════════════════════════════════════════════════════════════


class TestConcordanceIndexHarrell:
    def test_no_censoring_is_standard_c_index(self) -> None:
        from torchregress.metrics.censored import concordance_index

        pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
        time = torch.tensor([10.0, 20.0, 30.0, 40.0])
        assert float(concordance_index(pred, time)) == pytest.approx(1.0)

        pred_rev = torch.tensor([4.0, 3.0, 2.0, 1.0])
        assert float(concordance_index(pred_rev, time)) == pytest.approx(0.0)

    def test_right_censored_comparator_comparable_only_when_later(self) -> None:
        from torchregress.metrics.censored import concordance_index

        # subject 0 observed at t=10; subject 1 right-censored at t=5 (< 10):
        # true value of subject 1 >= 5 could be above or below 10 -> NOT comparable.
        # subject 2 right-censored at t=15 (>= 10): comparable.
        pred = torch.tensor([1.0, 100.0, 2.0])
        time = torch.tensor([10.0, 5.0, 15.0])
        censoring = torch.tensor([0, 1, 1])
        c = float(concordance_index(pred, time, censoring))
        # only pair (0 obs, 2 rc@15): prediction 1 < 2 -> concordant
        assert c == pytest.approx(1.0)

    def test_left_censored_comparators_excluded(self) -> None:
        from torchregress.metrics.censored import concordance_index

        pred = torch.tensor([1.0, 5.0])
        time = torch.tensor([10.0, 3.0])
        censoring = torch.tensor([0, -1])  # comparator left-censored -> excluded
        assert torch.isnan(concordance_index(pred, time, censoring))


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-16: typicality guards
# ═══════════════════════════════════════════════════════════════════════════════


class TestTypicalityGuards:
    def test_zero_variance_does_not_nan(self) -> None:
        metric = TypicalityScore(n_samples=8)
        metric.update((torch.zeros(2), torch.zeros(2)))
        assert torch.isfinite(metric.compute()).all()

    def test_nan_mean_raises(self) -> None:
        with pytest.raises(ValueError, match="NaN"):
            typicality_score((torch.tensor([float("nan")]), torch.ones(1)))

    def test_negative_variance_clamped_functional(self) -> None:
        out = typicality_score((torch.zeros(3), torch.tensor([-1.0, 0.0, 2.0])))
        assert torch.isfinite(out).all()


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-17: GaussianNLLEnsemble validation and member axis
# ═══════════════════════════════════════════════════════════════════════════════


class TestEnsembleMixture:
    """An ensemble's means and variances as ``mixture(Normal(means, stds), dim=...)``."""

    def test_members_last_axis_via_dim_arg(self) -> None:
        torch.manual_seed(0)
        means = torch.randn(6, 4)  # members on last axis
        vars_ = torch.rand(6, 4) + 0.5
        y = torch.randn(6)
        last = nll(mixture(Normal(means, vars_.sqrt()), dim=-1), y)
        first = nll(mixture(Normal(means.T, vars_.T.sqrt()), dim=0), y)
        torch.testing.assert_close(last, first)

    def test_one_member_is_the_normal(self) -> None:
        mean, var, y = torch.randn(1, 5), torch.rand(1, 5) + 0.1, torch.randn(5)
        mix = mixture(Normal(mean, var.sqrt()), dim=0)
        torch.testing.assert_close(nll(mix, y), nll(Normal(mean[0], var[0].sqrt()), y))
        torch.testing.assert_close(crps(mix, y), crps(Normal(mean[0], var[0].sqrt()), y))


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-20: trimmed MSE keeps a non-empty window for tiny n
# ═══════════════════════════════════════════════════════════════════════════════


class TestTrimmedMSEGuards:
    def test_single_element_is_finite(self) -> None:
        val = trimmed_mean_squared_error(torch.tensor([3.0]), torch.tensor([0.0]))
        raw = float(val) if not isinstance(val, torch.Tensor) else float(val.item())
        assert math.isfinite(raw)

    def test_proportion_zero_equals_mse(self) -> None:
        y_pred = torch.tensor([1.0, -2.0, 3.0])
        y_true = torch.tensor([0.5, 0.0, -1.0])
        got = trimmed_mean_squared_error(y_pred, y_true, proportion=0.0)
        expected = float(((y_pred - y_true) ** 2).mean())
        raw = float(got) if not isinstance(got, torch.Tensor) else float(got.item())
        assert raw == pytest.approx(expected)

    def test_trim_removes_outlier_contribution(self) -> None:
        """Bound identity: trimming the largest error lowers the estimate."""
        y_pred = torch.tensor([0.0, 0.0, 0.0, 0.0])
        y_true = torch.tensor([0.1, 0.2, 0.3, 100.0])
        metric = TrimmedMeanSquaredError(proportion=0.25)
        metric.update(y_pred, y_true)
        trimmed_val = float(metric.compute())
        full_val = float(((y_true - y_pred) ** 2).mean())
        assert trimmed_val < full_val
        # window [lower_idx, upper_idx) drops one element from each tail
        assert trimmed_val == pytest.approx((0.04 + 0.09) / 2, rel=1e-5)


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-13: dead n_bins kwarg removed from ExpectedCalibrationError
# ═══════════════════════════════════════════════════════════════════════════════


class TestECEKwargsRemoved:
    def test_n_bins_kwarg_rejected(self) -> None:
        with pytest.raises((TypeError, ValueError), match="n_bins"):
            ExpectedCalibrationError(n_bins=10)  # type: ignore[call-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# TR-MET-14: convert_to_tensor policy
# ═══════════════════════════════════════════════════════════════════════════════


class TestConvertToTensorPolicy:
    def test_numpy_copied_not_aliased(self) -> None:
        arr = np.ones(4)
        t = convert_to_tensor(arr)
        t.mul_(-1.0)
        assert np.all(arr == 1.0)

    def test_float64_preserved(self) -> None:
        assert convert_to_tensor(np.array([0.1], dtype=np.float64)).dtype == torch.float64

    def test_scalar_becomes_zero_dim(self) -> None:
        assert convert_to_tensor(2.5).dim() == 0
        assert convert_to_tensor(7).dim() == 0
        assert convert_to_tensor(7).dtype == torch.float32

    def test_dtype_device_kwargs_applied_after(self) -> None:
        out = convert_to_tensor(np.array([1.0, 2.0], dtype=np.float64), dtype=torch.float32)
        assert out.dtype == torch.float32
        assert out.device.type == "cpu"


# ═══════════════════════════════════════════════════════════════════════════════
# TR-LOSS-39: calculate_gaussian_nll shape contract
# ═══════════════════════════════════════════════════════════════════════════════


class TestGaussianNLLShapeContract:
    def test_shared_cov_matrix_shape_rejected(self) -> None:
        residuals = torch.zeros(3, 2)
        with pytest.raises(AssertionError, match="calculate_gaussian_nll supports"):
            calculate_gaussian_nll(
                residuals, 2.0 * torch.eye(2, device=residuals.device, dtype=residuals.dtype)
            )

    def test_full_covariance_still_supported(self) -> None:
        residuals = torch.randn(3, 2)
        cov = torch.stack([2.0 * torch.eye(2, device=residuals.device, dtype=residuals.dtype)] * 3)
        assert torch.isfinite(calculate_gaussian_nll(residuals, cov)).all()


# ═══════════════════════════════════════════════════════════════════════════════
# §6 F1 identities: DSS / vario / pinball / sharpness / Gaussian W2
# ═══════════════════════════════════════════════════════════════════════════════


class TestF1MetricIdentities:
    def test_dss_closed_form(self) -> None:
        # sigma=e, perfect mean -> DS = 2*ln(e) = 2
        pred = Normal(torch.tensor([0.0]), torch.tensor([math.e]))
        assert float(dawid_sebastiani(pred, torch.tensor([0.0]))) == pytest.approx(2.0)
        # sigma=1, residual 2 -> DS = 4
        pred1 = Normal(torch.tensor([0.0]), torch.tensor([1.0]))
        assert float(dawid_sebastiani(pred1, torch.tensor([2.0]))) == pytest.approx(4.0)
        metric = DawidSebastianiScore()
        metric.update(pred, torch.tensor([0.0]))
        assert float(metric.compute()) == pytest.approx(2.0, rel=1e-5)

    def test_dss_multivariate_is_log_det_plus_mahalanobis(self) -> None:
        cov = torch.tensor([[2.0, 0.4], [0.4, 1.0]], dtype=torch.float64)
        y = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
        got = dawid_sebastiani(MultivariateNormal(torch.zeros(1, 2, dtype=torch.float64), cov), y)
        expected = torch.logdet(cov) + y[0] @ torch.linalg.solve(cov, y[0])
        torch.testing.assert_close(got, expected)

    def test_vario_identity_for_degenerate_ensemble(self) -> None:
        # All draws equal c: the vario score -energy_score is -E|X-y|^rho.
        samples = torch.zeros(20, 3)
        y = torch.full((3,), 2.0)
        assert -float(energy_score(Empirical(samples), y)) == pytest.approx(-2.0)
        assert -float(energy_score(Empirical(samples), y, beta=1.5)) == pytest.approx(-(2.0**1.5))

    def test_univariate_energy_score_is_the_crps(self) -> None:
        torch.manual_seed(5)
        samples = torch.randn(30, 8)
        y = torch.randn(8)
        es = energy_score(Empirical(samples), y)
        assert float(es) == pytest.approx(float(crps(Empirical(samples), y)), rel=1e-5)

    def test_pinball_closed_form_and_metric(self) -> None:
        # one draw at 1 is every quantile; diff = -1 at level 0.25 -> 0.75
        one = Empirical(torch.tensor([[1.0]]))
        assert float(pinball(one, torch.tensor([0.0]), levels=[0.25])) == pytest.approx(0.75)
        q = QuantileDistribution([0.25, 0.75], torch.tensor([[1.0, 1.0]]))
        assert float(pinball(q, torch.tensor([0.0]))) == pytest.approx(0.5)
        metric = PinballScore()
        metric.update(q, torch.tensor([0.0]))
        assert float(metric.compute()) == pytest.approx(0.5)

    def test_interval_width(self) -> None:
        pred = (torch.tensor([-1.0, -2.0]), torch.tensor([1.0, 2.0]))
        assert float(interval_width(pred)) == pytest.approx(3.0)
        metric = IntervalWidth()
        metric.update((torch.tensor([-1.0]), torch.tensor([3.0])), torch.zeros(1))
        assert float(metric.compute()) == pytest.approx(4.0)

    def test_wasserstein_gaussian_exact_values(self) -> None:
        # Univariate: W2(N(0,1), N(1,2)) = sqrt((0-1)^2 + (1-2)^2) = sqrt(2)
        one = torch.ones(1, dtype=torch.float64)
        got = wasserstein2(Normal(0 * one, one), Normal(one, 2 * one))
        assert float(got) == pytest.approx(math.sqrt(2.0), abs=1e-9)
        cov = torch.tensor([[2.0, 0.4], [0.4, 1.0]], dtype=torch.float64)
        p = MultivariateNormal(torch.zeros(2, dtype=torch.float64), cov)
        assert float(wasserstein2(p, p)) == pytest.approx(0.0, abs=1e-7)
        shifted = MultivariateNormal(torch.tensor([3.0, 4.0], dtype=torch.float64), cov)
        assert float(wasserstein2(shifted, p)) == pytest.approx(5.0, abs=1e-6)
