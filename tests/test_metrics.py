"""
Tests for the metrics modules in torchregress.
"""

import numpy as np
import pytest
import torch

from torchregress.calibration import (
    bias,
    calibration_metrics_report,
    expected_calibration_error,
    marginal_calibration_error,
)
from torchregress.metrics.interval import (
    coverage,
    interval_metrics_report,
    interval_score,
)
from torchregress.metrics.ood import (
    entropy_score,
    kernel_density_score,
    mahalanobis_distance,
    ood_metrics_report,
    typicality_score,
)
from torchregress.metrics.point import (
    attenuation_factor,
    huber_loss,
    median_absolute_deviation,
    normalized_rmse,
    regression_metrics_report,
    trimmed_mean_squared_error,
)
from torchregress.metrics.utils import convert_to_tensor, validate_inputs


class TestMetricsUtils:
    """Test utility functions for metrics."""

    def test_convert_to_tensor(self):
        """Test conversion of different input types to torch tensors."""
        # Test numpy array conversion
        np_arr = np.array([1.0, 2.0, 3.0])
        tensor = convert_to_tensor(np_arr)
        assert isinstance(tensor, torch.Tensor)
        # TR-MET-14: numpy dtype is preserved (float64 stays float64)
        assert tensor.dtype == torch.float64
        assert torch.allclose(tensor, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))

        # Test list conversion
        lst = [4.0, 5.0, 6.0]
        tensor = convert_to_tensor(lst)
        assert isinstance(tensor, torch.Tensor)
        assert torch.allclose(tensor, torch.tensor([4.0, 5.0, 6.0]))

        # Test scalar conversion
        scalar = 7.0
        tensor = convert_to_tensor(scalar)
        assert isinstance(tensor, torch.Tensor)
        # TR-MET-14: python scalars become 0-dim tensors
        assert tensor.dim() == 0
        assert float(tensor) == 7.0

        # Test tensor passthrough
        original = torch.tensor([8.0, 9.0])
        tensor = convert_to_tensor(original)
        assert tensor is original

        # Test invalid input
        with pytest.raises(TypeError):
            convert_to_tensor("not convertible")

    def test_validate_inputs(self):
        """Test validation of input tensors."""
        # Valid inputs
        y_pred = torch.randn(10, 2)
        y_true = torch.randn(10, 2)
        validate_inputs(y_pred, y_true)  # Should not raise exception

        # Mismatched batch sizes
        y_pred_bad = torch.randn(11, 2)
        with pytest.raises(ValueError):
            validate_inputs(y_pred_bad, y_true)

        # Scalar inputs (should be rejected)
        with pytest.raises(ValueError):
            validate_inputs(torch.tensor(1.0), torch.tensor(2.0))

        # Test NaN/inf detection
        y_pred_nan = torch.tensor([1.0, float("nan"), 3.0])
        y_true_ok = torch.tensor([1.0, 2.0, 3.0])
        with pytest.raises(ValueError):
            validate_inputs(y_pred_nan, y_true_ok)

        y_pred_ok = torch.tensor([1.0, 2.0, 3.0])
        y_true_inf = torch.tensor([1.0, float("inf"), 3.0])
        with pytest.raises(ValueError):
            validate_inputs(y_pred_ok, y_true_inf)


class TestCalibrationMetrics:
    """Test calibration metrics."""

    def setup_method(self):
        """Setup test data."""
        torch.manual_seed(42)
        self.batch_size = 100
        self.n_samples = 20

        # Generate ground truth
        self.y_true = torch.randn(self.batch_size)

        # Generate quantiles
        self.q_levels = [0.1, 0.5, 0.9]
        self.y_pred_quantiles = {}
        for q in self.q_levels:
            offset = torch.randn(self.batch_size) * 0.1  # Add some noise for imperfect calibration
            self.y_pred_quantiles[q] = torch.quantile(self.y_true, q) + offset

        # Generate samples
        self.y_pred_samples = torch.randn(self.n_samples, self.batch_size)

    def test_expected_calibration_error(self):
        """Test expected calibration error metric."""
        result = expected_calibration_error(self.y_pred_quantiles, self.y_true)

        # Check output structure
        assert "mean_absolute_calibration_error" in result
        assert "root_mean_squared_calibration_error" in result
        assert "maximum_calibration_error" in result

        # Check values are reasonable
        assert 0 <= result["mean_absolute_calibration_error"] <= 1
        assert 0 <= result["root_mean_squared_calibration_error"] <= 1
        assert 0 <= result["maximum_calibration_error"] <= 1

        # Test with diagnostics
        result_diag = expected_calibration_error(
            self.y_pred_quantiles, self.y_true, return_diagnostics=True
        )
        assert "bin_errors" in result_diag
        assert "expected_proportions" in result_diag
        assert "actual_proportions" in result_diag

        # Test numpy inputs
        y_true_np = self.y_true.numpy()
        y_pred_q_np = {q: self.y_pred_quantiles[q].numpy() for q in self.y_pred_quantiles}
        result_np = expected_calibration_error(y_pred_q_np, y_true_np)
        assert isinstance(result_np["mean_absolute_calibration_error"], float)

    def test_marginal_calibration_error(self):
        """Test marginal calibration error metric."""
        result = marginal_calibration_error(self.y_pred_samples, self.y_true)

        # Check output structure
        assert "marginal_calibration_error" in result
        assert "root_mean_squared_mce" in result
        assert "maximum_marginal_calibration_error" in result

        # Check values are reasonable
        assert 0 <= result["marginal_calibration_error"] <= 1
        assert 0 <= result["root_mean_squared_mce"] <= 1
        assert 0 <= result["maximum_marginal_calibration_error"] <= 1

        # Test with diagnostics
        result_diag = marginal_calibration_error(
            self.y_pred_samples, self.y_true, return_diagnostics=True
        )
        assert "bin_centers" in result_diag
        assert "observed_cdf" in result_diag
        assert "predicted_cdf" in result_diag
        assert "abs_errors" in result_diag

        # Test numpy inputs
        y_true_np = self.y_true.numpy()
        y_pred_samples_np = self.y_pred_samples.numpy()
        result_np = marginal_calibration_error(y_pred_samples_np, y_true_np)
        assert isinstance(result_np["marginal_calibration_error"], float)

    def test_calibration_metrics_report(self):
        """Test comprehensive calibration report."""
        # Test with distribution
        from torch.distributions import Normal

        mean = torch.zeros(self.batch_size)
        std = torch.ones(self.batch_size)
        dist = Normal(mean, std)

        result = calibration_metrics_report(dist, self.y_true)
        assert len(result) > 0

        # Test with samples
        result = calibration_metrics_report(self.y_pred_samples, self.y_true)
        assert len(result) > 0

        # Test with quantiles
        result = calibration_metrics_report(None, self.y_true, self.y_pred_quantiles)
        assert len(result) > 0

        # Test with dictionary of distribution parameters
        dist_params = {"loc": mean, "scale": std}
        result = calibration_metrics_report(dist_params, self.y_true)
        assert len(result) > 0

        bias_val = bias(self.y_pred_quantiles[0.5], self.y_true)
        assert np.isfinite(bias_val)


class TestOODMetrics:
    """Test out-of-distribution detection metrics."""

    def setup_method(self):
        """Setup test data."""
        torch.manual_seed(42)
        self.batch_size = 100
        self.n_features = 5
        self.n_samples = 20

        # Generate feature data
        self.x_test = torch.randn(self.batch_size, self.n_features)
        self.x_ref = torch.randn(200, self.n_features)  # Reference set is larger

        # Generate distribution parameters
        self.mean = torch.zeros(self.n_features)
        # Pin dtype/device to ``self.x_test`` so the fixture doesn't implicitly
        # rely on the metric module handling dtype/device of input fixtures internally.
        self.cov = torch.eye(self.n_features, device=self.x_test.device, dtype=self.x_test.dtype)
        self.model_output = (torch.zeros(self.batch_size), torch.ones(self.batch_size))

        # Generate samples
        self.samples = torch.randn(self.n_samples, self.batch_size, 1)

    def test_mahalanobis_distance(self):
        """Test Mahalanobis distance metric."""
        # Test basic calculation
        md = mahalanobis_distance(self.x_test, self.mean, self.cov)
        assert isinstance(md, torch.Tensor)
        assert md.shape[0] == self.batch_size
        assert torch.all(md >= 0)

        # Test with reductions
        md_mean = mahalanobis_distance(self.x_test, self.mean, self.cov, reduction="mean")
        assert isinstance(md_mean, torch.Tensor)
        assert md_mean.ndim == 0

        md_sum = mahalanobis_distance(self.x_test, self.mean, self.cov, reduction="sum")
        assert isinstance(md_sum, torch.Tensor)
        assert md_sum.ndim == 0

        # Test with singular covariance matrix
        singular_cov = torch.ones((self.n_features, self.n_features))
        md_singular = mahalanobis_distance(self.x_test, self.mean, singular_cov)
        assert isinstance(md_singular, torch.Tensor)
        assert md_singular.shape[0] == self.batch_size

    def test_typicality_score(self):
        """Test typicality score metric."""
        # Test with tuple input (mean, var)
        ts = typicality_score(self.model_output, self.x_test)
        assert isinstance(ts, torch.Tensor)
        assert ts.shape[0] == self.batch_size

        # Test with dictionary input
        model_dict = {"mean": self.model_output[0], "variance": self.model_output[1]}
        ts_dict = typicality_score(model_dict, self.x_test)
        assert isinstance(ts_dict, torch.Tensor)
        assert ts_dict.shape[0] == self.batch_size

        # Test with reductions
        ts_mean = typicality_score(self.model_output, self.x_test, reduction="mean")
        assert isinstance(ts_mean, torch.Tensor)
        assert ts_mean.ndim == 0

        # Test with invalid input
        with pytest.raises(ValueError):
            typicality_score(torch.randn(10), self.x_test)

    def test_entropy_score(self):
        """Test entropy score metric."""
        # Test basic calculation
        es = entropy_score(self.samples)
        assert isinstance(es, torch.Tensor)
        assert es.shape[0] == self.batch_size
        assert torch.all(es >= 0)

        # Test with reductions
        es_mean = entropy_score(self.samples, reduction="mean")
        assert isinstance(es_mean, torch.Tensor)
        assert es_mean.ndim == 0

        es_sum = entropy_score(self.samples, reduction="sum")
        assert isinstance(es_sum, torch.Tensor)
        assert es_sum.ndim == 0

    def test_kernel_density_blocked_matches_single_block(self, monkeypatch):
        from torchregress.metrics import ood

        g = torch.Generator().manual_seed(0)
        xt = torch.randn(37, 4, generator=g)
        xr = torch.randn(29, 4, generator=g)
        ref = kernel_density_score(xt, xr, bandwidth=0.7)
        metric = ood.KernelDensityScore(bandwidth=0.7)
        metric.update(xt, xr)
        monkeypatch.setattr(ood, "_BLOCK_ELEMS", 29 * 5)  # 5 rows per block
        torch.testing.assert_close(kernel_density_score(xt, xr, bandwidth=0.7), ref, rtol=0, atol=0)
        metric_b = ood.KernelDensityScore(bandwidth=0.7)
        metric_b.update(xt, xr)
        torch.testing.assert_close(metric_b.compute(), metric.compute(), rtol=0, atol=0)
        monkeypatch.setattr(ood, "_BLOCK_ELEMS", 1)  # one row per block
        torch.testing.assert_close(kernel_density_score(xt, xr, bandwidth=0.7), ref, rtol=0, atol=0)

    def test_kernel_density_score(self):
        """Test kernel density score metric."""
        # Test basic calculation
        kd = kernel_density_score(self.x_test, self.x_ref)
        assert isinstance(kd, torch.Tensor)
        assert kd.shape[0] == self.batch_size
        assert torch.all((kd >= 0) & (kd <= 1))

        # Test with different bandwidth
        kd_bw = kernel_density_score(self.x_test, self.x_ref, bandwidth=0.5)
        assert isinstance(kd_bw, torch.Tensor)
        assert kd_bw.shape[0] == self.batch_size

        # Test with reductions
        kd_mean = kernel_density_score(self.x_test, self.x_ref, reduction="mean")
        assert isinstance(kd_mean, torch.Tensor)
        assert kd_mean.ndim == 0

    def test_ood_metrics_report(self):
        """Test comprehensive OOD metrics report."""
        # Test with all inputs
        result = ood_metrics_report(
            model_output=self.model_output,
            x_test=self.x_test,
            x_reference=self.x_ref,
            mean=self.mean,
            cov=self.cov,
            samples=self.samples,
        )

        assert "mahalanobis_distance" in result
        assert "typicality_score" in result
        assert "kernel_density" in result
        assert "entropy" in result

        # Test with partial inputs
        result_partial = ood_metrics_report(model_output=self.model_output, x_test=self.x_test)

        assert "typicality_score" in result_partial
        assert "mahalanobis_distance" not in result_partial


class TestPointMetrics:
    """Test point prediction metrics."""

    def setup_method(self):
        """Setup test data."""
        torch.manual_seed(42)
        self.batch_size = 100
        self.n_features = 2

        # Generate prediction and ground truth data
        self.y_pred = torch.randn(self.batch_size, self.n_features)
        self.y_true = torch.randn(self.batch_size, self.n_features)

        # Generate sample weights
        self.sample_weight = torch.ones(self.batch_size)

    def test_robust_metrics(self):
        """Test robust regression metrics."""
        # Test huber loss
        huber = huber_loss(self.y_pred, self.y_true)
        assert huber > 0

        # Test trimmed MSE
        tmse = trimmed_mean_squared_error(self.y_pred, self.y_true)
        assert tmse > 0

        # Test MAD
        mad = median_absolute_deviation(self.y_pred, self.y_true)
        assert mad > 0

    def test_normalized_metrics(self):
        """Test normalized regression metrics."""
        # Test normalized RMSE
        nrmse = normalized_rmse(self.y_pred, self.y_true)
        assert nrmse > 0

        # Test with different normalizations
        nrmse_range = normalized_rmse(self.y_pred, self.y_true, normalization="range")
        assert nrmse_range > 0

        nrmse_mean = normalized_rmse(self.y_pred, self.y_true, normalization="mean")
        assert nrmse_mean > 0

        nrmse_iqr = normalized_rmse(self.y_pred, self.y_true, normalization="iqr")
        assert nrmse_iqr > 0

    def test_comprehensive_report(self):
        """Test comprehensive regression metrics report."""
        # Test basic report
        report = regression_metrics_report(self.y_pred, self.y_true)

        # Check basic metrics
        assert "mse" in report
        assert "rmse" in report
        assert "mae" in report
        assert "r2" in report

        # Check robust metrics
        assert "huber_loss" in report
        assert "mad" in report
        assert all(isinstance(v, float) for v in report.values())

        # Check outlier metrics
        assert "outlier_fraction" in report


class TestIntervalMetrics:
    """Test prediction interval metrics."""

    def setup_method(self):
        """Setup test data."""
        torch.manual_seed(42)
        self.batch_size = 100

        # Generate ground truth
        self.y_true = torch.randn(self.batch_size)

        # Generate prediction intervals
        self.lower = self.y_true - 1 - 0.2 * torch.rand(self.batch_size)
        self.upper = self.y_true + 1 + 0.2 * torch.rand(self.batch_size)

        # Create predictions dictionary for multiple models
        self.predictions = {
            "model1": (self.lower, self.upper),
            "model2": (self.lower - 0.5, self.upper + 0.5),
        }

    def test_interval_score(self):
        """Test interval score (Winkler score) metric."""
        score = interval_score((self.lower, self.upper), self.y_true)
        assert score > 0
        per_row = interval_score((self.lower, self.upper), self.y_true, reduction="none")
        assert per_row.shape == self.y_true.shape
        with pytest.raises(ValueError):
            interval_score((self.upper, self.lower), self.y_true)  # Swapped bounds

    def test_coverage(self):
        """Test empirical interval coverage."""
        value = coverage((self.lower, self.upper), self.y_true)
        assert float(value) == 1.0
        shifted = coverage((self.lower + 5.0, self.upper + 5.0), self.y_true)
        assert 0.0 <= float(shifted) < 1.0

    def test_interval_metrics_report(self):
        """Test comprehensive interval metrics report."""
        report = interval_metrics_report(self.predictions, self.y_true)

        assert "model1" in report
        assert "model2" in report
        assert set(report["model1"]) == {"interval_score", "coverage", "interval_width"}


class TestAttenuationFactor:
    def test_attenuation_factor_is_one_for_identity(self):
        y_true = torch.linspace(-2.0, 2.0, 16)
        y_pred = y_true.clone()
        lam = attenuation_factor(y_pred, y_true)
        assert float(lam) == pytest.approx(1.0, abs=1.0e-6)

    def test_attenuation_factor_detects_compression(self):
        y_true = torch.linspace(-2.0, 2.0, 32)
        y_pred = 0.6 * y_true + 0.2
        lam = attenuation_factor(y_pred, y_true)
        assert float(lam) == pytest.approx(0.6, rel=1.0e-3)


if __name__ == "__main__":
    pytest.main(["-v"])
