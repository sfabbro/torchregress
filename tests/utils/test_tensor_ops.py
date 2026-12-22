"""
Unit tests for torchregress.utils.tensor_ops.
"""

from __future__ import annotations

import math

import pytest
import torch

from torchregress.utils.tensor_ops import (
    apply_mask,
    calculate_gaussian_nll,
    calculate_propagated_variance,
    compute_model_gradients,
    prepare_cross_covariance,
    prepare_model_input_for_gradients,
)

# ═══════════════════════════════════════════════════════════════════════════════
# apply_mask
# ═══════════════════════════════════════════════════════════════════════════════


class TestApplyMask:
    def test_no_mask_returns_original(self) -> None:
        """None mask returns original tensor."""
        x = torch.tensor([1.0, 2.0, 3.0])
        result = apply_mask(x, None)
        assert result is x

    def test_with_mask_zeros_masked(self) -> None:
        """Masked positions are set to zero."""
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        mask = torch.tensor([True, False, True, False])
        result = apply_mask(x, mask)
        expected = torch.tensor([1.0, 0.0, 3.0, 0.0])
        assert torch.equal(result, expected)

    def test_all_false_mask(self) -> None:
        """All-false mask zeros everything."""
        x = torch.tensor([1.0, 2.0, 3.0])
        mask = torch.tensor([False, False, False])
        result = apply_mask(x, mask)
        assert torch.equal(result, torch.zeros(3))


# ═══════════════════════════════════════════════════════════════════════════════
# prepare_cross_covariance
# ═══════════════════════════════════════════════════════════════════════════════


class TestPrepareCrossCovariance:
    def test_none_returns_zeros(self) -> None:
        """None returns zero matrix of correct shape."""
        result = prepare_cross_covariance(None, n_dims_x=3, n_dims_y=2, device=torch.device("cpu"))  # type: ignore[arg-type]
        assert result.shape == (2, 3)
        assert torch.equal(result, torch.zeros(2, 3))

    def test_correct_shape(self) -> None:
        """Correct-shape tensor returned as-is."""
        cov = torch.randn(2, 3)
        result = prepare_cross_covariance(cov, n_dims_x=3, n_dims_y=2, device=torch.device("cpu"))
        assert result.shape == (2, 3)
        assert torch.equal(result, cov.to(dtype=torch.float32))

    def test_with_dtype(self) -> None:
        """dtype is applied to the result."""
        cov = torch.randn(2, 3, dtype=torch.float64)
        result = prepare_cross_covariance(
            cov, n_dims_x=3, n_dims_y=2, device=torch.device("cpu"), dtype=torch.float32
        )
        assert result.dtype == torch.float32

    def test_wrong_shape_raises(self) -> None:
        """Wrong shape raises ValueError."""
        cov = torch.randn(2, 3)  # shape (2,3) ≠ required (3,2)
        with pytest.raises(ValueError, match="doesn't match required shape"):
            prepare_cross_covariance(cov, n_dims_x=2, n_dims_y=3, device=torch.device("cpu"))

    def test_type_error(self) -> None:
        """Non-tensor raises TypeError."""
        with pytest.raises(TypeError, match="Cross-covariance must be a tensor"):
            prepare_cross_covariance("bad", n_dims_x=2, n_dims_y=2, device=torch.device("cpu"))  # type: ignore[arg-type]


# ═══════════════════════════════════════════════════════════════════════════════
# prepare_model_input_for_gradients
# ═══════════════════════════════════════════════════════════════════════════════


class TestPrepareModelInputForGradients:
    def test_already_requires_grad(self) -> None:
        """Input that already requires grad is returned as-is."""
        x = torch.randn(4, 3, requires_grad=True)
        result = prepare_model_input_for_gradients(x)
        assert result is x

    def test_no_requires_grad(self) -> None:
        """Input without grad gets requires_grad=True via clone."""
        x = torch.randn(4, 3)
        result = prepare_model_input_for_gradients(x)
        assert result.requires_grad
        assert result is not x
        assert torch.equal(result, x)


# ═══════════════════════════════════════════════════════════════════════════════
# compute_model_gradients
# ═══════════════════════════════════════════════════════════════════════════════


class TestComputeModelGradients:
    def test_single_output(self) -> None:
        """Single output returns Jacobian of shape [batch, 1, n_features]."""
        x = torch.randn(4, 3, requires_grad=True)
        # Simple linear function
        w = torch.tensor([1.0, 2.0, 3.0])
        y_pred = (x * w).sum(dim=1, keepdim=True)
        grads = compute_model_gradients(y_pred, x, n_features_y=1)
        assert grads.shape == (4, 1, 3)

    def test_single_output_correct_gradient(self) -> None:
        """Gradient matches analytical for linear function."""
        x = torch.randn(2, 3, requires_grad=True)
        w = torch.tensor([1.0, 2.0, 3.0])
        y_pred = (x * w).sum(dim=1, keepdim=True)
        grads = compute_model_gradients(y_pred, x, n_features_y=1)
        assert grads.shape == (2, 1, 3)
        # Gradient of w·x is w for each sample
        assert torch.allclose(grads[0, 0], w)

    def test_multi_output(self) -> None:
        """Multi-output returns Jacobian of shape [batch, n_features_y, n_features_x]."""
        x = torch.randn(4, 3, requires_grad=True)
        # Simple linear function with 2 outputs
        model = torch.nn.Linear(3, 2)
        y_pred = model(x)
        grads = compute_model_gradients(y_pred, x, n_features_y=2)
        assert grads.shape == (4, 2, 3)


# ═══════════════════════════════════════════════════════════════════════════════
# calculate_gaussian_nll
# ═══════════════════════════════════════════════════════════════════════════════


class TestCalculateGaussianNLL:
    def test_empty_residuals(self) -> None:
        """Empty residuals return empty tensor."""
        residuals = torch.empty(0, 2)
        var = torch.ones(0, 2)
        result = calculate_gaussian_nll(residuals, var)
        assert result.numel() == 0

    def test_diagonal(self) -> None:
        """Diagonal covariance case computes sum of per-dim NLLs."""
        residuals = torch.tensor([[1.0, 0.0]])
        var = torch.tensor([[1.0, 1.0]])
        result = calculate_gaussian_nll(residuals, var)
        # NLL = 0.5 * (log(1) + 1^2/1 + log(1) + 0^2/1) + log(2π) = 0.5*(0+1+0+0) + 0.5*2*log(2π)
        expected = 0.5 + math.log(2 * math.pi)
        assert float(result.item()) == pytest.approx(expected)

    def test_diagonal_batch(self) -> None:
        """Batch of residuals with diagonal variance."""
        residuals = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        var = torch.tensor([[1.0, 1.0], [2.0, 1.0]])
        result = calculate_gaussian_nll(residuals, var)
        assert result.shape == (2,)
        assert torch.isfinite(result).all()

    def test_full_covariance(self) -> None:
        """Full covariance case uses MultivariateNormal."""
        residuals = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        # INPUT builder: pin ``torch.eye`` to ``residuals`` so the fixture doesn't
        # implicitly rely on the function module handling dtype/device of input
        # fixtures internally.
        var = torch.stack(
            [
                torch.eye(2, device=residuals.device, dtype=residuals.dtype),
                2 * torch.eye(2, device=residuals.device, dtype=residuals.dtype),
            ]
        )
        result = calculate_gaussian_nll(residuals, var)
        assert result.shape == (2,)
        assert torch.isfinite(result).all()
        assert float(result[0].item()) != float(result[1].item())

    def test_zero_residual_returns_log_det_term(self) -> None:
        """Zero residual gives only the log|Σ| + const term (full covariance input)."""
        residuals = torch.zeros(1, 2)
        var = torch.stack([2.0 * torch.eye(2, device=residuals.device, dtype=residuals.dtype)] * 2)
        result = calculate_gaussian_nll(residuals, var)
        assert torch.isfinite(result).all()

    def test_mismatched_var_shape_raises(self) -> None:
        """A [D, D] var against [B, D] residuals is rejected (TR-LOSS-39)."""
        residuals = torch.zeros(1, 2)
        var = 2.0 * torch.eye(2, device=residuals.device, dtype=residuals.dtype)
        with pytest.raises(AssertionError, match="calculate_gaussian_nll supports"):
            calculate_gaussian_nll(residuals, var)


# ═══════════════════════════════════════════════════════════════════════════════
# calculate_propagated_variance
# ═══════════════════════════════════════════════════════════════════════════════


class TestCalculatePropagatedVariance:
    def test_basic(self) -> None:
        """grad @ sigma_x @ grad^T."""
        # No co-built tensor precedes ``grad`` here — fall back to legacy
        # device/dtype so the fixture doesn't implicitly rely on the
        # function module's defaults.
        grad = torch.eye(2, device=torch.device("cpu"), dtype=torch.get_default_dtype()).unsqueeze(
            0
        )  # [1, 2, 2]
        sigma_x = torch.eye(2, device=grad.device, dtype=grad.dtype)
        result = calculate_propagated_variance(grad, sigma_x)
        assert result.shape == (1, 2, 2)
        assert torch.allclose(
            result, torch.eye(2, device=result.device, dtype=result.dtype).unsqueeze(0)
        )

    def test_with_sigma_y(self) -> None:
        """Adds sigma_y to propagated variance."""
        grad = torch.eye(2, device=torch.device("cpu"), dtype=torch.get_default_dtype()).unsqueeze(
            0
        )
        sigma_x = torch.eye(2, device=grad.device, dtype=grad.dtype)
        sigma_y = torch.eye(2, device=grad.device, dtype=grad.dtype).unsqueeze(0)
        result = calculate_propagated_variance(grad, sigma_x, sigma_y=sigma_y)
        assert torch.allclose(
            result,
            2 * torch.eye(2, device=result.device, dtype=result.dtype).unsqueeze(0),
        )

    def test_with_sigma_xy(self) -> None:
        """Subtracts cross-covariance terms."""
        grad = torch.eye(2, device=torch.device("cpu"), dtype=torch.get_default_dtype()).unsqueeze(
            0
        )
        sigma_x = torch.eye(2, device=grad.device, dtype=grad.dtype)
        sigma_xy = torch.eye(2, device=grad.device, dtype=grad.dtype).unsqueeze(0)
        result = calculate_propagated_variance(grad, sigma_x, sigma_xy=sigma_xy)
        # grad @ sigma_x @ grad^T - grad @ sigma_xy^T - sigma_xy @ grad^T
        # = I - I - I = -I
        assert torch.allclose(
            result, -torch.eye(2, device=result.device, dtype=result.dtype).unsqueeze(0)
        )

    def test_batch(self) -> None:
        """Batch of gradients."""
        grad = (
            torch.eye(2, device=torch.device("cpu"), dtype=torch.get_default_dtype())
            .unsqueeze(0)
            .expand(4, -1, -1)
        )
        sigma_x = torch.eye(2, device=grad.device, dtype=grad.dtype)
        result = calculate_propagated_variance(grad, sigma_x)
        assert result.shape == (4, 2, 2)

    def test_all_null(self) -> None:
        """All optional noise sources provided."""
        grad = torch.tensor([[[1.0, 0.0]]])  # [1, 1, 2]
        sigma_x = 2.0 * torch.eye(2, device=grad.device, dtype=grad.dtype)
        sigma_y = torch.tensor([[[0.5]]])
        sigma_xy = torch.tensor([[[1.0, 0.0]]])
        result = calculate_propagated_variance(grad, sigma_x, sigma_y=sigma_y, sigma_xy=sigma_xy)
        assert result.shape == (1, 1, 1)
        assert torch.isfinite(result).all()
