"""Tests of the delayed-label residual adapter and the weighted conformal regression adapter."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.distributions import Gamma, Independent, Normal, Poisson

from torchregress.conformal import SplitConformal
from torchregress.distributions import interval
from torchregress.prediction import PredictiveBatch
from torchregress.test_time.cosa import DelayedLabelResidualAdapter
from torchregress.test_time.ot_conformal import WeightedConformalRegressionAdapter


def _normal(mean: float, std: float, n: int) -> Normal:
    return Normal(torch.full((n,), mean), torch.full((n,), std))


def test_delayed_label_residual_adapter_point_correction() -> None:
    adapter = DelayedLabelResidualAdapter(ema_beta=1.0)
    base = _normal(1.0, 1.0, 5)

    # 1. Before any labels the call returns the prediction unchanged (a new Normal).
    before = adapter(base)
    assert type(before) is Normal and before is not base
    torch.testing.assert_close(before.mean, base.mean)
    torch.testing.assert_close(before.stddev, base.stddev)

    # 2. Labels: target 3.0, predicted mean 1.0 (error +2.0); ema_beta=1 keeps the batch.
    assert adapter.update(base, y=torch.full((5,), 3.0)) is adapter
    assert adapter.residual_mean_ is not None
    torch.testing.assert_close(adapter.residual_mean_, torch.tensor(2.0))

    # 3. Later predictions are shifted by +2.0, in their own family.
    out = adapter(base)
    assert type(out) is Normal
    torch.testing.assert_close(out.mean, torch.full((5,), 3.0))

    # 4. Point predictions are shifted too.
    torch.testing.assert_close(adapter(torch.ones(5)), torch.full((5,), 3.0))


def test_delayed_label_residual_adapter_variance_inflation() -> None:
    adapter = DelayedLabelResidualAdapter(ema_beta=1.0, scale_ema_beta=1.0)
    base = _normal(0.0, 1.0, 10)
    y = torch.tensor([2.0, -2.0] * 5)  # mean 0, std 2 against a unit predicted std
    adapter.update(base, y=y)

    # residual 0, z^2 = (y / 1)^2 = 4, so the inflation is 4 and the std doubles.
    assert adapter.variance_inflation_ is not None
    torch.testing.assert_close(adapter.variance_inflation_, torch.tensor(4.0))
    out = adapter(base)
    torch.testing.assert_close(out.stddev, torch.full((10,), 2.0))
    lo, hi = interval(out, 0.05)
    base_lo, base_hi = interval(base, 0.05)
    torch.testing.assert_close(hi - lo, 2.0 * (base_hi - base_lo))


def test_delayed_label_residual_adapter_update_without_labels_changes_nothing() -> None:
    adapter = DelayedLabelResidualAdapter(ema_beta=1.0)
    base = _normal(0.0, 1.0, 4)
    adapter.update(base, y=torch.ones(4))
    state = (adapter.residual_mean_, adapter.variance_inflation_)
    assert adapter.update(base, x=torch.randn(4, 3)) is adapter
    assert (adapter.residual_mean_, adapter.variance_inflation_) == state


def test_delayed_label_residual_adapter_ema_and_fit_reset() -> None:
    adapter = DelayedLabelResidualAdapter(ema_beta=0.5)
    base = _normal(0.0, 1.0, 4)
    adapter.update(base, y=torch.full((4,), 2.0))  # first batch: the average starts at 2
    adapter.update(base, y=torch.full((4,), 4.0))  # 0.5 * 2 + 0.5 * 4
    torch.testing.assert_close(adapter.residual_mean_, torch.tensor(3.0))
    adapter.fit(base, torch.full((4,), -1.0))  # fit starts over
    torch.testing.assert_close(adapter.residual_mean_, torch.tensor(-1.0))


def test_delayed_label_residual_adapter_vector_targets_and_other_families() -> None:
    adapter = DelayedLabelResidualAdapter(ema_beta=1.0, scale_ema_beta=1.0)
    loc = torch.zeros(6, 2)
    joint = Independent(Normal(loc, torch.ones(6, 2)), 1)
    y = torch.tensor([[1.0, -1.0]]).repeat(6, 1)
    adapter.update(joint, y=y)
    torch.testing.assert_close(adapter.residual_mean_, torch.tensor([1.0, -1.0]))
    out = adapter(joint)
    assert isinstance(out, Independent)
    torch.testing.assert_close(out.mean, y)

    # A family without a location-scale form keeps its mean and variance through the map.
    gamma = Gamma(torch.full((4,), 2.0), torch.ones(4))  # mean 2, variance 2
    adapter = DelayedLabelResidualAdapter(ema_beta=1.0, scale_ema_beta=1.0)
    adapter.update(gamma, y=torch.full((4,), 3.0))  # residual 1, z^2 = 1 / 2
    out = adapter(gamma)
    torch.testing.assert_close(out.mean, torch.full((4,), 3.0))
    torch.testing.assert_close(out.variance, torch.full((4,), 1.0))


def test_delayed_label_residual_adapter_errors() -> None:
    with pytest.raises(ValueError, match="ema_beta"):
        DelayedLabelResidualAdapter(ema_beta=0.0)
    with pytest.raises(ValueError, match="scale_ema_beta"):
        DelayedLabelResidualAdapter(scale_ema_beta=1.5)
    adapter = DelayedLabelResidualAdapter()
    with pytest.raises(ValueError, match="y has shape"):
        adapter.update(_normal(0.0, 1.0, 4), y=torch.zeros(4, 1))
    with pytest.raises(TypeError, match="continuous"):
        adapter(Poisson(torch.ones(3)))
    with pytest.raises(ValueError, match="one row per batch element"):
        adapter.fit(Normal(torch.tensor(0.0), torch.tensor(1.0)), torch.tensor(1.0))


def test_delayed_label_residual_adapter_rows_feed_the_guard() -> None:
    torch.manual_seed(0)
    n = 40
    mean = torch.randn(n)
    base = Normal(mean, torch.ones(n))
    y = mean + 0.5 + torch.randn(n)
    adapter = DelayedLabelResidualAdapter().fit(base, y)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal(alpha=0.2).fit(adapter(base), y)
    # Rows learned from later are guarded too, and fresh rows are fine.
    mean2 = torch.randn(n)
    base2, y2 = Normal(mean2, torch.ones(n)), mean2 + torch.randn(n)
    adapter.update(base2, y=y2)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal(alpha=0.2).fit(adapter(base2), y2)
    mean3 = torch.randn(n)
    SplitConformal(alpha=0.2).fit(adapter(Normal(mean3, torch.ones(n))), mean3 + torch.randn(n))


def test_delayed_label_residual_adapter_cross_fit() -> None:
    torch.manual_seed(1)
    n = 60
    mean = torch.randn(n)
    base, y = Normal(mean, torch.ones(n)), mean + 0.3 + torch.randn(n)
    adapter = DelayedLabelResidualAdapter(ema_beta=1.0).fit(base, y)
    # Fitted once: cv= refits it without each fold.
    cp = SplitConformal(alpha=0.2).fit(adapter(base), y, cv=3)
    lo, hi = interval(cp(adapter(base)))
    assert bool((lo < hi).all())
    # Updated after its fit: its state no longer follows from a refit, so cv= refuses.
    adapter.update(base, y=y)
    with pytest.raises(ValueError, match="keeps no record of its fit"):
        SplitConformal(alpha=0.2).fit(adapter(base), y, cv=3)


def test_weighted_conformal_regression_adapter_basics() -> None:
    # Set seed
    torch.manual_seed(0)
    np.random.seed(0)

    X_cal = np.random.normal(0, 1, size=(100, 2))
    X_tgt = np.random.normal(1, 1, size=(80, 2))

    y_cal = np.random.normal(0, 0.5, size=(100, 1))
    y_pred_cal = np.zeros_like(y_cal)

    adapter = WeightedConformalRegressionAdapter(alpha=0.1)
    adapter.calibrate(y_pred_cal, y_cal, X_cal, X_tgt)

    # Verify classifier and weights are estimated
    assert adapter.classifier is not None
    assert adapter.w_cal_ is not None
    assert adapter.w_cal_.shape == (100,)
    assert torch.all(adapter.w_cal_ > 0)

    # Predict intervals for query points
    X_test = np.random.normal(0.5, 1, size=(10, 2))
    y_pred_test = np.zeros((10, 1))

    lower, upper = adapter.predict_interval(y_pred_test, X_test)
    assert isinstance(lower, torch.Tensor)
    assert isinstance(upper, torch.Tensor)
    assert lower.shape == (10, 1)
    assert upper.shape == (10, 1)
    assert torch.all(lower < upper)


def test_weighted_conformal_regression_adapter_difficulty_adaptive() -> None:
    X_cal = torch.randn(50, 2)
    X_tgt = torch.randn(40, 2) + 0.5

    y_cal = torch.randn(50, 1) * 0.2
    # Define predictive batch with varying standard deviations
    std_cal = torch.ones(50, 1) * 0.5
    std_cal[:25] = 2.0  # varying difficulty
    y_pred_cal = PredictiveBatch(mean=torch.zeros(50, 1), std=std_cal)

    adapter = WeightedConformalRegressionAdapter(alpha=0.1)
    adapter.calibrate(y_pred_cal, y_cal, X_cal, X_tgt)

    # Predict with varying std on test set
    x_single = torch.randn(1, 2)
    X_test = x_single.repeat(5, 1)  # Identical features to ensure same density ratios
    std_test = torch.tensor([[0.1], [1.0], [2.0], [0.5], [1.5]])
    y_pred_test = PredictiveBatch(mean=torch.zeros(5, 1), std=std_test)

    lower, upper = adapter.predict_interval(y_pred_test, X_test)
    assert torch.is_tensor(lower)
    assert torch.is_tensor(upper)

    widths = upper - lower
    # Widths should scale exactly with std_test because scores were normalized by std
    np.testing.assert_allclose(
        (widths / std_test).numpy(), (widths[0] / std_test[0]).item(), rtol=1e-3
    )
