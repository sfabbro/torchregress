"""Tests for the causal streaming evaluation harness."""

from __future__ import annotations

from typing import Any, Optional

import pytest
import torch
from torch.distributions import Distribution, Normal

from torchregress.calibration import VarianceTemperatureScaler
from torchregress.distributions import Empirical
from torchregress.test_time import DelayedLabelResidualAdapter
from torchregress.test_time.benchmark import CausalTTAHarness


def _model(x: torch.Tensor) -> Normal:
    """Predicts y = 2 x with unit std."""
    return Normal(2.0 * x.reshape(-1), torch.ones(len(x)))


class RecordingAdapter:
    """Returns its input and records every update."""

    def __init__(self) -> None:
        self.calls = 0
        self.unlabelled: list[torch.Tensor] = []
        self.labelled: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __call__(self, dist: Distribution) -> Distribution:
        self.calls += 1
        return dist

    def update(
        self, dist: Distribution, x: Optional[torch.Tensor] = None, y: Any = None
    ) -> RecordingAdapter:
        assert isinstance(dist, Normal) and x is not None
        if y is None:
            self.unlabelled.append(x)
        else:
            self.labelled.append((x, y))
        return self


def _stream() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.arange(10, dtype=torch.float32).reshape(-1, 1)
    return x, 2.0 * x.reshape(-1) + 0.1  # the model is off by -0.1


def test_harness_immediate_feedback() -> None:
    adapter = RecordingAdapter()
    x, y = _stream()
    scores = CausalTTAHarness(delay=0, alpha=0.1).evaluate(
        _model, x, y, adapter=adapter, batch_size=2
    )

    assert adapter.calls == 5
    # delay=0: each batch's labels arrive right after it is predicted.
    assert len(adapter.unlabelled) == 5 and len(adapter.labelled) == 5
    torch.testing.assert_close(adapter.unlabelled[0], torch.tensor([[0.0], [1.0]]))
    torch.testing.assert_close(adapter.labelled[0][0], torch.tensor([[0.0], [1.0]]))
    torch.testing.assert_close(adapter.labelled[0][1], torch.tensor([0.1, 2.1]))

    assert scores["RMSE"] == pytest.approx(0.1, abs=1e-5)
    assert scores["MAE"] == pytest.approx(0.1, abs=1e-5)
    assert scores["coverage"] == 1.0
    assert scores["mean_width"] == pytest.approx(2.0 * 1.6448536269514722, abs=1e-5)
    assert scores["winkler_score"] == pytest.approx(scores["mean_width"], abs=1e-6)
    nll = 0.5 * torch.log(torch.tensor(2.0 * torch.pi)) + 0.5 * 0.1**2
    assert scores["NLL"] == pytest.approx(float(nll), abs=1e-5)


def test_harness_delayed_feedback() -> None:
    adapter = RecordingAdapter()
    x, y = _stream()
    CausalTTAHarness(delay=2, alpha=0.05).evaluate(_model, x, y, adapter=adapter, batch_size=2)
    # Batch t's labels arrive after batch t + 2 is predicted: batches 0, 1 and 2 of five.
    assert len(adapter.unlabelled) == 5
    assert [b[0].reshape(-1).tolist() for b in adapter.labelled] == [[0, 1], [2, 3], [4, 5]]


@pytest.mark.parametrize("delay", [-1, None])
def test_harness_unlabelled_adaptation(delay: Optional[int]) -> None:
    adapter = RecordingAdapter()
    x, y = _stream()
    CausalTTAHarness(delay=delay).evaluate(_model, x, y, adapter=adapter, batch_size=2)
    assert len(adapter.unlabelled) == 5 and not adapter.labelled


def test_harness_scores_the_model_and_static_post_hoc_objects() -> None:
    torch.manual_seed(0)
    x, y = _stream()
    harness = CausalTTAHarness(delay=0)
    static = harness.evaluate(_model, x, y, batch_size=3)
    assert static == harness.evaluate(_model, x, y, adapter=RecordingAdapter(), batch_size=3)
    # A fitted calibrator has no update: it is scored as it is.
    scaler = VarianceTemperatureScaler().fit(_model(x), y + 0.5 * torch.randn(10))
    scored = harness.evaluate(_model, x, y, adapter=scaler, batch_size=3)
    assert scored["RMSE"] == pytest.approx(static["RMSE"])
    assert scored["mean_width"] != pytest.approx(static["mean_width"])


def test_harness_learns_from_delayed_labels() -> None:
    torch.manual_seed(0)
    x = torch.randn(300, 1)
    y = 2.0 * x.reshape(-1) + 1.0 + 0.1 * torch.randn(300)
    harness = CausalTTAHarness(delay=1)
    static = harness.evaluate(_model, x, y, batch_size=30)
    adapted = harness.evaluate(
        _model, x, y, adapter=DelayedLabelResidualAdapter(ema_beta=0.5), batch_size=30
    )
    assert adapted["RMSE"] < 0.5 * static["RMSE"]
    assert adapted["NLL"] < static["NLL"]


def test_harness_takes_lists_of_batches() -> None:
    x, y = _stream()
    harness = CausalTTAHarness(delay=0)
    listed = harness.evaluate(_model, list(x.split(4)), list(y.split(4)))
    assert listed == harness.evaluate(_model, x, y, batch_size=4)
    with pytest.raises(TypeError, match="list of batches"):
        harness.evaluate(_model, list(x.split(4)), y)
    with pytest.raises(TypeError, match="cannot be a list"):
        harness.evaluate(_model, x, list(y.split(4)))


def test_harness_leaves_out_nll_without_a_density() -> None:
    def draws(x: torch.Tensor) -> Empirical:
        return Empirical(2.0 * x.reshape(1, -1) + torch.randn(64, len(x)))

    scores = CausalTTAHarness().evaluate(draws, *_stream(), batch_size=5)
    assert "NLL" not in scores and set(scores) >= {"RMSE", "coverage", "winkler_score"}


def test_harness_errors() -> None:
    with pytest.raises(ValueError, match="alpha must be in"):
        CausalTTAHarness(alpha=0.0)
    with pytest.raises(ValueError, match="alpha must be in"):
        CausalTTAHarness(alpha=1.0)
    harness = CausalTTAHarness()
    x, y = _stream()
    with pytest.raises(ValueError, match="batch_size"):
        harness.evaluate(_model, x, y, batch_size=0)
    with pytest.raises(ValueError, match="10 rows and stream_y 9"):
        harness.evaluate(_model, x, y[:9])
    with pytest.raises(ValueError, match="empty"):
        harness.evaluate(_model, x[:0], y[:0])
