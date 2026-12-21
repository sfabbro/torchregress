"""
Unit tests for the ShiftFactoredPredictiveTransport protocol: fit, update and call.

The label-shift behaviour (prior recovery, no collapse past the source range) is in
``test_transport.py``; this file covers the protocol, the input families, error
handling, composition with conformal predictors and the PPI helper.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal

from torchregress.conformal import CQR
from torchregress.distributions import Histogram, interval
from torchregress.experimental.transport import (
    ShiftFactoredPredictiveTransport,
    ShiftFactoredTransportConfig,
)


def _predictor(X: np.ndarray | torch.Tensor) -> Normal:
    """A Gaussian predictive with a linear mean."""
    x = torch.as_tensor(np.asarray(X, dtype=float))
    mean = 1.2 * x[:, 0] - 0.4 * x[:, 1] if x.ndim > 1 else torch.full((x.shape[0],), 0.5)
    return Normal(mean.float(), torch.full_like(mean, 0.15).float())


def _make_source_data(n: int = 48, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 0.8 * X[:, 0] - 0.3 * X[:, 1] + 0.05 * rng.normal(size=n)
    return X, y


def _fitted(n: int = 48, seed: int = 0, **cfg: object) -> ShiftFactoredPredictiveTransport:
    X, y = _make_source_data(n, seed)
    config = ShiftFactoredTransportConfig(n_support=64, random_state=0, **cfg)  # type: ignore[arg-type]
    return ShiftFactoredPredictiveTransport(config).fit(_predictor(X), y, x=X)


# ═══════════════════════════════════════════════════════════════════════════════
# fit
# ═══════════════════════════════════════════════════════════════════════════════


class TestFit:
    def test_returns_self(self) -> None:
        """Returns self."""
        X, y = _make_source_data()
        transport = ShiftFactoredPredictiveTransport()
        assert transport.fit(_predictor(X), y, x=X) is transport

    def test_stores_state(self) -> None:
        """Stores state."""
        X, y = _make_source_data()
        transport = ShiftFactoredPredictiveTransport(
            ShiftFactoredTransportConfig(n_support=128, random_state=0)
        ).fit(_predictor(X), y, x=X)
        state = transport.state_
        assert state is not None
        np.testing.assert_array_almost_equal(state.source_prior.sum(), 1.0)
        np.testing.assert_array_equal(state.source_targets, y)
        assert state.source_inputs is not None
        assert state.source_representations is None
        assert state.last_target_prior is None
        assert state.metadata["n_support"] == 128

    def test_no_inputs_or_representations(self) -> None:
        """Without features, alignment and widening are skipped."""
        X, y = _make_source_data()
        transport = ShiftFactoredPredictiveTransport().fit(_predictor(X), y)
        assert transport.state_ is not None
        assert transport.state_.source_targets.shape == y.shape
        assert transport._subspace_aligner is None and transport._shift_calibrator is None

    def test_with_representations_only(self) -> None:
        """Representations are the features for alignment and widening."""
        X, y = _make_source_data()
        reprs = np.random.default_rng(1).normal(size=(len(X), 5))
        transport = ShiftFactoredPredictiveTransport().fit(_predictor(X), y, representations=reprs)
        assert transport.state_ is not None
        assert transport.state_.source_representations is not None

    def test_alignment_disabled(self) -> None:
        """Alignment disabled."""
        transport = _fitted(32, enable_alignment=False)
        assert transport._subspace_aligner is None

    def test_uncertainty_inflation_disabled(self) -> None:
        """Widening disabled."""
        transport = _fitted(32, enable_uncertainty_inflation=False)
        assert transport._shift_calibrator is None

    def test_single_source_target(self) -> None:
        """A single source row still gives a valid prior."""
        transport = ShiftFactoredPredictiveTransport().fit(
            Normal(torch.zeros(1), torch.full((1,), 0.1)), np.array([0.5])
        )
        assert transport.state_ is not None
        prior = transport.state_.source_prior
        assert np.all(np.isfinite(prior))
        np.testing.assert_array_almost_equal(prior.sum(), 1.0)

    def test_label_count_must_match_rows(self) -> None:
        """One label per prediction row."""
        X, y = _make_source_data()
        with pytest.raises(ValueError, match="one label per row"):
            ShiftFactoredPredictiveTransport().fit(_predictor(X[:10]), y)

    def test_refuses_point_predictions(self) -> None:
        """A tensor of points has no predictive to transport."""
        X, y = _make_source_data()
        with pytest.raises(TypeError, match="residual_std"):
            ShiftFactoredPredictiveTransport().fit(torch.as_tensor(y), y)  # type: ignore[arg-type]


# ═══════════════════════════════════════════════════════════════════════════════
# update
# ═══════════════════════════════════════════════════════════════════════════════


class TestUpdate:
    def test_raises_before_fit(self) -> None:
        """Raises before fit."""
        with pytest.raises(RuntimeError, match="call fit"):
            ShiftFactoredPredictiveTransport().update(Normal(torch.zeros(4), 1.0))

    def test_raises_without_predictions_or_predictor(self) -> None:
        """Raises without predictions or a predictor."""
        with pytest.raises(ValueError, match="predictor and x"):
            _fitted().update()

    def test_predictor_makes_the_predictions(self) -> None:
        """Given a predictor and x, the transport makes the predictions."""
        transport = _fitted()
        target_x = np.random.default_rng(2).normal(size=(10, 3))
        assert transport.update(x=target_x, predictor=_predictor) is transport
        assert transport.state_ is not None and transport.state_.last_target_prior is not None
        assert transport.diagnostics_["alignment_applied"] is False

    def test_alignment_rerun_uses_the_predictor(self) -> None:
        """With allow_input_alignment_rerun, the predictor runs on aligned inputs."""
        transport = _fitted(allow_input_alignment_rerun=True)
        target_x = np.random.default_rng(3).normal(loc=0.4, size=(24, 3))
        transport.update(x=target_x, predictor=_predictor)
        assert transport.diagnostics_["alignment_applied"] is True
        assert transport.state_ is not None
        assert transport.state_.metadata["last_alignment_applied"] is True

    def test_with_target_representations_as_features(self) -> None:
        """Representations take priority over inputs as features."""
        X, y = _make_source_data(32)
        source_repr = np.random.default_rng(3).normal(size=(32, 5))
        transport = ShiftFactoredPredictiveTransport().fit(
            _predictor(X), y, representations=source_repr
        )
        target_repr = np.random.default_rng(4).normal(size=(10, 5))
        target = _predictor(np.random.default_rng(5).normal(size=(10, 3)))
        transport.update(target, representations=target_repr)
        assert "transport_applied" in transport.diagnostics_
        out = transport(target, representations=target_repr)
        assert out.mean.shape == (10,)

    def test_diagnostics(self) -> None:
        """The diagnostics of the last update."""
        transport = _fitted()
        target_x = np.random.default_rng(6).normal(size=(24, 3))
        transport.update(_predictor(target_x), x=target_x)
        d = transport.diagnostics_
        for key in (
            "transport_applied",
            "selected_rows",
            "target_prior",
            "target_prior_raw",
            "source_prior",
            "estimate_converged",
            "estimate_iterations",
            "prior_shrink_weight",
            "prior_source_target_tv",
            "prior_mass_outside_source_range",
        ):
            assert key in d, key
        assert len(d["target_prior"]) == 64
        assert pytest.approx(sum(d["target_prior"])) == 1.0

    def test_prior_transport_max_prior_tv_skips(self) -> None:
        """With prior_transport_max_prior_tv=0, any TV deviation skips the transport."""
        transport = _fitted(seed=10, prior_transport_max_prior_tv=0.0)
        target_x = np.random.default_rng(11).normal(size=(24, 3))
        transport.update(_predictor(target_x), x=target_x)
        assert transport.diagnostics_.get("prior_transport_skip_reason") == "high_prior_tv"
        assert transport.diagnostics_["transport_applied"] is False

    def test_histogram_predictions(self) -> None:
        """Histogram predictions (a binned head) update the prior."""
        transport = _fitted()
        edges = torch.linspace(-1, 1, 9)
        logits = torch.as_tensor(np.random.default_rng(6).normal(size=(10, 8)), dtype=torch.float32)
        transport.update(Histogram(edges, logits.softmax(-1)))
        assert np.isfinite(transport.diagnostics_["target_prior"]).all()


# ═══════════════════════════════════════════════════════════════════════════════
# __call__
# ═══════════════════════════════════════════════════════════════════════════════


class TestCall:
    def test_before_update_a_normal_passes_through(self) -> None:
        """Until an update the target prior is the source prior."""
        transport = _fitted(enable_uncertainty_inflation=False)
        target = _predictor(np.random.default_rng(7).normal(size=(10, 3)))
        out = transport(target)
        assert isinstance(out, Normal)
        torch.testing.assert_close(out.mean, target.mean)
        torch.testing.assert_close(out.stddev, target.stddev)

    def test_normal_stays_normal_and_keeps_its_layout(self) -> None:
        """Normal in, Normal out, with the input's batch shape, wrappers and dtype."""
        transport = _fitted(enable_uncertainty_inflation=False)
        target_x = np.random.default_rng(8).normal(loc=0.5, size=(24, 3))
        target = _predictor(target_x)
        transport.update(target, x=target_x)
        out = transport(target)
        assert isinstance(out, Normal) and out.batch_shape == (24,)
        assert out.mean.dtype == torch.float32
        col = Normal(target.mean[:, None], target.stddev[:, None])
        out_col = transport(col)
        assert isinstance(out_col, Normal) and out_col.batch_shape == (24, 1)
        torch.testing.assert_close(out_col.mean[:, 0], out.mean)
        out_ind = transport(Independent(col, 1))
        assert isinstance(out_ind, Independent) and out_ind.event_shape == (1,)
        torch.testing.assert_close(out_ind.mean[:, 0], out.mean)

    def test_other_families_come_back_on_the_grid(self) -> None:
        """A Histogram input comes back as a Histogram on the transport's grid."""
        transport = _fitted()
        edges = torch.linspace(-1, 1, 9)
        probs = torch.full((10, 8), 1 / 8)
        out = transport(Histogram(edges, probs))
        assert isinstance(out, Histogram)
        assert out.batch_shape == (10,) and out.probs.shape == (10, 64)
        torch.testing.assert_close(out.probs.sum(-1), torch.ones(10))

    def test_widening_with_features(self) -> None:
        """With x, the shift widening scales the spread (never below the input's)."""
        transport = _fitted(32)
        target_x = np.random.default_rng(9).normal(loc=2.0, size=(16, 3))
        target = _predictor(target_x)
        out = transport(target, x=target_x)
        assert bool((out.stddev >= target.stddev - 1e-6).all())

    def test_predictor_path(self) -> None:
        """The call can make the predictions too."""
        transport = _fitted()
        target_x = np.random.default_rng(10).normal(size=(12, 3))
        out = transport(x=target_x, predictor=_predictor)
        assert out.mean.shape == (12,)


# ═══════════════════════════════════════════════════════════════════════════════
# composition with conformal prediction
# ═══════════════════════════════════════════════════════════════════════════════


class TestConformalComposition:
    def _label_shift(self) -> tuple[np.ndarray, ...]:
        rng = np.random.default_rng(0)
        y_s = rng.normal(size=1500)
        y_t = rng.normal(loc=0.7, size=1500)
        x_s = y_s + 0.5 * rng.normal(size=1500)
        x_t = y_t + 0.5 * rng.normal(size=1500)
        return x_s, y_s, x_t, y_t

    @staticmethod
    def _model(x: np.ndarray) -> Normal:
        # E[y | x] and its spread under the source prior N(0, 1), noise 0.5
        x_t = torch.as_tensor(x, dtype=torch.float64)
        return Normal(0.8 * x_t, torch.full_like(x_t, 0.2**0.5))

    def test_conformal_sets_on_transported_rows(self) -> None:
        """Conformal sets fitted on transported target rows cover transported test rows."""
        x_s, y_s, x_t, y_t = self._label_shift()
        config = ShiftFactoredTransportConfig(n_support=128, enable_uncertainty_inflation=False)
        transport = ShiftFactoredPredictiveTransport(config).fit(self._model(x_s), y_s)
        transport.update(self._model(x_t))  # all target rows, unlabelled
        cal, test = slice(0, 750), slice(750, None)
        cp = CQR(alpha=0.1).fit(transport(self._model(x_t[cal])), torch.as_tensor(y_t[cal]))
        lower, upper = interval(cp(transport(self._model(x_t[test]))))
        y = torch.as_tensor(y_t[test])
        coverage = float(((lower <= y) & (y <= upper)).double().mean())
        assert 0.86 <= coverage <= 0.94

    def test_conformal_fit_refuses_the_source_rows(self) -> None:
        """The transport's fit rows are recorded: a conformal fit on them is refused."""
        x_s, y_s, _, _ = self._label_shift()
        source = self._model(x_s)
        transport = ShiftFactoredPredictiveTransport().fit(source, y_s)
        with pytest.raises(ValueError, match="already used"):
            CQR(alpha=0.1).fit(transport(source), torch.as_tensor(y_s))


# ═══════════════════════════════════════════════════════════════════════════════
# ppi_target_ci
# ═══════════════════════════════════════════════════════════════════════════════


class TestPPITargetCI:
    def _labeled_unlabeled(
        self, seed: int
    ) -> tuple[ShiftFactoredPredictiveTransport, np.ndarray, np.ndarray, object, object]:
        X, y = _make_source_data(32, seed=seed)
        transport = _fitted(32, seed)
        target_x = np.random.default_rng(seed + 1).normal(size=(24, 3))
        transport.update(x=target_x, predictor=_predictor)
        labeled = transport(_predictor(X), x=X)
        unlabeled = transport(x=target_x, predictor=_predictor)
        return transport, X, y, labeled, unlabeled

    def test_mean_estimand(self) -> None:
        """Mean estimand from transported predictives."""
        transport, _, y, labeled, unlabeled = self._labeled_unlabeled(20)
        result = transport.ppi_target_ci(
            "mean", y, labeled, unlabeled, alpha=0.1, n_boot=200, seed=0
        )
        assert result["method"] == "ppi_mean_ci"
        assert result["ci_lower"] <= result["ci_upper"]

    def test_mean_estimand_keeps_float64(self) -> None:
        """float64 inputs stay float64: a large offset must not round the SE to zero."""
        transport = _fitted(32, 20)
        gen = torch.Generator().manual_seed(0)
        f_l = 1e7 + 0.1 * torch.randn(200, generator=gen, dtype=torch.float64)
        y_l = f_l + 0.01 * torch.randn(200, generator=gen, dtype=torch.float64)
        f_u = 1e7 + 0.1 * torch.randn(2000, generator=gen, dtype=torch.float64)
        result = transport.ppi_target_ci("mean", y_l, f_l, f_u, alpha=0.1, n_boot=200, seed=0)
        assert result["se"] > 1e-4

    def test_quantile_estimand_with_q(self) -> None:
        """Quantile estimand: each row's predictive quantile at q."""
        transport, _, y, labeled, unlabeled = self._labeled_unlabeled(22)
        result = transport.ppi_target_ci(
            "quantile", y, labeled, unlabeled, q=0.5, alpha=0.1, n_boot=200, seed=0
        )
        assert result["method"] == "ppi_quantile_ci"
        assert "ci_lower" in result and "ci_upper" in result

    def test_quantile_summary_is_the_predictive_quantile(self) -> None:
        """A distribution is summarised by its icdf at q."""
        dist = Normal(torch.tensor([0.0, 1.0], dtype=torch.float64), 2.0)
        got = ShiftFactoredPredictiveTransport._ppi_vector(dist, q=0.9)
        torch.testing.assert_close(got, dist.icdf(torch.tensor(0.9, dtype=torch.float64)))

    def test_quantile_estimand_without_q_raises(self) -> None:
        """Quantile estimand without q raises."""
        transport, _, y, labeled, _ = self._labeled_unlabeled(24)
        with pytest.raises(ValueError, match="q is required"):
            transport.ppi_target_ci("quantile", y, labeled, labeled, n_boot=200, seed=0)

    def test_ols_estimand_with_x(self) -> None:
        """OLS estimand with x."""
        X, y = _make_source_data(32, seed=24)
        transport = _fitted(32, 24)
        target_x = np.random.default_rng(25).normal(size=(24, 3))
        result = transport.ppi_target_ci(
            "ols",
            y,
            _predictor(X),
            _predictor(target_x),
            x_labeled=X,
            x_unlabeled=target_x,
            alpha=0.1,
            n_boot=2000,
            seed=0,
        )
        assert result["method"] == "ppi_ols_ci"

    def test_ols_estimand_without_x_raises(self) -> None:
        """OLS estimand without x raises."""
        transport, _, y, labeled, _ = self._labeled_unlabeled(26)
        with pytest.raises(ValueError, match="x_labeled"):
            transport.ppi_target_ci("ols", y, labeled, labeled, n_boot=200, seed=0)

    def test_invalid_estimand_raises(self) -> None:
        """Invalid estimand raises."""
        transport, _, y, labeled, _ = self._labeled_unlabeled(28)
        with pytest.raises(ValueError, match="estimand"):
            transport.ppi_target_ci("invalid_estimand", y, labeled, labeled, n_boot=200, seed=0)

    def test_accepts_numpy_arrays_as_predictions(self) -> None:
        """Point predictions as numpy arrays."""
        X, y = _make_source_data(32, seed=26)
        transport = _fitted(32, 26)
        result = transport.ppi_target_ci("mean", y, y, y, alpha=0.1, n_boot=200, seed=0)
        assert result["method"] == "ppi_mean_ci"
