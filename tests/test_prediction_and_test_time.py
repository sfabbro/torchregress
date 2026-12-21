from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.distributions import Categorical, Normal

import torchregress.experimental.transport as transport_mod
from torchregress.calibration import RepresentationShiftInflator
from torchregress.conformal import CQR
from torchregress.distributions import Empirical, Histogram, QuantileDistribution, interval
from torchregress.experimental.transport import (
    ShiftFactoredPredictiveTransport,
    ShiftFactoredTransportConfig,
)
from torchregress.test_time import (
    FeatureStatNormalizer,
    GaussianLabelShiftConfig,
    LocalConsistencyConfig,
    ParameterEMA,
    PosteriorLabelShiftAdapter,
    WeightedSubspaceMomentAligner,
    confidence_scores,
    correct_gaussian_predictions_for_label_shift,
    entropy_scores,
    local_consistency_weights,
    select_high_confidence,
)


def test_shift_factored_transport_config_rejects_invalid_method_parameters() -> None:
    invalid_kwargs = [
        {"n_support": 8},
        {"support_margin": -0.1},
        {"top_fraction": 0.0},
        {"top_fraction": 1.1},
        {"min_selection_count": 0},
        {"local_consistency_k": 0},
        {"prior_estimation_rows": 0},
        {"prior_transport_strength": -0.1},
        {"prior_transport_strength": 1.1},
        {"prior_ratio_clip": 0.9},
        {"prior_transport_min_selected_fraction": -0.1},
        {"prior_transport_max_prior_tv": 1.1},
        {"uncertainty_base_temperature": 0.0},
        {"uncertainty_slope": -0.1},
        {"uncertainty_base_temperature": 2.0, "uncertainty_max_temperature": 1.0},
        {"uncertainty_clip_quantile": 0.5},
        {"eps": 0.0},
    ]

    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            ShiftFactoredTransportConfig(**kwargs)


def test_label_shift_adapter_estimates_and_corrects_target_prior() -> None:
    probs = np.array(
        [
            [0.85, 0.15],
            [0.80, 0.20],
            [0.30, 0.70],
            [0.25, 0.75],
        ],
        dtype=float,
    )
    adapter = PosteriorLabelShiftAdapter(source_prior=np.array([0.5, 0.5]))
    dist = Categorical(probs=torch.as_tensor(probs))
    corrected = adapter.update(dist)(dist).probs
    assert adapter.target_prior is not None and adapter.target_prior.shape == (2,)
    assert np.isclose(float(adapter.target_prior.sum()), 1.0)
    assert corrected.shape == probs.shape
    assert torch.allclose(corrected.sum(-1), torch.ones(4, dtype=corrected.dtype))


def test_label_shift_adapter_supports_weighted_subsampled_estimation() -> None:
    probs = np.array(
        [
            [0.90, 0.10],
            [0.85, 0.15],
            [0.20, 0.80],
            [0.25, 0.75],
            [0.88, 0.12],
            [0.18, 0.82],
        ],
        dtype=float,
    )
    weights = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 2.0], dtype=float)
    adapter = PosteriorLabelShiftAdapter(
        source_prior=np.array([0.5, 0.5]),
        sample_size=4,
        random_state=0,
    )
    dist = Categorical(probs=torch.as_tensor(probs))
    corrected = adapter.update(dist, weights=weights)(dist).probs
    assert adapter.target_prior is not None and adapter.target_prior.shape == (2,)
    assert np.isclose(float(adapter.target_prior.sum()), 1.0)
    assert corrected.shape == probs.shape
    assert torch.allclose(corrected.sum(-1), torch.ones(6, dtype=corrected.dtype))


def test_gaussian_label_shift_correction_returns_finite_moments() -> None:
    mean = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    std = np.array([0.05, 0.08, 0.07, 0.06], dtype=float)
    source_targets = np.array([0.05, 0.15, 0.2, 0.75, 0.85, 0.95], dtype=float)
    features = np.array([[0.0], [0.1], [1.0], [1.1]], dtype=float)
    corrected_mean, corrected_std, meta = correct_gaussian_predictions_for_label_shift(
        mean=mean,
        std=std,
        source_targets=source_targets,
        features=features,
        config=GaussianLabelShiftConfig(
            n_bins=8,
            estimation_rows=3,
            top_fraction=0.5,
            reference_size=2,
            seed=0,
        ),
    )
    assert corrected_mean.shape == mean.shape
    assert corrected_std.shape == std.shape
    assert np.all(np.isfinite(corrected_mean))
    assert np.all(np.isfinite(corrected_std))
    assert meta["estimate_converged"] in (True, False)


def test_confidence_and_local_consistency_utilities_are_finite() -> None:
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.55, 0.45], [0.2, 0.8]], dtype=float)
    features = np.array([[0.0, 0.0], [0.05, 0.0], [1.0, 1.0], [1.1, 1.0]], dtype=float)
    mask = select_high_confidence(probs, top_fraction=0.5, min_count=2)
    assert mask.sum() == 2
    assert np.all(confidence_scores(probs) <= 1.0)
    assert np.all(entropy_scores(probs) >= 0.0)
    weights = local_consistency_weights(features, probs, config=LocalConsistencyConfig(k=1))
    assert weights.shape == (4,)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)


def test_local_consistency_weights_supports_approximate_reference_subset() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(128, 4))
    probs = rng.uniform(size=(128, 3))
    probs = probs / probs.sum(axis=1, keepdims=True)
    weights = local_consistency_weights(
        features,
        probs,
        config=LocalConsistencyConfig(
            k=3,
            reference_size=16,
            random_state=0,
        ),
    )
    assert weights.shape == (128,)
    assert np.all(np.isfinite(weights))
    assert np.all(weights > 0.0)


def test_local_consistency_weights_chunked_matches_unchunked() -> None:
    rng = np.random.default_rng(2)
    features = rng.normal(size=(64, 5))
    probs = rng.uniform(size=(64, 4))
    probs = probs / probs.sum(axis=1, keepdims=True)
    full = local_consistency_weights(
        features, probs, config=LocalConsistencyConfig(k=3, query_chunk_size=None)
    )
    chunked = local_consistency_weights(
        features, probs, config=LocalConsistencyConfig(k=3, query_chunk_size=11)
    )
    assert np.allclose(full, chunked, atol=1.0e-10)


def test_significant_subspace_and_feature_stat_aligners_transform_shapes() -> None:
    rng = np.random.default_rng(0)
    X_source = rng.normal(size=(32, 4))
    y_source = 2.0 * X_source[:, 0] - 0.5 * X_source[:, 1]
    X_target = 1.5 * X_source + np.array([0.3, -0.2, 0.1, 0.0])

    ssa = WeightedSubspaceMomentAligner(rank=2).fit(X_source, y_source)
    X_aligned = ssa.transform(X_target)
    assert X_aligned.shape == X_target.shape
    assert np.all(np.isfinite(X_aligned))

    normalizer = FeatureStatNormalizer().fit(X_source)
    X_norm = normalizer.transform(X_target)
    assert X_norm.shape == X_target.shape
    assert np.all(np.isfinite(X_norm))


def test_aligners_support_subsampled_robust_target_stats() -> None:
    rng = np.random.default_rng(1)
    X_source = rng.normal(size=(64, 6))
    y_source = X_source[:, 0] - 0.3 * X_source[:, 1]
    X_target = 1.3 * X_source + 0.2
    X_target[:4, 0] += 50.0

    ssa = WeightedSubspaceMomentAligner(
        rank=3,
        target_sample_size=16,
        random_state=0,
        clip_quantile=0.05,
    ).fit(X_source, y_source)
    X_aligned = ssa.transform(X_target)
    assert X_aligned.shape == X_target.shape
    assert np.all(np.isfinite(X_aligned))

    normalizer = FeatureStatNormalizer(
        target_sample_size=16,
        random_state=0,
        clip_quantile=0.05,
    ).fit(X_source)
    X_norm = normalizer.transform(X_target)
    assert X_norm.shape == X_target.shape
    assert np.all(np.isfinite(X_norm))


def test_feature_stat_normalizer_clips_extreme_scale_ratios() -> None:
    X_source = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], dtype=float)
    X_target = np.array([[100.0, 1.0], [100.0, 1.1], [100.0, 0.9]], dtype=float)
    normalizer = FeatureStatNormalizer(max_scale_ratio=2.0).fit(X_source)
    transformed = normalizer.transform(X_target)
    assert transformed.shape == X_target.shape
    assert np.all(np.isfinite(transformed))
    assert np.max(np.abs(transformed[:, 0])) < 500.0


def test_parameter_ema_tracks_parameter_updates() -> None:
    model = torch.nn.Linear(3, 2)
    ema = ParameterEMA(decay=0.5)
    ema.initialize(model)
    before = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)
    ema.update(model)
    assert ema.shadow
    for name, value in ema.shadow.items():
        assert not torch.equal(value, before[name])


def test_representation_shift_calibrator_scales_probabilities_and_std() -> None:
    source = np.array([[0.0, 0.0], [0.1, -0.1], [-0.1, 0.05]], dtype=float)
    target = np.array([[0.05, 0.02], [2.0, 2.0]], dtype=float)
    probs = np.array([[0.8, 0.2], [0.8, 0.2]], dtype=float)
    std = np.array([0.1, 0.1], dtype=float)
    calibrator = RepresentationShiftInflator(slope=2.0, max_temperature=4.0).fit(source)
    calibrated_probs = calibrator.calibrate_probabilities(probs, target)
    calibrated_std = calibrator.calibrate_std(std, target)
    assert calibrated_probs.shape == probs.shape
    assert np.allclose(calibrated_probs.sum(axis=1), 1.0)
    assert calibrated_std[1] >= calibrated_std[0]


def test_representation_shift_calibrator_supports_subsampled_robust_fit() -> None:
    rng = np.random.default_rng(0)
    source = rng.normal(size=(128, 8))
    source[:4, 0] += 100.0
    target = rng.normal(loc=0.5, scale=1.5, size=(32, 8))
    std = np.full(target.shape[0], 0.2, dtype=float)
    calibrator = RepresentationShiftInflator(
        slope=1.5,
        max_temperature=3.0,
        source_sample_size=32,
        random_state=0,
        clip_quantile=0.05,
    ).fit(source)
    calibrated_std = calibrator.calibrate_std(std, target)
    assert calibrated_std.shape == std.shape
    assert np.all(np.isfinite(calibrated_std))
    assert np.all(calibrated_std >= std)


def _predictor(X: np.ndarray) -> Normal:
    """A Gaussian predictive with a linear mean."""
    x = torch.as_tensor(np.asarray(X, dtype=float))
    return Normal((1.2 * x[:, 0] - 0.4 * x[:, 1]).float(), torch.full((x.shape[0],), 0.15))


def test_shift_factored_transport_adapts_gaussian_predictions() -> None:
    rng = np.random.default_rng(7)
    source_x = rng.normal(size=(48, 3))
    source_y = 0.8 * source_x[:, 0] - 0.3 * source_x[:, 1] + 0.05 * rng.normal(size=48)
    target_x = source_x + np.array([0.4, -0.2, 0.1])

    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(n_support=96, random_state=0)
    ).fit(_predictor(source_x), source_y, x=source_x)
    transport.update(_predictor(target_x), x=target_x, predictor=_predictor)
    adapted = transport(_predictor(target_x), x=target_x)

    assert isinstance(adapted, Normal)
    assert torch.isfinite(adapted.mean).all() and torch.isfinite(adapted.stddev).all()
    meta = transport.diagnostics_
    assert "target_prior" in meta
    assert "target_prior_raw" in meta
    assert "prior_shrink_weight" in meta
    assert meta["alignment_applied"] is False


def test_shift_factored_transport_supports_opt_in_input_alignment_rerun() -> None:
    rng = np.random.default_rng(17)
    source_x = rng.normal(size=(48, 3))
    source_y = 0.8 * source_x[:, 0] - 0.3 * source_x[:, 1] + 0.05 * rng.normal(size=48)
    target_x = source_x + np.array([0.4, -0.2, 0.1])

    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(
            n_support=96,
            random_state=0,
            allow_input_alignment_rerun=True,
        )
    ).fit(_predictor(source_x), source_y, x=source_x)
    transport.update(_predictor(target_x), x=target_x, predictor=_predictor)
    assert transport.diagnostics_["alignment_applied"] is True


def test_shift_factored_transport_can_disable_prior_shift_update() -> None:
    rng = np.random.default_rng(19)
    source_x = rng.normal(size=(48, 3))
    source_y = 0.8 * source_x[:, 0] - 0.3 * source_x[:, 1] + 0.05 * rng.normal(size=48)
    target_x = source_x + np.array([0.4, -0.2, 0.1])

    target = _predictor(target_x)
    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(
            n_support=96,
            random_state=0,
            prior_transport_strength=0.0,
            enable_alignment=False,
            enable_uncertainty_inflation=False,
        )
    ).fit(_predictor(source_x), source_y, x=source_x)
    adapted = transport.update(target, x=target_x)(target, x=target_x)

    meta = transport.diagnostics_
    assert np.allclose(meta["target_prior"], meta["source_prior"])
    assert float(meta["prior_shrink_weight"]) == 0.0
    assert meta["transport_applied"] is False
    torch.testing.assert_close(adapted.mean, target.mean)
    torch.testing.assert_close(adapted.stddev, target.stddev)


def test_shift_factored_transport_skips_nonconverged_prior_update_by_default() -> None:
    source_prior = np.array([0.5, 0.5], dtype=float)
    target_prior = np.array([0.1, 0.9], dtype=float)
    probs = np.array([[0.95, 0.05], [0.92, 0.08]], dtype=float)
    stabilized, meta = transport_mod._stabilize_target_prior(
        source_prior=source_prior,
        target_prior=target_prior,
        selected_probabilities=probs,
        converged=False,
        config=ShiftFactoredTransportConfig(),
    )
    assert np.allclose(stabilized, source_prior)
    assert float(meta["prior_shrink_weight"]) == 0.0
    assert float(meta["prior_transport_skipped"]) == 1.0
    assert float(meta["prior_evidence_scale"]) == 1.0


def test_stabilize_target_prior_respects_evidence_scale() -> None:
    source_prior = np.array([0.5, 0.5], dtype=float)
    target_prior = np.array([0.2, 0.8], dtype=float)
    probs = np.array([[0.6, 0.4], [0.55, 0.45]], dtype=float)
    stabilized, meta = transport_mod._stabilize_target_prior(
        source_prior=source_prior,
        target_prior=target_prior,
        selected_probabilities=probs,
        converged=True,
        config=ShiftFactoredTransportConfig(prior_transport_strength=1.0),
        evidence_scale=0.0,
    )
    assert np.allclose(stabilized, source_prior)
    assert float(meta["prior_shrink_weight"]) == 0.0
    assert float(meta["prior_evidence_scale"]) == 0.0


def test_shift_factored_transport_skips_prior_when_selection_fraction_too_low() -> None:
    rng = np.random.default_rng(31)
    source_x = rng.normal(size=(48, 3))
    source_y = 0.8 * source_x[:, 0] - 0.3 * source_x[:, 1] + 0.05 * rng.normal(size=48)
    target_x = source_x + np.array([0.4, -0.2, 0.1])

    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(
            n_support=96,
            random_state=0,
            prior_transport_min_selected_fraction=1.01,
        )
    ).fit(_predictor(source_x), source_y, x=source_x)
    transport.update(_predictor(target_x), x=target_x, predictor=_predictor)
    meta = transport.diagnostics_
    assert meta.get("prior_transport_skip_reason") == "low_selection_fraction"
    assert float(meta["prior_evidence_scale"]) == 0.0
    assert float(meta["prior_shrink_weight"]) == 0.0


def test_shift_factored_transport_puts_quantile_predictions_on_its_grid() -> None:
    rng = np.random.default_rng(11)
    source_y = rng.normal(size=40)
    quantiles = np.stack(
        [
            np.linspace(-0.5, 0.5, 24),
            np.linspace(-0.25, 0.75, 24),
            np.linspace(0.0, 1.0, 24),
        ],
        axis=1,
    )
    target_features = rng.normal(size=(24, 2))
    levels = torch.tensor([0.1, 0.5, 0.9])
    quant = QuantileDistribution(levels, torch.as_tensor(quantiles, dtype=torch.float32))

    source = Normal(torch.as_tensor(source_y, dtype=torch.float32), 0.3)
    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(n_support=80, random_state=0)
    ).fit(source, source_y, representations=rng.normal(size=(40, 2)))
    transport.update(quant, representations=target_features)
    adapted = transport(quant, representations=target_features)

    assert isinstance(adapted, Histogram)
    assert adapted.batch_shape == (24,)
    q = adapted.icdf(torch.full((24,), 0.5))
    assert torch.isfinite(q).all()


def test_shift_factored_transport_takes_draws_and_composes_with_conformal() -> None:
    rng = np.random.default_rng(29)
    source_x = rng.normal(size=(32, 2))
    source_y = 0.8 * source_x[:, 0] - 0.3 * source_x[:, 1] + rng.normal(scale=0.2, size=32)
    target_x = rng.normal(loc=0.2, scale=1.1, size=(20, 2))
    target_mean = 0.7 * target_x[:, 0] - 0.2 * target_x[:, 1]
    target_samples = rng.normal(loc=target_mean[:, None], scale=0.3, size=(20, 128))
    draws = Empirical(torch.as_tensor(target_samples, dtype=torch.float32), sample_dim=1)

    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(n_support=96, random_state=0)
    ).fit(Normal(torch.as_tensor(source_y), 0.2), source_y)
    adapted = transport.update(draws, x=target_x)(draws, x=target_x)
    assert isinstance(adapted, Histogram)

    cal_targets = target_mean[:10] + rng.normal(scale=0.2, size=10)
    cal = Empirical(torch.as_tensor(target_samples[:10], dtype=torch.float32), sample_dim=1)
    test = Empirical(torch.as_tensor(target_samples[10:], dtype=torch.float32), sample_dim=1)
    cp = CQR(alpha=0.2).fit(transport(cal, x=target_x[:10]), torch.as_tensor(cal_targets))
    lower, upper = interval(cp(transport(test, x=target_x[10:])))
    assert torch.isfinite(lower).all() and bool((lower < upper).all())


def test_shift_factored_transport_supports_conformal_and_ppi() -> None:
    rng = np.random.default_rng(13)
    source_x = rng.normal(size=(36, 2))
    source_y = 0.7 * source_x[:, 0] + 0.2 * rng.normal(size=36)

    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(n_support=96, random_state=0)
    ).fit(_predictor(source_x), source_y, x=source_x)

    cal_x = rng.normal(size=(18, 2))
    cal_y = 0.7 * cal_x[:, 0] + 0.2 * rng.normal(size=18)
    unlabeled_x = rng.normal(size=(32, 2))
    transport.update(x=np.concatenate([cal_x, unlabeled_x]), predictor=_predictor)
    labeled = transport(x=cal_x, predictor=_predictor)
    cp = CQR(alpha=0.1).fit(labeled, torch.as_tensor(cal_y))
    lower, upper = interval(cp(labeled))
    assert bool((lower < upper).all())

    unlabeled = transport(x=unlabeled_x, predictor=_predictor)
    mean_ci = transport.ppi_target_ci(
        "mean",
        cal_y,
        labeled,
        unlabeled,
        alpha=0.1,
        n_boot=200,
        seed=0,
    )
    quantile_ci = transport.ppi_target_ci(
        "quantile",
        cal_y,
        labeled,
        unlabeled,
        q=0.9,
        alpha=0.1,
        n_boot=200,
        seed=0,
    )
    assert mean_ci["method"] == "ppi_mean_ci"
    assert quantile_ci["method"] == "ppi_quantile_ci"


def test_shift_factored_transport_keeps_the_gaussian_family_for_conformal() -> None:
    rng = np.random.default_rng(23)
    source_x = rng.normal(size=(36, 2))
    source_y = 0.7 * source_x[:, 0] + 0.2 * rng.normal(size=36)
    target_x = rng.normal(size=(18, 2))
    target_y = 0.7 * target_x[:, 0] + 0.2 * rng.normal(size=18)

    transport = ShiftFactoredPredictiveTransport(
        ShiftFactoredTransportConfig(n_support=96, random_state=0)
    ).fit(_predictor(source_x), source_y, x=source_x)
    transport.update(_predictor(target_x), x=target_x, predictor=_predictor)
    adapted = transport(_predictor(target_x), x=target_x)
    assert isinstance(adapted, Normal)

    # CQR on a Normal keeps the family: the conformal set is its central interval,
    # moved out (or in) by the calibrated amount on each side
    cp = CQR(alpha=0.1).fit(adapted, torch.as_tensor(target_y))
    native_lower, native_upper = interval(adapted, alpha=0.1)
    lower, upper = interval(cp(adapted))
    torch.testing.assert_close(
        upper - lower, native_upper - native_lower + 2 * cp.q_hat.reshape(())
    )
