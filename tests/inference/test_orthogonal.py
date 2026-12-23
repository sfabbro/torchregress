"""Effects adjusted for confounders: residual regression and doubly robust scores."""

from __future__ import annotations

import math

import pytest
import torch
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from torch import Tensor

from torchregress.distributions import interval
from torchregress.inference import doubly_robust_scores, partially_linear_effect

# ------------------------------------------------------- partially linear model


def _continuous(n: int, seed: int, effect: float = 1.5) -> tuple[Tensor, Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    z = 4.0 * torch.rand(n, 2, generator=g) - 2.0
    shared = z[:, 0] ** 2 + z[:, 1]
    t = shared + 0.5 * torch.randn(n, generator=g)
    # The noise grows with t: the sandwich variance has to follow it.
    y = effect * t + 2.0 * shared + 0.2 * (1.0 + t.abs()) * torch.randn(n, generator=g)
    return y, t, z


def test_effect_covers_the_truth_where_the_plain_slope_is_biased() -> None:
    covered, errors, scales = 0, [], []
    for seed in range(300):
        y, t, z = _continuous(500, seed)
        est = partially_linear_effect(y, t, z)
        low, high = interval(est, alpha=0.1)
        covered += int(low <= 1.5 <= high)
        errors.append(float(est.mean) - 1.5)
        scales.append(float(est.stddev))
    assert 0.85 < covered / 300 < 0.95  # standard error 0.017
    assert abs(sum(errors) / 300) < 0.01
    assert torch.tensor(errors).std() == pytest.approx(sum(scales) / 300, rel=0.1)
    y, t, _ = _continuous(20_000, 0)
    assert torch.cov(torch.stack([t, y]))[0, 1] / t.var() > 3.0  # the slope that ignores z


def test_effect_is_the_regression_of_residuals_fitted_on_the_other_folds() -> None:
    y, t, z = (v.double() for v in _continuous(60, 1))
    folds = torch.arange(60) % 3
    est = partially_linear_effect(y, t, z, model=LinearRegression(), folds=folds)

    def residual(target: Tensor) -> Tensor:
        out = target.clone()
        design = torch.cat([torch.ones(60, 1, dtype=torch.float64), z], 1)
        for k in range(3):
            rest = folds != k
            coef = torch.linalg.lstsq(design[rest], target[rest].unsqueeze(-1)).solution
            out[~rest] -= (design[~rest] @ coef).squeeze(-1)
        return out

    u, v = residual(y), residual(t)
    theta = (u * v).sum() / (v * v).sum()
    torch.testing.assert_close(est.mean, theta)
    scale = ((v * (u - theta * v)) ** 2).sum().sqrt() / (v * v).sum()
    torch.testing.assert_close(est.stddev, scale)


def test_effect_follows_the_units() -> None:
    y, t, z = (v.double() for v in _continuous(200, 2))
    one = partially_linear_effect(y, t, z)
    two = partially_linear_effect(1e-12 * y, 1e3 * t, 50.0 * z + 7.0)
    torch.testing.assert_close(two.mean * 1e15, one.mean)
    torch.testing.assert_close(two.stddev * 1e15, one.stddev)


def test_an_input_fixed_by_the_confounders_has_no_effect_to_estimate() -> None:
    z = torch.randn(100, generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match="function of z"):
        partially_linear_effect(torch.randn(100), 2.0 * z + 1.0, z)


# -------------------------------------------------------- doubly robust scores


def _treated(n: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """Effect ``1 + z0`` (mean 1) of a treatment that follows ``z0``."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, 2, generator=g)
    t = torch.bernoulli(torch.sigmoid(z[:, 0]), generator=g)
    y = t * (1.0 + z[:, 0]) + 2.0 * z[:, 0] + z[:, 1] + 0.3 * torch.randn(n, generator=g)
    return y, t, z


@pytest.mark.parametrize("wrong", ["none", "outcome", "propensity"])
def test_average_effect_survives_one_wrong_model(wrong: str) -> None:
    outcome = DummyRegressor() if wrong == "outcome" else LinearRegression()
    propensity = DummyClassifier() if wrong == "propensity" else LogisticRegression()
    errors, scales = [], []
    for seed in range(40):
        y, t, z = _treated(800, seed)
        out = doubly_robust_scores(y, t, z, outcome_model=outcome, propensity_model=propensity)
        gain = out["scores"][:, 1] - out["scores"][:, 0]
        errors.append(float(gain.mean()) - 1.0)
        scales.append(float(gain.std()) / math.sqrt(800))
    spread = torch.tensor(errors).std()
    assert abs(sum(errors) / 40) < 3.0 * float(spread) / math.sqrt(40) + 0.01
    if wrong == "none":  # with a wrong model the mean is right, its error only roughly
        assert float(spread) == pytest.approx(sum(scales) / 40, rel=0.3)


def test_two_wrong_models_leave_the_confounding() -> None:
    y, t, z = _treated(4000, 0)
    out = doubly_robust_scores(
        y, t, z, outcome_model=DummyRegressor(), propensity_model=DummyClassifier()
    )
    assert float((out["scores"][:, 1] - out["scores"][:, 0]).mean()) > 2.0


def test_effect_as_a_function_of_the_confounders_and_value_of_a_rule() -> None:
    y, t, z = _treated(4000, 1)
    out = doubly_robust_scores(
        y, t, z, outcome_model=LinearRegression(), propensity_model=LogisticRegression()
    )
    scores = out["scores"]
    slope = LinearRegression().fit(z.numpy(), (scores[:, 1] - scores[:, 0]).numpy())
    assert slope.coef_ == pytest.approx([1.0, 0.0], abs=0.1)
    assert slope.intercept_ == pytest.approx(1.0, abs=0.1)
    treat = z[:, 0] > -1.0  # treat the rows that gain
    value = scores.gather(1, treat.long().unsqueeze(-1)).mean()
    gain = torch.where(treat, 1.0 + z[:, 0], 0.0)
    assert float(value) == pytest.approx(float((gain + 2.0 * z[:, 0] + z[:, 1]).mean()), abs=0.05)


def test_three_treatments_and_fold_labels() -> None:
    g = torch.Generator().manual_seed(3)
    z = torch.randn(600, generator=g)
    t = torch.randint(0, 3, (600,), generator=g) * 10  # values 0, 10, 20
    y = 0.1 * t + z + 0.1 * torch.randn(600, generator=g)
    out = doubly_robust_scores(
        y,
        t,
        z,
        outcome_model=LinearRegression(),
        propensity_model=LogisticRegression(),
        folds=torch.arange(600) % 4,
    )
    assert out["scores"].shape == out["propensity"].shape == (600, 3)
    torch.testing.assert_close(out["propensity"].sum(-1), torch.ones(600))
    torch.testing.assert_close(
        out["scores"].mean(0),
        y.mean() - t.float().mean() * 0.1 + torch.arange(3.0),
        rtol=0.0,
        atol=0.03,
    )


def test_smallest_propensity_bounds_the_weights() -> None:
    y, t, z = _treated(400, 4)
    models = {"outcome_model": DummyRegressor(), "propensity_model": LogisticRegression()}
    out = {p: doubly_robust_scores(y, t, 4.0 * z, min_propensity=p, **models) for p in (0.01, 0.3)}
    assert out[0.3]["scores"].std() < out[0.01]["scores"].std()
    torch.testing.assert_close(out[0.3]["propensity"], out[0.01]["propensity"])


def test_wrong_inputs_are_refused() -> None:
    y, t, z = _treated(40, 0)
    models = {"outcome_model": LinearRegression(), "propensity_model": LogisticRegression()}
    with pytest.raises(ValueError, match="need shape"):
        partially_linear_effect(y, t[:10], z)
    with pytest.raises(ValueError, match="finite"):
        partially_linear_effect(y, t, z * torch.nan)
    with pytest.raises(ValueError, match="few distinct values"):
        doubly_robust_scores(y, torch.randn(40), z, **models)
    with pytest.raises(ValueError, match="min_propensity"):
        doubly_robust_scores(y, t, z, min_propensity=0.7, **models)
    lonely = (torch.arange(40) == 0).float()
    with pytest.raises(ValueError, match="two folds"):
        doubly_robust_scores(y, lonely, z, **models)
