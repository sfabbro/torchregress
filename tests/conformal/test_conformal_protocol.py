"""Conformal predictors as post-hoc objects: ``cp.fit(pred, y)``, then ``cp(pred)``.

The call returns a distribution whose central ``1 - alpha`` interval is the conformal
set; these tests check that set against the predictors' own intervals, its coverage on
held-out rows, the inputs each predictor takes, and the refusal of reused rows.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import pytest
import torch
from torch import Tensor
from torch.distributions import Bernoulli, Independent, Normal

from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import (
    CQR,
    UACQR,
    CVPlus,
    DensityConformal,
    DistributionalConformal,
    EnsembleBatchCP,
    LocalConformal,
    LocalConformalMAD,
    MonteCarloConformal,
    MultiTargetConformal,
    PrevalenceAdjustedCP,
    SplitConformal,
)
from torchregress.distributions import Empirical, QuantileDistribution, contains, interval, tree_map

ALPHA = 0.1


def _problem(n: int, seed: int) -> tuple[Tensor, Tensor, Normal]:
    """Heteroscedastic rows and a predictive that is too narrow (conformal widens it)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g, dtype=torch.float64) * 3
    sigma = 0.2 + 0.5 * x
    y = (x + sigma * torch.randn(n, 1, generator=g, dtype=torch.float64)).squeeze(-1)
    return x, y, Normal(x.squeeze(-1), 0.8 * sigma.squeeze(-1))


def _take(dist: Normal, rows: slice) -> Normal:
    return Normal(dist.loc[rows], dist.scale[rows])


# name -> (constructor, needs features x, the raw hooks on tensors, which give the set)
OldApi = Callable[[Any, Normal, Tensor, Normal, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]


def _old_point(cp: Any, cal: Normal, y: Tensor, test: Normal, x_cal: Tensor, x_test: Tensor):
    cp._calibrate(cal.mean.unsqueeze(-1), y.unsqueeze(-1))
    return cp._predict_interval(test.mean.unsqueeze(-1))


def _old_local(cp: Any, cal: Normal, y: Tensor, test: Normal, x_cal: Tensor, x_test: Tensor):
    cp._calibrate(cal.mean.unsqueeze(-1), y.unsqueeze(-1), x=x_cal)
    return cp._predict_interval(test.mean.unsqueeze(-1), x=x_test)


def _old_mad(cp: Any, cal: Normal, y: Tensor, test: Normal, x_cal: Tensor, x_test: Tensor):
    cp._calibrate(cal.mean.unsqueeze(-1), y.unsqueeze(-1), x=x_cal, mad=cal.stddev)
    return cp._predict_interval(test.mean.unsqueeze(-1), x=x_test, mad=test.stddev)


def _old_cqr(cp: Any, cal: Normal, y: Tensor, test: Normal, x_cal: Tensor, x_test: Tensor):
    def pair(d: Normal) -> Tensor:
        levels = torch.tensor([[ALPHA / 2], [1 - ALPHA / 2]], dtype=torch.float64)
        return d.icdf(levels).T

    cp._calibrate(pair(cal), y.unsqueeze(-1))
    return cp._predict_interval(pair(test))


def _old_mc(cp: Any, cal: Normal, y: Tensor, test: Normal, x_cal: Tensor, x_test: Tensor):
    # Draws with exactly the predictive's mean and standard deviation.
    def draws(d: Normal) -> Tensor:
        return torch.stack([d.mean - d.stddev, d.mean + d.stddev]).unsqueeze(-1)

    cp._calibrate(draws(cal), y.unsqueeze(-1))
    return cp._predict_interval(draws(test))


def _old_dcp(cp: Any, cal: Normal, y: Tensor, test: Normal, x_cal: Tensor, x_test: Tensor):
    cp._calibrate(cal.cdf(y).unsqueeze(-1), y.unsqueeze(-1))
    q = cp.q_hat  # the central PIT band of that mass
    return test.icdf((1 - q) / 2), test.icdf((1 + q) / 2)


CASES: dict[str, tuple[Callable[[], Any], bool, OldApi]] = {
    "split": (lambda: SplitConformal(alpha=ALPHA), False, _old_point),
    "ensemble_batch": (lambda: EnsembleBatchCP(alpha=ALPHA), False, _old_point),
    "multi_target": (lambda: MultiTargetConformal(alpha=ALPHA), False, _old_point),
    "density": (lambda: DensityConformal(alpha=ALPHA), False, _old_point),
    "prevalence": (lambda: PrevalenceAdjustedCP(alpha=ALPHA), False, _old_point),
    "local": (lambda: LocalConformal(alpha=ALPHA), True, _old_local),
    "local_mad": (lambda: LocalConformalMAD(alpha=ALPHA), True, _old_mad),
    "cqr": (lambda: CQR(alpha=ALPHA), False, _old_cqr),
    "uacqr": (lambda: UACQR(alpha=ALPHA), False, _old_cqr),
    "monte_carlo": (lambda: MonteCarloConformal(alpha=ALPHA), False, _old_mc),
    "distributional": (lambda: DistributionalConformal(alpha=ALPHA), False, _old_dcp),
}


def _fit_call(name: str, n_cal: int, n_test: int, seed: int):
    make, local, _ = CASES[name]
    x, y, dist = _problem(n_cal + n_test, seed)
    cal, test = slice(0, n_cal), slice(n_cal, None)
    fit_kw = {"x": x[cal]} if local else {}
    call_kw = {"x": x[test]} if local else {}
    cp = make().fit(_take(dist, cal), y[cal], **fit_kw)
    return cp, cp(_take(dist, test), **call_kw), y[test]


@pytest.mark.parametrize("name", list(CASES))
def test_the_interval_of_the_output_is_the_conformal_set(name: str):
    make, _, old = CASES[name]
    x, y, dist = _problem(600, 0)
    cal, test = slice(0, 400), slice(400, None)
    cp, out, _ = _fit_call(name, 400, 200, 0)
    lower, upper = interval(out)
    old_lower, old_upper = old(make(), _take(dist, cal), y[cal], _take(dist, test), x[cal], x[test])
    torch.testing.assert_close(lower, old_lower.reshape(lower.shape), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(upper, old_upper.reshape(upper.shape), rtol=1e-9, atol=1e-9)
    # A Normal stays a Normal, with the rows of the input.
    assert type(out) is Normal and out.batch_shape == (200,)
    # alpha defaults to the calibrated level.
    assert interval(out, alpha=ALPHA)[1].equal(upper)


# Coverage of 1000 calibration and 4000 test rows, averaged over 5 splits, has a standard
# error of about 0.005; exact methods sit within 1 / (n + 1) above 1 - alpha.
CONSERVATIVE = {"prevalence", "local"}


@pytest.mark.parametrize("name", list(CASES))
def test_coverage_on_held_out_rows(name: str):
    covered = []
    for seed in range(5):
        _, out, y = _fit_call(name, 1000, 4000, seed + 10)
        lower, upper = interval(out)
        covered.append(((y >= lower) & (y <= upper)).double().mean())
    coverage = float(torch.stack(covered).mean())
    assert coverage >= 1 - ALPHA - 0.02
    if name not in CONSERVATIVE:
        assert coverage <= 1 - ALPHA + 1 / 1001 + 0.02


def test_point_predictions_get_the_law_of_the_residuals():
    x, y, _ = _problem(3000, 1)
    point = x.squeeze(-1)
    cp = SplitConformal(alpha=ALPHA).fit(point[:1000], y[:1000])
    out = cp(point[1000:])
    assert out.batch_shape == (2000,) and out.event_shape == ()
    lower, upper = interval(out)
    old = SplitConformal(alpha=ALPHA)
    old._calibrate(point[:1000], y[:1000])
    old_lower, old_upper = old._predict_interval(point[1000:])
    torch.testing.assert_close(lower, old_lower, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(upper, old_upper, rtol=1e-9, atol=1e-9)
    # At another level the output is close to that level's split-conformal set: its
    # shape is the law of the residuals, not a Normal.
    other = SplitConformal(alpha=0.5).fit(point[:1000], y[:1000])
    half_width = 0.5 * (interval(other(point[1000:]))[1] - interval(other(point[1000:]))[0])
    lo50, hi50 = interval(out, alpha=0.5)
    torch.testing.assert_close(0.5 * (hi50 - lo50), half_width, rtol=0.05, atol=0.0)
    # It has finite moments and a density.
    assert torch.isfinite(out.mean).all() and torch.isfinite(out.variance).all()
    assert torch.isfinite(out.log_prob(y[1000:])).all()


def test_a_point_model_calls_on_distributions_and_back():
    x, y, dist = _problem(1500, 2)
    cp = SplitConformal(alpha=ALPHA).fit(_take(dist, slice(0, 1000)), y[:1000])
    # fitted on distributions, called on their means: the same sets
    as_points = cp(dist.mean[1000:])
    as_dists = cp(_take(dist, slice(1000, None)))
    torch.testing.assert_close(interval(as_points)[0], interval(as_dists)[0])


def test_cqr_takes_pairs_of_quantiles():
    x, y, dist = _problem(1500, 3)
    pair = (
        torch.cat([dist.icdf(torch.tensor(0.05)), dist.icdf(torch.tensor(0.95))]).reshape(2, -1).T
    )
    cp = CQR(alpha=ALPHA).fit(pair[:1000], y[:1000])
    out = cp(pair[1000:])
    assert isinstance(out, QuantileDistribution) and out.batch_shape == (500, 1)
    old = CQR(alpha=ALPHA)
    old._calibrate(pair[:1000], y[:1000].unsqueeze(-1))
    old_lower, old_upper = old._predict_interval(pair[1000:])
    torch.testing.assert_close(interval(out)[0], old_lower, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(interval(out)[1], old_upper, rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError, match="lower then the upper"):
        cp(pair[1000:, :1])


def test_monte_carlo_takes_draws_and_scores_one_value_per_row():
    x, y, dist = _problem(1500, 4)
    draws = dist.sample((64,))  # [S, n]
    cp = MonteCarloConformal(alpha=ALPHA).fit(draws[:, :1000], y[:1000])
    # one normalised score per calibration row (dividing [n] scores by an [n, 1]
    # difficulty used to broadcast to [n, n])
    assert cp._cal_scores is not None and cp._cal_scores.shape == (1000,)
    out = cp(draws[:, 1000:])
    assert isinstance(out, Empirical) and out.batch_shape == (500,)
    lower, upper = interval(out)
    coverage = ((y[1000:] >= lower) & (y[1000:] <= upper)).double().mean()
    assert abs(float(coverage) - (1 - ALPHA)) < 0.05


def test_vector_targets_get_a_box_per_row():
    g = torch.Generator().manual_seed(5)
    mean = torch.randn(1200, 2, generator=g, dtype=torch.float64)
    y = mean + torch.randn(1200, 2, generator=g, dtype=torch.float64) * torch.tensor([1.0, 3.0])
    pred = Independent(Normal(mean, torch.ones_like(mean)), 1)

    def rows(sl: slice):
        return Independent(Normal(mean[sl], torch.ones_like(mean[sl])), 1)

    for cls in (SplitConformal, MultiTargetConformal):
        cp = cls(alpha=ALPHA).fit(rows(slice(0, 800)), y[:800])
        out = cp(rows(slice(800, None)))
        assert out.event_shape == (2,) and out.batch_shape == (400,)
        old = cls(alpha=ALPHA)
        old._calibrate(mean[:800], y[:800])
        old_lower, old_upper = old._predict_interval(mean[800:])
        torch.testing.assert_close(interval(out)[0], old_lower, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(interval(out)[1], old_upper, rtol=1e-9, atol=1e-9)
    assert pred.event_shape == (2,)


def test_mondrian_and_weighted_calls():
    x, y, dist = _problem(2000, 6)
    groups = (x.squeeze(-1) > 1.5).long()
    cal, test = slice(0, 1200), slice(1200, None)
    cp = SplitConformal(alpha=ALPHA).fit(_take(dist, cal), y[cal], groups=groups[cal])
    with pytest.raises(ValueError, match="groups"):
        cp(_take(dist, test))
    lower, upper = interval(cp(_take(dist, test), groups=groups[test]))
    for g in (0, 1):
        rows = groups[test] == g
        cov = ((y[test][rows] >= lower[rows]) & (y[test][rows] <= upper[rows])).double().mean()
        assert float(cov) > 1 - ALPHA - 0.05

    # constant weights give the unweighted sets
    w = torch.ones(1200, dtype=torch.float64)
    cpw = SplitConformal(alpha=ALPHA).fit(_take(dist, cal), y[cal], weights=w)
    same = cpw(_take(dist, test), test_weights=torch.ones(800, dtype=torch.float64))
    plain = SplitConformal(alpha=ALPHA).fit(_take(dist, cal), y[cal])(_take(dist, test))
    torch.testing.assert_close(interval(same)[1], interval(plain)[1])
    heavy = torch.ones(800, dtype=torch.float64)
    heavy[0] = 1e6  # a test weight that leaves no calibration mass: an unbounded set
    with pytest.warns(UserWarning, match="1 of 800 prediction sets are unbounded") as caught:
        out = cpw(_take(dist, test), test_weights=heavy)
    assert caught[0].filename == __file__  # the warning points at the call
    lower, upper = interval(out)
    assert lower[0] == -math.inf and upper[0] == math.inf
    torch.testing.assert_close(lower[1:], interval(same)[0][1:])
    torch.testing.assert_close(upper[1:], interval(same)[1][1:])
    assert bool(contains(out, torch.full((800,), 1e300, dtype=torch.float64))[0])
    # the unbounded row keeps its distribution; the bounds follow a selection of rows
    torch.testing.assert_close(out.mean[0], _take(dist, test).mean[0])
    picked = tree_map(lambda t: t[:3], out)
    assert interval(picked)[1][0] == math.inf and interval(picked)[1].shape == (3,)


def test_too_few_rows_raise_at_fit():
    x, y, dist = _problem(40, 7)
    with pytest.raises(ValueError, match="too few for alpha=0.01.*at least 99 rows"):
        SplitConformal(alpha=0.01).fit(_take(dist, slice(0, 40)), y)
    groups = torch.zeros(40, dtype=torch.long)
    groups[:3] = 1
    with pytest.raises(ValueError, match=r"group\(s\) \[1\]"):
        SplitConformal(alpha=ALPHA).fit(_take(dist, slice(0, 40)), y, groups=groups)
    # prevalence-adjusted groups have their own levels: 4 groups of 10 rows each get
    # alpha = 0.1 * sqrt(1/4) = 0.05, which needs 19 rows, not the 9 of alpha = 0.1
    with pytest.raises(ValueError, match=r"alpha=0.05 needs at least 19 rows"):
        PrevalenceAdjustedCP(alpha=ALPHA).fit(
            _take(dist, slice(0, 40)), y, groups=torch.arange(40) % 4
        )


def test_reused_calibration_rows_are_refused():
    x, y, dist = _problem(2000, 8)
    a, b = slice(0, 1000), slice(1000, None)
    scaler = VarianceTemperatureScaler().fit(_take(dist, a), y[a])
    with pytest.raises(ValueError, match="1000 of 1000 calibration rows were already used"):
        SplitConformal(alpha=ALPHA).fit(scaler(_take(dist, a)), y[a])
    # fresh rows are fine, and the output carries both fits
    cp = SplitConformal(alpha=ALPHA).fit(scaler(_take(dist, b)), y[b])
    out = cp(scaler(_take(dist, b)))
    with pytest.raises(ValueError, match="already used"):
        CQR(alpha=ALPHA).fit(out, y[b])
    # explicit ids are compared too, whatever the predictions
    ids = torch.arange(1000)
    scaler_ids = VarianceTemperatureScaler().fit(_take(dist, a), y[a], rows=ids)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal(alpha=ALPHA).fit(scaler_ids(_take(dist, b)), y[b], rows=ids)


def test_errors_name_the_predictor():
    x, y, dist = _problem(200, 9)
    with pytest.raises(RuntimeError, match="SplitConformal must be fitted before use"):
        SplitConformal(alpha=ALPHA)(dist)
    with pytest.raises(TypeError, match="needs their CDF"):
        DistributionalConformal(alpha=ALPHA).fit(dist.mean, y)
    coin = Bernoulli(probs=torch.full((200,), 0.5, dtype=torch.float64))
    with pytest.raises(TypeError, match="continuous"):
        DistributionalConformal(alpha=ALPHA).fit(coin, (y > 0).double())
    with pytest.raises(ValueError, match="y has shape"):
        SplitConformal(alpha=ALPHA).fit(dist, y[:100])
    # CV+ needs the fold of each row
    with pytest.raises(TypeError, match="folds"):
        CVPlus(alpha=ALPHA).fit(dist, y)  # type: ignore[call-arg]


def test_gradients_flow_to_the_test_predictions():
    x, y, dist = _problem(1200, 10)
    cp = CQR(alpha=ALPHA).fit(_take(dist, slice(0, 1000)), y[:1000])
    loc = dist.loc[1000:].clone().requires_grad_(True)
    out = cp(Normal(loc, dist.scale[1000:]))
    out.log_prob(y[1000:]).sum().backward()
    assert loc.grad is not None and torch.isfinite(loc.grad).all()
    assert math.isfinite(float(out.log_prob(y[1000:]).sum()))
