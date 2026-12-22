"""The conformal predictors: ``cp.fit(pred, y)``, then ``cp(pred)``.

The interval of the output is checked against the formula of each predictor, with a sorted list
for the threshold, and its coverage on new rows by simulation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.distributions import Bernoulli, Independent, LogNormal, Normal

import torchregress.metrics as M
from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import CQR, CTI, CVPlus, DistributionalConformal, SplitConformal
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    contains,
    interval,
    tree_map,
)

ALPHA = 0.1
F64 = torch.float64


def _problem(n: int, seed: int) -> tuple[Tensor, Tensor, Normal]:
    """Noise that grows with ``x``, and predictions that are too narrow."""
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g, dtype=F64)
    sigma = 0.2 + 0.5 * x
    y = x + sigma * torch.randn(n, generator=g, dtype=F64)
    return x, y, Normal(x, 0.8 * sigma)


def _rows(pred: Any, idx: Any) -> Any:
    return tree_map(lambda t: t[idx], pred)


def _covered(out: Any, y: Tensor) -> float:
    lower, upper = interval(out)
    return float(((lower <= y) & (y <= upper)).double().mean())


Z = Normal(torch.zeros((), dtype=F64), 1.0)
# predictor -> its score of ``y`` under ``Normal(m, s)`` and its bounds at threshold ``q``
PREDICTORS: dict[str, tuple[Callable[..., Any], Callable, Callable]] = {
    "split": (
        SplitConformal,
        lambda y, m, s, z: (y - m).abs(),
        lambda q, m, s, z: (m - q, m + q),
    ),
    "split_normalized": (
        lambda **kw: SplitConformal(normalize=True, **kw),
        lambda y, m, s, z: (y - m).abs() / s,
        lambda q, m, s, z: (m - q * s, m + q * s),
    ),
    "cqr": (
        CQR,
        lambda y, m, s, z: (y - m).abs() - z * s,
        lambda q, m, s, z: (m - z * s - q, m + z * s + q),
    ),
    "cqr_normalized": (
        lambda **kw: CQR(normalize=True, **kw),
        lambda y, m, s, z: ((y - m).abs() - z * s) / (2 * z * s),
        lambda q, m, s, z: (m - z * s * (1 + 2 * q), m + z * s * (1 + 2 * q)),
    ),
    "distributional": (
        DistributionalConformal,
        lambda y, m, s, z: (y - m).abs() / s,
        lambda q, m, s, z: (m - q * s, m + q * s),
    ),
}


@pytest.mark.parametrize("name", list(PREDICTORS))
def test_the_interval_of_the_output_is_the_conformal_set(name: str) -> None:
    make, score, bounds = PREDICTORS[name]
    _, y, pred = _problem(600, 0)
    cal, new = slice(0, 400), slice(400, None)
    cp = make(alpha=ALPHA).fit(_rows(pred, cal), y[cal])
    out = cp(_rows(pred, new))
    z = float(Z.icdf(torch.tensor(1 - ALPHA / 2, dtype=F64)))
    scores = score(y[cal], pred.loc[cal], pred.scale[cal], z)
    q = scores.sort().values[math.ceil(401 * (1 - ALPHA)) - 1]
    torch.testing.assert_close(cp.threshold_, q)
    want = bounds(q, pred.loc[new], pred.scale[new], z)
    for got, ref in zip(interval(out), want, strict=True):  # the calibrated level by default
        torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)
    assert type(out) is Normal  # a Normal stays one, so that every score applies to it
    torch.testing.assert_close(out.mean, pred.loc[new], atol=1e-9, rtol=0)


# 60 splits of 200 calibration and 2,000 new rows: a standard error of 0.003 on the mean
@pytest.mark.parametrize("option", ["plain", "groups", "weights", "x"])
@pytest.mark.parametrize("name", [*PREDICTORS, "cti"])
def test_coverage_of_new_rows(name: str, option: str) -> None:
    make = CTI if name == "cti" else PREDICTORS[name][0]
    torch.manual_seed(0)
    hits = []
    for seed in range(60):
        x, y, pred = _problem(2200, 100 + seed)
        fit: dict[str, Tensor] = {}
        call: dict[str, Tensor] = {}
        cal, new = slice(0, 200), slice(200, None)
        if option == "groups":
            g = (x > 1.0).long()
            fit, call = {"groups": g[cal]}, {"groups": g[new]}
        if option == "x":
            fit, call = {"x": x[cal]}, {"x": x[new]}
        if option == "weights":  # the new rows have more noise: density ratio x / mean(x)
            keep = torch.rand(2200, dtype=F64) < x / 3
            keep[cal] = True
            w = x / 1.5
            fit, call = {"weights": w[cal]}, {"test_weights": w[new][keep[new]]}
            new = keep.nonzero()[200:, 0]
        cp = make(alpha=ALPHA).fit(_rows(pred, cal), y[cal], **fit)
        out = cp(_rows(pred, new), **call)
        hits.append(contains(out, y[new]).double().mean())
    # exact methods sit within 1 / (n + 1) above 1 - alpha, per group and per weight more
    assert 1 - ALPHA - 0.01 < float(torch.stack(hits).mean()) < 1 - ALPHA + 0.025


def test_groups_cover_each_group() -> None:
    x, y, pred = _problem(12_000, 6)
    g = (x > 1.5).long()
    cal, new = slice(0, 6000), slice(6000, None)
    grouped = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal], groups=g[cal])
    assert grouped.threshold_.shape == (2,) and grouped.groups_.tolist() == [0, 1]
    out = grouped(_rows(pred, new), groups=g[new])
    plain = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new))
    per_group = [_covered(_rows(out, g[new] == k), y[new][g[new] == k]) for k in (0, 1)]
    assert per_group == pytest.approx([0.9, 0.9], abs=0.02)
    assert _covered(_rows(plain, g[new] == 1), y[new][g[new] == 1]) < 0.86  # the noisy half


def test_local_weights_widen_where_the_errors_are_large() -> None:
    x, y, _ = _problem(4000, 6)
    cal, new = slice(0, 2000), slice(2000, None)
    torch.manual_seed(0)
    out = SplitConformal(alpha=ALPHA).fit(x[cal], y[cal], x=x[cal])(x[new], x=x[new])
    lower, upper = interval(out)
    noisy = x[new] > 1.5
    assert float((upper - lower)[noisy].mean()) > 1.7 * float((upper - lower)[~noisy].mean())
    for rows in (noisy, ~noisy):
        assert _covered(_rows(out, rows), y[new][rows]) == pytest.approx(0.9, abs=0.04)


def _vectors(n: int) -> tuple[Tensor, Independent]:
    g = torch.Generator().manual_seed(5)
    mean = torch.randn(n, 2, generator=g, dtype=F64)
    y = mean + torch.randn(n, 2, generator=g, dtype=F64) * torch.tensor([1.0, 3.0])
    return y, Independent(Normal(mean, torch.tensor([1.0, 2.0], dtype=F64).expand(n, 2)), 1)


@pytest.mark.parametrize("name", list(PREDICTORS))
def test_vector_targets_are_covered_together_or_one_by_one(name: str) -> None:
    make = PREDICTORS[name][0]
    y, pred = _vectors(6000)
    cal, new = slice(0, 2000), slice(2000, None)
    together = make(alpha=ALPHA).fit(_rows(pred, cal), y[cal])
    assert together.threshold_.shape == ()
    lower, upper = interval(together(_rows(pred, new)))
    inside = (lower <= y[new]) & (y[new] <= upper)
    assert lower.shape == (4000, 2)
    assert float(inside.all(-1).double().mean()) == pytest.approx(0.9, abs=0.02)

    each = make(alpha=ALPHA, per_target=True).fit(_rows(pred, cal), y[cal])
    assert each.threshold_.shape == (2,)
    out = each(_rows(pred, new))
    assert isinstance(out, Independent) and out.event_shape == (2,)
    share = contains(out, y[new]).double().mean(0)
    assert share.tolist() == pytest.approx([0.9, 0.9], abs=0.02)
    single = make(alpha=ALPHA).fit(_rows(pred.base_dist, cal), y[cal])  # batch [n, 2]: the same
    torch.testing.assert_close(single.threshold_, together.threshold_)


# ── unbounded sets ────────────────────────────────────────────────────────────


def test_a_new_row_with_most_of_the_weight_has_an_unbounded_set() -> None:
    _, y, pred = _problem(2000, 6)
    cal, new = slice(0, 1200), slice(1200, None)
    w = torch.ones(1200, dtype=F64)
    cp = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal], weights=w)
    same = cp(_rows(pred, new))
    plain = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new))
    torch.testing.assert_close(interval(same), interval(plain))
    heavy = torch.ones(800, dtype=F64)
    heavy[0] = 1e6
    with pytest.warns(UserWarning, match="1 of 800 prediction sets are unbounded") as caught:
        out = cp(_rows(pred, new), test_weights=heavy)
    assert caught[0].filename == __file__  # the warning points at the call
    lower, upper = interval(out)
    assert lower[0] == -math.inf and upper[0] == math.inf
    torch.testing.assert_close((lower[1:], upper[1:]), interval(_rows(same, slice(1, None))))
    assert bool(contains(out, torch.full((800,), 1e300, dtype=F64))[0])
    # that row keeps its distribution, and the bounds follow a selection of rows
    torch.testing.assert_close(out.mean[0], pred.mean[1200])
    assert interval(_rows(out, slice(0, 3)))[1][0] == math.inf


def test_too_few_rows_raise_at_fit() -> None:
    _, y, pred = _problem(40, 7)
    with pytest.raises(ValueError, match="too few calibration rows for alpha=0.01.*at least 99"):
        SplitConformal(alpha=0.01).fit(pred, y)
    groups = torch.zeros(40, dtype=torch.long)
    groups[:3] = 1
    with pytest.raises(ValueError, match=r"in group\(s\) \[1\]"):
        SplitConformal(alpha=ALPHA).fit(pred, y, groups=groups)


# ── what the predictors take ──────────────────────────────────────────────────


def test_points_get_the_law_of_the_residuals() -> None:
    x, y, _ = _problem(3000, 1)
    cal, new = slice(0, 1000), slice(1000, None)
    out = SplitConformal(alpha=ALPHA).fit(x[cal], y[cal])(x[new])
    assert out.batch_shape == (2000,) and out.event_shape == ()
    half = (y[cal] - x[cal]).abs().sort().values
    q = half[math.ceil(1001 * 0.9) - 1]
    torch.testing.assert_close(interval(out), (x[new] - q, x[new] + q))
    # at another level, nearly the split-conformal set of that level: the shape is the law of
    # the residuals, not a Normal
    lower, upper = interval(out, alpha=0.5)
    q50 = half[math.ceil(1001 * 0.5) - 1]
    torch.testing.assert_close((upper - lower) / 2, q50.expand(2000), rtol=0.05, atol=0.0)
    assert bool(torch.isfinite(out.mean).all()) and bool(torch.isfinite(out.variance).all())
    assert math.isfinite(float(M.nll(out, y[new])))


def test_a_mean_and_its_distribution_give_the_same_sets() -> None:
    _, y, pred = _problem(1500, 2)
    cp = SplitConformal(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000])
    new = _rows(pred, slice(1000, None))
    cp_points = SplitConformal(alpha=ALPHA).fit(pred.mean[:1000], y[:1000])
    torch.testing.assert_close(interval(cp_points(new.mean)), interval(cp(new)))


def test_cqr_on_predicted_quantiles_and_on_draws() -> None:
    _, y, pred = _problem(1500, 3)
    cal, new = slice(0, 1000), slice(1000, None)
    levels = torch.tensor([ALPHA / 2, 1 - ALPHA / 2], dtype=F64)
    bands = QuantileDistribution(levels, pred.icdf(levels[:, None]).T)
    out = CQR(alpha=ALPHA).fit(_rows(bands, cal), y[cal])(_rows(bands, new))
    want = interval(CQR(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new)))
    torch.testing.assert_close(interval(out), want, rtol=1e-9, atol=1e-9)
    torch.manual_seed(0)
    draws = Empirical(pred.sample((400,)))
    out = CQR(alpha=ALPHA).fit(_rows(draws, cal), y[cal])(_rows(draws, new))
    assert isinstance(out, Empirical) and out.batch_shape == (500,)
    assert _covered(out, y[new]) == pytest.approx(0.9, abs=0.04)


def test_distributional_intervals_keep_the_shape_and_the_support() -> None:
    """The central interval of the prediction itself, at a level that covers."""
    torch.manual_seed(0)
    y = LogNormal(torch.zeros(3000, dtype=F64), 1.0).sample()
    narrow = LogNormal(torch.zeros(3000, dtype=F64), 0.5)
    cp = DistributionalConformal(alpha=ALPHA).fit(_rows(narrow, slice(0, 1000)), y[:1000])
    out = cp(_rows(narrow, slice(1000, None)))
    lower, upper = interval(out)
    q = float(cp.threshold_)
    torch.testing.assert_close(lower.log(), torch.full_like(lower, -0.5 * q))
    torch.testing.assert_close(upper.log(), torch.full_like(upper, 0.5 * q))
    assert _covered(out, y[1000:]) == pytest.approx(0.9, abs=0.03)
    y[0] = -1.0  # no quantile of a log-normal reaches it
    cp.fit(_rows(narrow, slice(0, 1000)), y[:1000])
    y[:200] = -1.0
    with pytest.raises(ValueError, match="200 targets lie outside the support"):
        cp.fit(_rows(narrow, slice(0, 1000)), y[:1000])


def test_reused_calibration_rows_are_refused() -> None:
    _, y, pred = _problem(2000, 8)
    a, b = slice(0, 1000), slice(1000, None)
    scaler = VarianceTemperatureScaler().fit(_rows(pred, a), y[a])
    with pytest.raises(ValueError, match="1000 of 1000 calibration rows were already used"):
        SplitConformal(alpha=ALPHA).fit(scaler(_rows(pred, a)), y[a])
    out = SplitConformal(alpha=ALPHA).fit(scaler(_rows(pred, b)), y[b])(scaler(_rows(pred, b)))
    for predictor in (CQR(alpha=ALPHA), CTI(alpha=ALPHA)):  # the output carries both fits
        with pytest.raises(ValueError, match="already used"):
            predictor.fit(out, y[b])
    ids = torch.arange(1000)  # ids of the rows count, whatever the predictions
    scaler = VarianceTemperatureScaler().fit(_rows(pred, a), y[a], rows=ids)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal(alpha=ALPHA).fit(scaler(_rows(pred, b)), y[b], rows=ids)


def test_errors_say_what_to_do() -> None:
    _, y, pred = _problem(200, 9)
    with pytest.raises(RuntimeError, match="SplitConformal must be fitted before use"):
        SplitConformal(alpha=ALPHA)(pred)
    with pytest.raises(TypeError, match=r"QuantileDistribution\(\[0.05, 0.95\]"):
        CQR(alpha=ALPHA).fit(pred.mean, y)
    with pytest.raises(TypeError, match=r"Normal\(mu, sigma\)"):
        SplitConformal(normalize=True).fit(pred.mean, y)
    with pytest.raises(TypeError, match="the targets are a Normal; the prediction goes first"):
        SplitConformal().fit(torch.zeros(20), Normal(torch.zeros(20), 1.0))
    with pytest.raises(TypeError, match="DistributionalConformal needs a torch.distributions"):
        DistributionalConformal().fit(pred.mean, y)
    coin = Bernoulli(probs=torch.full((200,), 0.5, dtype=F64))
    with pytest.raises(TypeError, match="continuous"):
        DistributionalConformal().fit(coin, (y > 0).double())
    with pytest.raises(TypeError, match="that of draws has steps; use CQR"):
        DistributionalConformal().fit(Empirical(pred.sample((9,))), y)
    with pytest.raises(ValueError, match="y has shape"):
        SplitConformal().fit(pred, y[:100])
    with pytest.raises(ValueError, match="some scores are NaN"):
        SplitConformal().fit(pred, torch.where(y > 1, math.nan, y))
    with pytest.raises(ValueError, match=r"alpha must lie in \(0, 1\)"):
        SplitConformal(alpha=90)
    cp = SplitConformal().fit(pred, y)
    with pytest.raises(ValueError, match="pass groups= to fit and to the call"):
        cp(pred, groups=torch.zeros(200, dtype=torch.long))
    with pytest.raises(TypeError, match="was fitted on distributions, got a tensor"):
        cp(pred.mean)


def test_gradients_reach_the_new_predictions() -> None:
    _, y, pred = _problem(1200, 10)
    cp = CQR(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000])
    loc = pred.loc[1000:].clone().requires_grad_()
    out = cp(Normal(loc, pred.scale[1000:]))
    lower, upper = interval(out)
    (grad,) = torch.autograd.grad(lower.sum() + upper.sum(), loc)
    torch.testing.assert_close(grad, torch.full_like(loc, 2.0))
    M.nll(cp(Normal(loc, pred.scale[1000:])), y[1000:]).backward()
    assert loc.grad is not None and bool(torch.isfinite(loc.grad).all())


# ── CV+ ───────────────────────────────────────────────────────────────────────


def _cross_validated(n: int, k: int, m: int):
    g = torch.Generator().manual_seed(9)
    x = torch.randn(n + m, 1, generator=g, dtype=F64)
    y = 2 * x + torch.randn(n + m, 1, generator=g, dtype=F64)
    folds = torch.arange(n) % k
    slopes = [
        torch.linalg.lstsq(x[:n][folds != j], y[:n][folds != j]).solution.item() for j in range(k)
    ]
    held_out = x[:n, 0] * torch.tensor(slopes, dtype=F64)[folds]
    return y[:, 0], folds, held_out, [x[n:, 0] * slope for slope in slopes]


@pytest.mark.parametrize("k", [5, 60])
def test_cv_plus_bounds_are_its_order_statistics(k: int) -> None:
    """``k = n`` is the jackknife+."""
    n = 60 if k == 60 else 200
    y, folds, held_out, members = _cross_validated(n, k, 30)
    lower, upper = interval(
        CVPlus(SplitConformal(alpha=0.2)).fit(held_out, y[:n], folds=folds)(members)
    )
    scores = (y[:n] - held_out).abs().numpy()
    at = torch.stack(members).numpy()[folds]  # [n, m]
    low, high = math.floor(0.2 * (n + 1)), math.ceil(0.8 * (n + 1))
    np.testing.assert_allclose(lower, np.sort(at - scores[:, None], 0)[low - 1])
    np.testing.assert_allclose(upper, np.sort(at + scores[:, None], 0)[high - 1])


def test_cv_plus_members_as_a_list_a_tensor_or_distributions() -> None:
    y, folds, held_out, members = _cross_validated(200, 5, 30)
    cp = CVPlus(CQR(alpha=ALPHA)).fit(Normal(held_out, 0.3), y[:200], folds=folds)
    out = cp([Normal(m, 0.3) for m in members])
    stacked = cp(Normal(torch.stack(members), 0.3), dim=0)
    torch.testing.assert_close(interval(stacked), interval(out))
    assert out.batch_shape == (30,) and bool(torch.isfinite(out.log_prob(y[200:])).all())
    points = CVPlus().fit(held_out, y[:200], folds=folds)
    torch.testing.assert_close(
        interval(points(torch.stack(members, -1), dim=-1)), interval(points(members))
    )
    with pytest.raises(ValueError, match="fitted with 5 folds"):
        points(members[:3])
    with pytest.raises(ValueError, match="pass dim="):
        points(torch.stack(members))
    with pytest.raises(TypeError, match="of the kind that was fitted"):
        CVPlus().fit(Normal(held_out, 0.3), y[:200], folds=folds)(members)
    with pytest.raises(ValueError, match=r"folds must be \[200\] integers"):
        CVPlus().fit(held_out, y[:200], folds=torch.arange(10))
    with pytest.raises(TypeError, match="CVPlus takes SplitConformal, CQR"):
        CVPlus(CTI())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"fit\(pred, y, folds=folds\)"):
        CVPlus()(members)
