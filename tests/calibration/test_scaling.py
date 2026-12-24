"""VarianceTemperatureScaler: closed form, known parameters, noisy and wrong labels."""

import math

import pytest
import torch
from torch.distributions import Exponential, Independent, Laplace, Normal, StudentT

from torchregress.calibration import VarianceTemperatureScaler
from torchregress.distributions import contains
from torchregress.metrics import nll

DT = torch.float64


def _rows(n, seed=0, t=1.0, floor=0.0, power=0.0, df=None, unit=1.0):
    """Predictions with log-normal variances of median ``unit``, and errors of the stated law."""
    torch.manual_seed(seed)
    mean, v = torch.randn(n, dtype=DT), (0.8 * torch.randn(n, dtype=DT)).exp()
    true = t * v ** (1 + power) + floor
    z = (
        torch.randn(n, dtype=DT)
        if df is None
        else StudentT(torch.tensor(df, dtype=DT)).sample((n,))
    )
    s = math.sqrt(unit)
    return Normal(s * mean, s * v.sqrt()), s * (mean + true.sqrt() * z)


def test_temperature_is_the_mean_squared_standardized_error():
    pred, y = _rows(300, t=3.0)
    cal = VarianceTemperatureScaler().fit(pred, y)
    expected = ((y - pred.mean) ** 2 / pred.variance).mean()
    assert cal.temperature_ == pytest.approx(float(expected), rel=1e-12)
    out = cal(pred)
    assert isinstance(out, Normal)
    torch.testing.assert_close(out.variance, expected * pred.variance)
    torch.testing.assert_close(out.mean, pred.mean)
    assert (cal.floor_, cal.power_, cal.df_) == (0.0, 0.0, math.inf)


@pytest.mark.parametrize("unit", [1.0, 1e-12, 1e12])
def test_recovers_the_error_model_in_any_unit(unit):
    pred, y = _rows(40_000, t=1.5, floor=0.6, power=-0.3, unit=unit)
    cal = VarianceTemperatureScaler(floor=True, power=True).fit(pred, y)
    assert cal.temperature_ == pytest.approx(1.5, rel=0.1)
    assert cal.floor_ == pytest.approx(0.6 * unit, rel=0.15)
    assert cal.power_ == pytest.approx(-0.3, abs=0.06)
    v = pred.variance  # the attributes are the whole fit
    formula = cal.temperature_ * v * (v / cal.unit_) ** cal.power_ + cal.floor_
    torch.testing.assert_close(cal(pred).variance, formula)
    # A temperature alone leaves the sharpest predictions too narrow.
    sharp = pred.variance < pred.variance.quantile(0.1)
    plain = VarianceTemperatureScaler().fit(pred, y)
    inside, before = (contains(p, y, alpha=0.1)[sharp] for p in (cal(pred), plain(pred)))
    assert float(inside.double().mean()) == pytest.approx(0.9, abs=0.02)
    assert float(before.double().mean()) < 0.8


def test_fit_is_a_maximum_of_the_likelihood():
    pred, y = _rows(2000, t=1.5, floor=0.3, df=6.0)
    cal = VarianceTemperatureScaler(floor=True, power=True, student_t=True).fit(pred, y)
    best = float(nll(cal(pred), y))
    for name in ("temperature_", "floor_", "power_", "df_"):
        value = getattr(cal, name)
        for factor in (0.95, 1.05):
            setattr(cal, name, value * factor)
            assert float(nll(cal(pred), y)) > best
        setattr(cal, name, value)


def test_student_t_covers_at_two_levels():
    pred, y = _rows(20_000, t=2.0, df=4.0)
    cal = VarianceTemperatureScaler(student_t=True).fit(pred, y)
    assert cal.df_ == pytest.approx(4.0, abs=0.4) and isinstance(cal(pred), StudentT)
    for alpha in (0.32, 0.01):
        assert float(contains(cal(pred), y, alpha=alpha).double().mean()) == pytest.approx(
            1 - alpha, abs=0.012
        )
    gaussian = _rows(5000, seed=1)
    assert VarianceTemperatureScaler(student_t=True).fit(*gaussian).df_ > 30


def test_label_noise_is_not_attributed_to_the_model():
    pred, y = _rows(20_000, t=1.5)
    noise = 3.0 * torch.rand(20_000, dtype=DT)
    noisy = y + noise.sqrt() * torch.randn(20_000, dtype=DT)
    cal = VarianceTemperatureScaler().fit(pred, noisy, target_var=noise)
    assert cal.temperature_ == pytest.approx(1.5, rel=0.08)
    assert VarianceTemperatureScaler().fit(pred, noisy).temperature_ > 2.5


def test_wrong_labels_do_not_widen_the_predictions():
    pred, y = _rows(10_000, t=1.5)
    wrong = torch.rand(10_000) < 0.05
    y = torch.where(wrong, 100 * torch.rand(10_000, dtype=DT) - 50, y)
    assert VarianceTemperatureScaler().fit(pred, y).temperature_ > 20
    one = VarianceTemperatureScaler().fit(pred, y, inlier_prob=0.95)
    each = VarianceTemperatureScaler().fit(pred, y, inlier_prob=torch.where(wrong, 0.1, 0.99))
    assert one.temperature_ == pytest.approx(1.5, rel=0.08)
    assert each.temperature_ == pytest.approx(1.5, rel=0.08)
    sure = VarianceTemperatureScaler().fit(pred, y, inlier_prob=1.0)
    assert sure.temperature_ == pytest.approx(
        VarianceTemperatureScaler().fit(pred, y).temperature_, rel=1e-6
    )


def test_other_families_are_stretched_about_their_mean():
    base = Laplace(torch.randn(200, 2, dtype=DT), 1.0)
    y = base.mean + 3 * (base.sample() - base.mean)
    cal = VarianceTemperatureScaler().fit(Independent(base, 1), y)
    out = cal(Independent(base, 1))
    assert isinstance(out, Independent) and isinstance(out.base_dist, Laplace)
    torch.testing.assert_close(out.variance, cal.temperature_ * base.variance)
    skewed = Exponential(torch.ones(50))
    wide = VarianceTemperatureScaler().fit(Normal(torch.zeros(50), 1.0), 2 * torch.randn(50))(
        skewed
    )
    torch.testing.assert_close(wide.mean, skewed.mean)
    vector = Independent(Normal(torch.zeros(5, 2), 1.0), 1)
    t = VarianceTemperatureScaler(student_t=True).fit(vector, torch.randn(5, 2))(vector)
    assert t.batch_shape == (5,) and t.event_shape == (2,)


def test_mask_leaves_out_missing_targets():
    pred, y = _rows(400)
    keep = torch.rand(400) < 0.7
    masked = VarianceTemperatureScaler().fit(pred, y.masked_fill(~keep, math.nan), keep)
    kept = VarianceTemperatureScaler().fit(Normal(pred.loc[keep], pred.scale[keep]), y[keep])
    assert masked.temperature_ == pytest.approx(kept.temperature_, rel=1e-12)


def test_refusals():
    pred, y = _rows(20)
    with pytest.raises(RuntimeError, match="fit"):
        VarianceTemperatureScaler()(pred)
    with pytest.raises(ValueError, match="finite"):
        VarianceTemperatureScaler().fit(pred, y * math.nan)
    with pytest.raises(ValueError, match="variance"):
        VarianceTemperatureScaler().fit(Normal(y, torch.full((20,), math.inf)), y)
    with pytest.raises(ValueError, match="inlier_prob"):
        VarianceTemperatureScaler().fit(pred, y, inlier_prob=1.5)
    with pytest.raises(ValueError, match="target_var"):
        VarianceTemperatureScaler().fit(pred, y, target_var=-y.abs())
    with pytest.raises(ValueError, match="shape"):
        VarianceTemperatureScaler().fit(pred, y[:5])
    with pytest.raises(TypeError, match="Distribution"):
        VarianceTemperatureScaler().fit(y, y)
