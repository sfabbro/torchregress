"""``tree_map`` carries what a prediction carries.

A conformal output carries its calibrated level, a level-set output its calibrated set,
and every post-hoc output the record of the steps that made it. ``tree_map`` maps them
as it maps the prediction: rows that are selected, cast or concatenated keep their
calibration. torch's own pytree functions and the operators drop them.
"""

from __future__ import annotations

import pytest
import torch
import torch.utils._pytree as pytree
from torch import Tensor
from torch.distributions import Distribution, MultivariateNormal, Normal

from torchregress.conformal import CTI, MultivariateScoreConformal, R2CConformal, SplitConformal
from torchregress.distributions import Histogram, contains, interval, mixture, tree_map
from torchregress.joint import GaussianJoint, JointConformal, MahalanobisScore

ALPHA = 0.2
F64 = torch.float64
IDX = torch.tensor([0, 3, 4, 9])
CARRIED = ("_torchregress_alpha", "_torchregress_set", "_torchregress_provenance")


def _rows(n: int, seed: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g, dtype=F64)
    return x, x + (0.2 + 0.5 * x) * torch.randn(n, generator=g, dtype=F64)


def _model(x: Tensor) -> Normal:
    return Normal(x, 0.3 + 0.1 * x)


X_CAL, Y_CAL = _rows(300, 0)
X_TEST, Y_TEST = _rows(40, 1)


def _close(got: tuple[Tensor, Tensor], want: tuple[Tensor, Tensor]) -> None:
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b)


def _twice(t: Tensor) -> Tensor:
    return torch.cat([t, t])


def test_the_level_follows_rows_casts_and_concatenation():
    out = SplitConformal(alpha=ALPHA).fit(_model(X_CAL), Y_CAL)(_model(X_TEST))
    lower, upper = interval(out)
    rows = tree_map(lambda t: t[IDX], out)
    _close(interval(rows), (lower[IDX], upper[IDX]))
    _close(interval(tree_map(lambda t: t.float(), out)), (lower.float(), upper.float()))
    _close(
        interval(tree_map(lambda a, b: torch.cat([a, b]), rows, rows)),
        (
            _twice(lower[IDX]),
            _twice(upper[IDX]),
        ),
    )
    # a level the predictions do not share is dropped
    other = SplitConformal(alpha=0.1).fit(_model(X_CAL), Y_CAL)(_model(X_TEST))
    assert getattr(tree_map(lambda a, b: torch.cat([a, b]), out, other), CARRIED[0], None) is None
    # as by torch's own pytree functions
    assert getattr(pytree.tree_map(lambda t: t[IDX], out), CARRIED[0], None) is None


def _cti() -> tuple[Distribution, Tensor]:
    return CTI(alpha=ALPHA).fit(_model(X_CAL), Y_CAL)(_model(X_TEST)), Y_TEST


def _histograms(x: Tensor) -> Histogram:
    edges = torch.linspace(-2.0, 6.0, 17, dtype=F64)
    return Histogram(edges, torch.softmax(-((edges[:-1] - x[:, None]) ** 2), -1))


def _r2c() -> tuple[Distribution, Tensor]:
    return R2CConformal(alpha=ALPHA).fit(_histograms(X_CAL), Y_CAL)(_histograms(X_TEST)), Y_TEST


def _ellipsoids() -> tuple[Distribution, Tensor]:
    cov = torch.tensor([[0.3, 0.1], [0.1, 0.3]], dtype=F64)

    def mvn(x: Tensor) -> MultivariateNormal:
        return MultivariateNormal(torch.stack([x, 0.5 * x], -1), cov)

    cp = MultivariateScoreConformal(alpha=ALPHA).fit(mvn(X_CAL), torch.stack([Y_CAL, Y_CAL], -1))
    return cp(mvn(X_TEST)), torch.stack([Y_TEST, Y_TEST], -1)


LEVEL_SETS = {"CTI": _cti, "R2CConformal": _r2c, "MultivariateScoreConformal": _ellipsoids}


@pytest.mark.parametrize("name", list(LEVEL_SETS))
def test_level_sets_follow_rows_casts_and_concatenation(name: str):
    out, y = LEVEL_SETS[name]()
    inside = contains(out, y)
    lower, upper = interval(out)
    rows = tree_map(lambda t: t[IDX], out)
    assert contains(rows, y[IDX]).equal(inside[IDX])
    _close(interval(rows), (lower[IDX], upper[IDX]))
    both = tree_map(lambda a, b: torch.cat([a, b]), rows, rows)
    assert contains(both, _twice(y[IDX])).equal(_twice(inside[IDX]))
    single = tree_map(lambda t: t.float() if t.is_floating_point() else t, out)
    assert contains(single, y.float()).shape == inside.shape
    _close(interval(single), (lower.float(), upper.float()))


def test_sets_that_cannot_follow_raise():
    cti, _ = _cti()
    with pytest.raises(TypeError, match="some of these predictions carry a calibrated set"):
        tree_map(lambda a, b: torch.cat([a, b]), cti, _model(X_TEST))
    r2c, _ = _r2c()
    with pytest.raises(TypeError, match="not a change of batch shape"):
        tree_map(lambda a, b: torch.stack([a, b]), r2c, r2c)
    cov = torch.tensor([[0.3, 0.1], [0.1, 0.3]], dtype=F64)

    def joint(x: Tensor) -> GaussianJoint:
        return GaussianJoint.from_covariance(torch.stack([x, x], -1), cov.expand(len(x), 2, 2))

    region = JointConformal(MahalanobisScore(), alpha=ALPHA).fit(
        joint(X_CAL), torch.stack([Y_CAL, Y_CAL], -1)
    )(joint(X_TEST))
    with pytest.raises(TypeError, match="does not follow tree_map"):
        tree_map(lambda d: d.select(IDX), region)


def test_operators_build_distributions_that_carry_nothing():
    cti, _ = _cti()
    assert all(hasattr(cti, name) for name in CARRIED)
    assert not any(hasattr(mixture([cti, cti]), name) for name in CARRIED)
