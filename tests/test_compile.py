"""Losses, operators and post-hoc calls under ``torch.compile(fullgraph=True)``.

A graph break fails the test. Each case is compiled with the ``aot_eager`` backend,
which traces the forward and backward graphs as the default backend does but skips code
generation, and must give the eager values and gradients. Checks on tensor values are
skipped while ``torch.compile`` traces (``torch.distributions`` skips its argument
checks there too), so the inputs here are valid ones.

Post-hoc objects are fitted (and test-time adapters updated) eagerly, since a fit runs
once on the calibration rows, and called inside the compiled function. Their outputs carry what they carry in eager mode:
the calibrated level and set, and the record of the steps that made them.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from torch import Tensor

from tests.test_device_parity import LOSS_CASES, _Rng
from torchregress.calibration import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceRestoringCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import (
    CQR,
    CTI,
    UACQR,
    CVPlus,
    DensityConformal,
    DistributionalConformal,
    EnsembleBatchCP,
    LocalConformal,
    LocalConformalMAD,
    MonteCarloConformal,
    MultiTargetConformal,
    MultivariateScoreConformal,
    PrevalenceAdjustedCP,
    R2CConformal,
    SplitConformal,
)
from torchregress.distributions import (
    Histogram,
    censor,
    contains,
    convolve,
    crps_closed_form,
    interval,
    marginal,
    mixture,
    tree_map,
    truncate,
)
from torchregress.joint import (
    GaussianJoint,
    JointConformal,
    MahalanobisScore,
    MarginalRecalibrator,
    ScaleRecalibrator,
)
from torchregress.test_time import DelayedLabelResidualAdapter, PosteriorLabelShiftAdapter

F64 = torch.float64
ALPHA = 0.2


@pytest.fixture(autouse=True)
def _compiled_code_without_argument_checks(monkeypatch: pytest.MonkeyPatch):
    # Dynamo does not trace torch's argument checks, and StudentT builds its Chi2 with the
    # default setting: compiled code that builds distributions runs with the checks off.
    monkeypatch.setattr(D.Distribution, "_validate_args", False)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _outputs(out: Any) -> list[Tensor]:
    """The tensors of ``out``, distributions and carried sets included."""
    if isinstance(out, D.Distribution):
        out = pytree.tree_flatten(out)[0]
    return [t for t in pytree.tree_leaves(out) if isinstance(t, Tensor)]


def _run(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], compiled: bool):
    """``fn(*args, **kwargs)`` and the gradient of its floating outputs with respect to
    the floating tensors of ``args[0]``."""
    fn = copy.deepcopy(fn)
    tracked: list[Tensor] = []

    def track(t: Any) -> Any:
        if isinstance(t, Tensor) and t.is_floating_point():
            t = t.detach().clone().requires_grad_(True)
            tracked.append(t)
        return t

    args = (pytree.tree_map(track, args[0]), *args[1:])
    if compiled:
        fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
    torch.manual_seed(0)
    values = _outputs(fn(*args, **kwargs))
    scored = [v for v in values if v.requires_grad]
    grads: list[Any] = []
    if scored:
        total = torch.stack([v.sum() for v in scored]).sum()
        grads = list(torch.autograd.grad(total, tracked, allow_unused=True))
    return values, grads


def _assert_compiles(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    want, want_grads = _run(fn, args, kwargs, compiled=False)
    got, got_grads = _run(fn, args, kwargs, compiled=True)
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, equal_nan=True)
    assert [g is None for g in got_grads] == [g is None for g in want_grads]
    for a, b in zip(got_grads, want_grads, strict=True):
        if a is not None:
            torch.testing.assert_close(a, b, equal_nan=True)


# --------------------------------------------------------------------------- losses

# The loss cases of the device parity tests. These losses choose their algorithm from
# the values of their inputs, which torch.compile cannot trace: strict xfails, so that a
# loss that starts to compile leaves the table.
_MULTISOURCE = "groups objects by their factorization and retries a failed one with more jitter"
_COPULA = "takes the complete-row or the ragged path from the mask"
NO_FULLGRAPH = {
    "PoissonGaussianLoss": "sums a number of count terms that depends on the rates",
    "MarginalizedMultiSourceGaussianNLLLoss": _MULTISOURCE,
    "MarginalizedMultiSourceGaussianNLLLoss[information]": _MULTISOURCE,
    "RobustMultiSourceGaussianNLLLoss": _MULTISOURCE,
    "GaussianCopulaSplineHead[intrinsic,ragged]": _COPULA,
    "GaussianCopulaSplineHead[intrinsic,complete]": _COPULA,
    "GaussianCopulaSplineHead[observed,ragged]": _COPULA,
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(reason=NO_FULLGRAPH[name], strict=True))
        if name in NO_FULLGRAPH
        else name
        for name in LOSS_CASES
    ],
)
def test_losses_compile(name: str) -> None:
    fn, args, kwargs = LOSS_CASES[name](_Rng())
    _assert_compiles(fn, *args, **kwargs)


# --------------------------------------------------------------------------- operators

N = 6
_Y = torch.linspace(-1.5, 2.0, N, dtype=F64)


def _theta() -> Tensor:
    return torch.linspace(-0.5, 1.0, N, dtype=F64)


OPERATORS: dict[str, Callable[[Tensor], Any]] = {
    "mixture": lambda t: mixture(
        [D.Normal(t, 1.0), D.Laplace(-t, 0.5)], logits=torch.zeros(N, 2, dtype=F64)
    ).log_prob(_Y),
    "mixture[dim]": lambda t: mixture(D.Normal(torch.stack([t, -t], -1), 1.0), dim=-1).cdf(_Y),
    "convolve[closed form]": lambda t: convolve(D.Normal(t, 1.0), D.Normal(0.0, 0.5)).log_prob(_Y),
    "convolve[quadrature]": lambda t: convolve(D.Laplace(t, 1.0), D.Normal(0.0, 0.5)).log_prob(_Y),
    "censor": lambda t: (
        censor(D.Normal(t, 1.0), -0.5, 1.0).log_prob(_Y.clamp(-0.5, 1.0)),
        crps_closed_form(censor(D.Normal(t, 1.0), -0.5, 1.0), _Y),
    ),
    "truncate": lambda t: (
        truncate(D.Normal(t, 1.0), -1.0, 2.0).log_prob(_Y.clamp(-1.0, 2.0)),
        truncate(D.Normal(t, 1.0), -1.0, 2.0).cdf(_Y),
        crps_closed_form(truncate(D.Normal(t, 1.0), -1.0, 2.0), _Y),
    ),
    "marginal": lambda t: marginal(
        D.MultivariateNormal(torch.stack([t, 0.5 * t], -1), torch.eye(2, dtype=F64)), 0
    ).log_prob(_Y),
    "interval[icdf]": lambda t: interval(D.Normal(t, 1.0), ALPHA),
    "interval[bisection]": lambda t: interval(
        D.MixtureSameFamily(
            D.Categorical(torch.ones(N, 2, dtype=F64)),
            D.Normal(torch.stack([t, t + 1.0], -1), 1.0),
        ),
        ALPHA,
    ),
    "contains": lambda t: contains(D.Normal(t, 1.0), _Y, ALPHA),
    "crps[StudentT]": lambda t: crps_closed_form(D.StudentT(5.0, t, 1.0), _Y),
    "tree_map": lambda t: tree_map(lambda v: v[:3], D.Normal(t, t.exp())).log_prob(_Y[:3]),
}


@pytest.mark.parametrize("name", list(OPERATORS))
def test_operators_compile(name: str) -> None:
    _assert_compiles(OPERATORS[name], _theta())


# --------------------------------------------------------------------------- post-hoc calls

N_CAL = 200


def _rows(n: int, seed: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g, dtype=F64)
    return x, x + (0.2 + 0.5 * x) * torch.randn(n, generator=g, dtype=F64)


def _model(x: Tensor) -> D.Normal:
    return D.Normal(x, 0.3 + 0.1 * x)


X_CAL, Y_CAL = _rows(N_CAL, 0)
X_TEST, Y_TEST = _rows(N, 1)


def _calibrator(make: Callable[[], Any], point: bool = False, covariates: bool = False):
    obj = make()
    pred = X_CAL if point else _model(X_CAL)
    obj.fit(pred, Y_CAL, X_CAL[:, None]) if covariates else obj.fit(pred, Y_CAL)
    if point:
        return obj, lambda x: obj(x)
    if covariates:
        return obj, lambda x: obj(_model(x), X_TEST[:, None]).cdf(Y_TEST)
    return obj, lambda x: obj(_model(x)).log_prob(Y_TEST)


def _interval_conformal(make: Callable[[], Any], local: bool = False):
    kw = {"x": X_CAL[:, None]} if local else {}
    cp = make().fit(_model(X_CAL), Y_CAL, **kw)
    test_kw = {"x": X_TEST[:, None]} if local else {}
    return cp, lambda x: interval(cp(_model(x), **test_kw))


def _level_set(cp: Any):
    cp.fit(_model(X_CAL), Y_CAL)
    return cp, lambda x: (contains(cp(_model(x)), Y_TEST), interval(cp(_model(x))))


def _histograms(x: Tensor) -> Histogram:
    edges = torch.linspace(-2.0, 6.0, 17, dtype=F64)
    return Histogram(edges, torch.softmax(-((edges[:-1] - x[:, None]) ** 2), -1))


def _r2c():
    cp = R2CConformal(alpha=ALPHA).fit(_histograms(X_CAL), Y_CAL)
    return cp, lambda x: (contains(cp(_histograms(x)), Y_TEST), interval(cp(_histograms(x))))


def _gaussian_2d(x: Tensor) -> D.MultivariateNormal:
    cov = torch.tensor([[0.3, 0.1], [0.1, 0.3]], dtype=F64)
    return D.MultivariateNormal(torch.stack([x, 0.5 * x], -1), cov)


def _ellipsoids():
    cp = MultivariateScoreConformal(alpha=ALPHA)
    cp.fit(_gaussian_2d(X_CAL), torch.stack([Y_CAL, 0.5 * Y_CAL], -1))
    y = torch.stack([Y_TEST, 0.5 * Y_TEST], -1)
    return cp, lambda x: (contains(cp(_gaussian_2d(x)), y), interval(cp(_gaussian_2d(x))))


def _joint(x: Tensor) -> GaussianJoint:
    cov = torch.tensor([[0.3, 0.1], [0.1, 0.3]], dtype=F64).expand(len(x), 2, 2)
    return GaussianJoint.from_covariance(torch.stack([x, 0.5 * x], -1), cov)


def _joint_call(make: Callable[[], Any], region: bool = False):
    obj = make().fit(_joint(X_CAL), torch.stack([Y_CAL, 0.5 * Y_CAL], -1))
    y = torch.stack([Y_TEST, 0.5 * Y_TEST], -1)
    if region:
        return obj, lambda x: contains(obj(_joint(x)), y)
    return obj, lambda x: obj(_joint(x)).log_prob(y)


def _cross_fitted(rows: bool = False):
    vts = VarianceTemperatureScaler().fit(_model(X_CAL), Y_CAL)
    cp = SplitConformal(alpha=ALPHA).fit(vts(_model(X_CAL)), Y_CAL, cv=4)
    if rows:  # the chain of steps follows the rows selected with tree_map
        return cp, lambda x: interval(cp(tree_map(lambda t: t[:3], vts(_model(x)))))
    return cp, lambda x: interval(cp(vts(_model(x))))


def _level_set_rows():
    cp = CTI(alpha=ALPHA).fit(_model(X_CAL), Y_CAL)
    # the calibrated set follows the rows selected with tree_map
    return cp, lambda x: contains(tree_map(lambda t: t[:3], cp(_model(x))), Y_TEST[:3])


def _cv_plus():
    folds = torch.arange(N_CAL) % 4
    members = torch.stack([X_CAL + 0.05 * k for k in range(4)])  # one model per fold
    oof = members[folds, torch.arange(N_CAL)]
    cp = CVPlus(alpha=ALPHA).fit(oof, Y_CAL, folds=folds)
    return cp, lambda x: interval(cp(torch.stack([x + 0.05 * k for k in range(4)]), dim=0))


def _residual_adapter(labelled: bool = True):
    adapter = DelayedLabelResidualAdapter(ema_beta=0.5)
    if labelled:  # fitted on one batch, then updated with another
        adapter.fit(_model(X_CAL[:100]), Y_CAL[:100])
        adapter.update(_model(X_CAL[100:]), y=Y_CAL[100:])
    return adapter, lambda x: adapter(_model(x)).log_prob(Y_TEST)


def _label_shift():
    adapter = PosteriorLabelShiftAdapter().fit(_histograms(X_CAL), Y_CAL)
    adapter.update(_histograms(X_TEST + 0.5))  # EM on a shifted batch
    return adapter, lambda x: adapter(_histograms(x)).cdf(Y_TEST)


POST_HOC: dict[str, Callable[[], tuple[Any, Callable[[Tensor], Any]]]] = {
    "VarianceTemperatureScaler": lambda: _calibrator(VarianceTemperatureScaler),
    "IsotonicMeanCalibrator": lambda: _calibrator(IsotonicMeanCalibrator),
    "IsotonicMeanCalibrator[point]": lambda: _calibrator(IsotonicMeanCalibrator, point=True),
    "PITCalibrator": lambda: _calibrator(PITCalibrator),
    "BinnedPITCalibrator": lambda: _calibrator(
        lambda: BinnedPITCalibrator(n_bins=2, min_count=40), covariates=True
    ),
    "VarianceRestoringCalibrator": lambda: _calibrator(VarianceRestoringCalibrator, point=True),
    "SplitConformal": lambda: _interval_conformal(lambda: SplitConformal(alpha=ALPHA)),
    "SplitConformal[cv=4]": _cross_fitted,
    "SplitConformal[cv=4, tree_map rows]": lambda: _cross_fitted(rows=True),
    "CQR": lambda: _interval_conformal(lambda: CQR(alpha=ALPHA)),
    "UACQR": lambda: _interval_conformal(lambda: UACQR(alpha=ALPHA)),
    "DistributionalConformal": lambda: _interval_conformal(
        lambda: DistributionalConformal(alpha=ALPHA)
    ),
    "MonteCarloConformal": lambda: _interval_conformal(lambda: MonteCarloConformal(alpha=ALPHA)),
    "DensityConformal": lambda: _interval_conformal(lambda: DensityConformal(alpha=ALPHA)),
    "EnsembleBatchCP": lambda: _interval_conformal(lambda: EnsembleBatchCP(alpha=ALPHA)),
    "MultiTargetConformal": lambda: _interval_conformal(lambda: MultiTargetConformal(alpha=ALPHA)),
    "PrevalenceAdjustedCP": lambda: _interval_conformal(
        lambda: PrevalenceAdjustedCP(alpha=ALPHA, n_bins=2)
    ),
    "LocalConformal": lambda: _interval_conformal(lambda: LocalConformal(alpha=ALPHA), True),
    "LocalConformalMAD": lambda: _interval_conformal(lambda: LocalConformalMAD(alpha=ALPHA), True),
    "CVPlus": _cv_plus,
    "CTI": lambda: _level_set(CTI(alpha=ALPHA)),
    "CTI[tree_map rows]": _level_set_rows,
    "R2CConformal": _r2c,
    "MultivariateScoreConformal": _ellipsoids,
    "JointConformal": lambda: _joint_call(
        lambda: JointConformal(MahalanobisScore(), alpha=ALPHA), region=True
    ),
    "ScaleRecalibrator": lambda: _joint_call(ScaleRecalibrator),
    "MarginalRecalibrator": lambda: _joint_call(MarginalRecalibrator),
    "DelayedLabelResidualAdapter": _residual_adapter,
    "DelayedLabelResidualAdapter[before labels]": lambda: _residual_adapter(labelled=False),
    "PosteriorLabelShiftAdapter": _label_shift,
}


@pytest.mark.parametrize("name", list(POST_HOC))
def test_post_hoc_calls_compile(name: str) -> None:
    _, call = POST_HOC[name]()
    _assert_compiles(call, X_TEST.clone())
