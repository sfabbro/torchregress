"""CPU vs. accelerator parity for public losses and metrics.

Every test in this module carries the ``cuda`` marker.  By default the target
device is ``cuda`` (the tests are skipped when CUDA is unavailable, see
``conftest.py``).  Set ``TORCHREGRESS_PARITY_DEVICE`` to choose another target;
in particular ``TORCHREGRESS_PARITY_DEVICE=cpu pytest -m cuda`` compares CPU
with CPU, which still validates the input builders below and catches dtype
bugs (e.g. a float32 tensor created inside ``forward`` for float64 inputs).

For each curated loss / metric a small deterministic float64 case is built on
CPU, evaluated on CPU (value, and for losses the gradient w.r.t. ``y_pred``),
then the inputs and the module are moved to the target device and re-evaluated.
A float32 variant uses looser tolerances.

Known library bugs are recorded as strict ``xfail`` entries in
the ``XFAIL_*`` tables rather than being fixed here.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

import torchregress.conformal as CP
import torchregress.inference as INF
import torchregress.losses as L
import torchregress.metrics as M
from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    contains,
    interval,
)
from torchregress.models import GaussianCopulaSplineHead

pytestmark = pytest.mark.cuda

TARGET_DEVICE = os.environ.get("TORCHREGRESS_PARITY_DEVICE", "cuda")

N = 8  # batch size used by the builders
D = 3  # feature dimension used by the multivariate builders

# (rtol, atol) per dtype.
TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-5, 1e-6),
    torch.float32: (1e-3, 1e-4),
}
DTYPES = [torch.float64, torch.float32]
DTYPE_IDS = ["f64", "f32"]

Built = tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]
Builder = Callable[["_Rng"], Built]


# --------------------------------------------------------------------------- #
# Deterministic input helpers (always float64 on CPU)
# --------------------------------------------------------------------------- #
class _Rng:
    """Seeded CPU generator producing float64 tensors."""

    def __init__(self, seed: int = 0) -> None:
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def normal(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=self.g, dtype=torch.float64)

    def uniform(self, *shape: int, lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(*shape, generator=self.g, dtype=torch.float64)

    def positive(self, *shape: int) -> torch.Tensor:
        return self.uniform(*shape, lo=0.5, hi=2.0)

    def counts(self, *shape: int, high: int = 6) -> torch.Tensor:
        return torch.randint(0, high, shape, generator=self.g).to(torch.float64)

    def mask(self, *shape: int) -> torch.Tensor:
        m = torch.rand(*shape, generator=self.g) > 0.25
        m.view(-1)[0] = True
        return m

    def ints(self, *shape: int, high: int) -> torch.Tensor:
        return torch.randint(0, high, shape, generator=self.g)

    def spd(self, n: int, d: int) -> torch.Tensor:
        a = self.normal(n, d, d)
        eye = torch.eye(d, dtype=torch.float64, device="cpu")
        return a @ a.transpose(-1, -2) / d + eye

    def sorted_cols(self, n: int, k: int, *tail: int) -> torch.Tensor:
        """``[n, k, *tail]`` with strictly increasing values along dim 1."""
        base = torch.cumsum(self.uniform(n, k, *tail, lo=0.2, hi=1.0), dim=1)
        return base - base.mean(dim=1, keepdim=True)


def _as(obj: Any, device: str | torch.device, dtype: torch.dtype) -> Any:
    """Recursively move tensors to ``device``; cast floating tensors to ``dtype``."""
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            return obj.detach().to(device=device, dtype=dtype)
        return obj.detach().to(device=device)
    if isinstance(obj, dict):
        return {k: _as(v, device, dtype) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_as(v, device, dtype) for v in obj)
    if isinstance(obj, list):
        return [_as(v, device, dtype) for v in obj]
    return obj


def _leaves(obj: Any) -> list[torch.Tensor]:
    """Flatten nested outputs into a list of tensors (python scalars become tensors)."""
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, bool | int | float):
        return [torch.tensor(float(obj), dtype=torch.float64)]
    if isinstance(obj, dict):
        out: list[torch.Tensor] = []
        for k in sorted(obj, key=str):
            out.extend(_leaves(obj[k]))
        return out
    if isinstance(obj, tuple | list):
        out = []
        for v in obj:
            out.extend(_leaves(v))
        return out
    if hasattr(obj, "__dict__"):
        return _leaves({k: v for k, v in vars(obj).items() if not k.startswith("_")})
    raise TypeError(f"cannot flatten output of type {type(obj).__name__}")


def _prepare(fn: Callable[..., Any], device: str, dtype: torch.dtype) -> Callable[..., Any]:
    """Deep-copy ``fn`` (so both devices start from identical state) and move it."""
    fn = copy.deepcopy(fn)
    if isinstance(fn, nn.Module):
        fn = fn.to(device=device, dtype=dtype)
    return fn


def _evaluate(
    build: Builder,
    device: str,
    dtype: torch.dtype,
    *,
    grad: bool,
) -> tuple[Any, list[torch.Tensor | None]]:
    """Build a case on CPU, move it to ``device`` / ``dtype`` and evaluate it."""
    fn, args, kwargs = build(_Rng())
    fn = _prepare(fn, device, dtype)
    args = _as(args, device, dtype)
    kwargs = _as(kwargs, device, dtype)
    inputs: list[torch.Tensor] = []
    if grad and args:

        def _track(t: torch.Tensor) -> torch.Tensor:
            if t.is_floating_point():
                t = t.clone().requires_grad_(True)
                inputs.append(t)
            return t

        first = args[0]
        if isinstance(first, torch.Tensor):
            first = _track(first)
        elif isinstance(first, tuple | list):
            first = type(first)(_track(t) if isinstance(t, torch.Tensor) else t for t in first)
        args = (first, *args[1:])
    out = fn(*args, **kwargs)
    grads: list[torch.Tensor | None] = []
    if inputs:
        value = out if isinstance(out, torch.Tensor) else _leaves(out)[0]
        if value.requires_grad:
            grads = list(torch.autograd.grad(value.sum(), inputs, allow_unused=True))
        else:
            grads = [None] * len(inputs)
    return out, grads


def _assert_parity(build: Builder, dtype: torch.dtype, *, grad: bool) -> None:
    rtol, atol = TOLERANCES[dtype]
    ref, ref_grads = _evaluate(build, "cpu", dtype, grad=grad)
    got, got_grads = _evaluate(build, TARGET_DEVICE, dtype, grad=grad)
    ref_leaves, got_leaves = _leaves(ref), _leaves(got)
    assert len(ref_leaves) == len(got_leaves)
    for a, b in zip(ref_leaves, got_leaves, strict=True):
        assert a.shape == b.shape
        torch.testing.assert_close(
            b.detach().cpu().to(a.dtype), a.detach(), rtol=rtol, atol=atol, equal_nan=True
        )
    assert len(ref_grads) == len(got_grads)
    for a, b in zip(ref_grads, got_grads, strict=True):
        assert (a is None) == (b is None)
        if a is not None and b is not None:
            torch.testing.assert_close(
                b.detach().cpu().to(a.dtype), a.detach(), rtol=rtol, atol=atol, equal_nan=True
            )


def _assert_device_and_dtype(build: Builder, dtype: torch.dtype, *, grad: bool) -> None:
    """Outputs (and gradients) live on the target device and keep the input dtype.

    The dtype check only applies when the case has floating-point tensor inputs: rates
    computed from purely integer inputs (e.g. ordinal labels) have no dtype to preserve.
    """
    out, grads = _evaluate(build, TARGET_DEVICE, dtype, grad=grad)
    _, args, kwargs = build(_Rng())
    has_float_input = any(t.is_floating_point() for t in _leaves_tensors_only((args, kwargs)))
    target = torch.device(TARGET_DEVICE)
    for t in [*_leaves_tensors_only(out), *(g for g in grads if g is not None)]:
        assert t.device.type == target.type, f"output on {t.device}, expected {target}"
        if t.is_floating_point() and has_float_input:
            assert t.dtype == dtype, f"output dtype {t.dtype} != input dtype {dtype}"


def _leaves_tensors_only(obj: Any) -> list[torch.Tensor]:
    """Like ``_leaves`` but drops python scalars (they carry no device / dtype)."""
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        return [t for k in sorted(obj, key=str) for t in _leaves_tensors_only(obj[k])]
    if isinstance(obj, tuple | list):
        return [t for v in obj for t in _leaves_tensors_only(v)]
    if hasattr(obj, "__dict__") and not isinstance(obj, bool | int | float):
        return _leaves_tensors_only({k: v for k, v in vars(obj).items() if not k.startswith("_")})
    return []


# --------------------------------------------------------------------------- #
# Loss cases:  name -> builder(rng) -> (module_or_fn, args, kwargs)
# The gradient is checked w.r.t. the floating tensors in ``args[0]`` (y_pred).
# --------------------------------------------------------------------------- #
def _point(cls: Callable[..., Any], **init: Any) -> Builder:
    """Point-prediction loss on ``[N, 1]`` with a mask and weights."""

    def build(r: _Rng) -> Built:
        return (
            cls(**init),
            (r.normal(N, 1), r.normal(N, 1)),
            {"mask": r.mask(N, 1), "weights": r.uniform(N, 1, lo=0.5, hi=1.5)},
        )

    return build


def _positive_support(cls: Callable[..., Any], *, shape: int = 2, **init: Any) -> Builder:
    """Gamma / inverse Gaussian: positive predictions and strictly positive targets (y > 0)."""

    def build(r: _Rng) -> Built:
        return cls(**init), (r.positive(N, shape), r.positive(N, shape)), {}

    return build


def _positive_rate(cls: Callable[..., Any], *, shape: int = 2, **init: Any) -> Builder:
    """Count-like losses: positive predictions, integer-valued float targets."""

    def build(r: _Rng) -> Built:
        return cls(**init), (r.positive(N, shape), r.counts(N, shape)), {}

    return build


def _family(cls: Callable[..., Any], k: int) -> Builder:
    """Flexible-shape families: ``y_pred`` has ``k`` unconstrained parameters."""

    def build(r: _Rng) -> Built:
        return (
            cls(),
            (0.5 * r.normal(N, k), r.normal(N, 1)),
            {"weights": r.uniform(N, 1, lo=0.5, hi=1.5)},
        )

    return build


def _quantile_stack(cls: Callable[..., Any], levels: list[float], **init: Any) -> Builder:
    def build(r: _Rng) -> Built:
        return (
            cls(levels, **init),
            (r.sorted_cols(N, len(levels), 2), r.normal(N, 2)),
            {"mask": r.mask(N, 2), "weights": r.uniform(N, 2, lo=0.5, hi=1.5)},
        )

    return build


def _adaptive_quantile(r: _Rng) -> Built:
    """AdaQR: 3 sorted quantiles plus one raw scale column, two targets."""
    q = r.sorted_cols(N, 3, 2)
    return (
        L.AdaptiveQuantileLoss(3),
        (torch.cat([q, r.normal(N, 1, 2)], dim=1), r.normal(N, 2)),
        {"mask": r.mask(N, 2), "weights": r.uniform(N, 2, lo=0.5, hi=1.5)},
    )


def _mdn(cls: Callable[..., Any], cov: str) -> Builder:
    def build(r: _Rng) -> Built:
        k, f = 3, 2
        width = k + 2 * k * f if cov == "diagonal" else k + k * f + k * f * (f + 1) // 2
        return (
            cls(n_components=k, n_features=f, covariance_type=cov),
            (
                0.5 * r.normal(N, width),
                r.normal(N, f),
            ),
            {},
        )

    return build


def _censor_inputs(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    target = r.positive(N, 1)
    censoring = r.ints(N, 1, high=3) - 1  # {-1, 0, 1}
    return target, censoring


def _aft(r: _Rng) -> Built:
    target, censoring = _censor_inputs(r)
    return (
        L.AFTLoss(),
        ((r.normal(N, 1), 0.3 * r.normal(N, 1)), target),
        {"censoring": censoring},
    )


def _censored_quantile(r: _Rng) -> Built:
    target, censoring = _censor_inputs(r)
    return L.CensoredQuantileLoss(quantile=0.7), (r.normal(N, 1), target), {"censoring": censoring}


def _gaussian_packed(r: _Rng) -> Built:
    return L.GaussianNLLLoss(), (r.normal(N, 2), r.normal(N, 1)), {"weights": r.uniform(N, 1)}


def _gaussian_tuple(r: _Rng) -> Built:
    return (
        L.GaussianNLLLoss(log_variance=False),
        ((r.normal(N, D), r.positive(N, D)), r.normal(N, D)),
        {"mask": r.mask(N, D)},
    )


def _gaussian_fixed_var(r: _Rng) -> Built:
    return L.GaussianNLLLoss(fixed_variance=0.5), (r.normal(N, 1), r.normal(N, 1)), {}


def _gaussian_crps(r: _Rng) -> Built:
    return L.GaussianCRPSLoss(), (r.normal(N, 2), r.normal(N, 1)), {}


def _beta_nll(r: _Rng) -> Built:
    return L.BetaNLLLoss(beta=0.5), (r.normal(N, 2), r.normal(N, 1)), {}


def _faithful(r: _Rng) -> Built:
    return L.FaithfulGaussianLoss(), (r.normal(N, 2), r.normal(N, 1)), {}


def _mvn(r: _Rng) -> Built:
    return (
        L.MultivariateGaussianLoss(),
        ((r.normal(N, D), r.spd(N, D)), r.normal(N, D)),
        {},
    )


def _lowrank(r: _Rng) -> Built:
    return (
        L.LowRankGaussianLoss(),
        ((r.normal(N, D), 0.5 * r.normal(N, D, 2), r.positive(N, D)), r.normal(N, D)),
        {},
    )


def _gw_bound(r: _Rng) -> Built:
    return (
        L.GaussianWassersteinBoundLoss(),
        (r.normal(N, D), r.normal(N, D)),
        {"pred_covariance": r.spd(N, D), "target_covariance": r.spd(N, D)},
    )


def _evidential(r: _Rng) -> Built:
    return L.EvidentialRegressionLoss(), (r.normal(N, 4), r.normal(N, 1)), {}


def _evidential_tuple(r: _Rng) -> Built:
    return (
        L.EvidentialRegressionLoss(unconstrained_inputs=False),
        (
            (r.normal(N, 1), r.positive(N, 1), 1.0 + r.positive(N, 1), r.positive(N, 1)),
            r.normal(N, 1),
        ),
        {},
    )


def _zip(r: _Rng) -> Built:
    return (
        L.ZeroInflatedPoissonNLLLoss(),
        ((0.5 * r.normal(N, 2), r.normal(N, 2)), r.counts(N, 2)),
        {},
    )


def _poisson_gaussian(cls: Callable[..., Any], **init: Any) -> Builder:
    def build(r: _Rng) -> Built:
        return cls(**init), (0.5 * r.normal(N, 2) + 2.0, r.positive(N, 2) * 8.0), {}

    return build


def _poisson_gaussian_convolution(r: _Rng) -> Built:
    rate = r.positive(N, 2) * 8.0
    target = 1.5 * rate + 2.0 + 2.0 * r.normal(N, 2)
    target[0, 0] = 400.0  # far outlier row
    loss = L.PoissonGaussianLoss(gain=1.5, offset=2.0, read_noise_variance=4.0)
    return loss, (rate, target), {}


class _MultiSourceCase(nn.Module):
    """Pack plain tensors into ``PackedObservations`` so ``_as`` can move them."""

    def __init__(self, loss: nn.Module) -> None:
        super().__init__()
        self.loss = loss

    def forward(
        self,
        params: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        values: torch.Tensor,
        jacobian: torch.Tensor,
        covariance: torch.Tensor,
        mask: torch.Tensor,
        block_ids: torch.Tensor,
    ) -> torch.Tensor:
        mean, lower, offset = params
        mapped = torch.einsum("bkd,bd->bk", jacobian, mean) + offset
        obs = L.PackedObservations(values, mapped, jacobian, covariance, mask, block_ids)
        return self.loss(mean, lower, obs)


def _multisource(loss: nn.Module) -> Builder:
    """Ragged 5-slot, 3-block problem with within-block correlated noise (D=2)."""

    def build(r: _Rng) -> Built:
        k, dims = 5, 2
        blocks = torch.tensor([0, 0, 1, 2, 2])
        same = (blocks[:, None] == blocks[None, :]).to(torch.float64)
        corr = torch.eye(k, dtype=torch.float64) + 0.3 * (same - torch.eye(k, dtype=torch.float64))
        sigma = r.uniform(N, k, lo=0.2, hi=0.6)
        mask = r.mask(N, k)
        values = r.normal(N, k).masked_fill(~mask, float("nan"))
        lower = torch.tril(0.3 * r.normal(N, dims, dims), -1) + torch.diag_embed(
            r.positive(N, dims)
        ).to(device="cpu", dtype=torch.float64)
        params = (r.normal(N, dims), lower, 0.1 * r.normal(N, k))
        covariance = sigma[:, :, None] * corr * sigma[:, None, :]
        args = (params, values, r.normal(N, k, dims), covariance, mask, blocks.expand(N, k))
        return _MultiSourceCase(loss), args, {}

    return build


def _conformal(method: str) -> Builder:
    def build(r: _Rng) -> Built:
        if method == "split":
            return L.ConformalLoss(method="split"), (r.normal(N, 1), r.normal(N, 1)), {}
        pred = r.normal(N, 1) + torch.tensor([-1.0, 1.0], dtype=torch.float64)
        return L.ConformalLoss(method=method, alpha=0.2), (pred, r.normal(N, 1)), {}

    return build


def _transformed(cls: Callable[..., Any], **init: Any) -> Builder:
    def build(r: _Rng) -> Built:
        return (
            cls(**init),
            (r.normal(N, 1).abs() + 0.5, r.positive(N, 1)),
            {"mask": r.mask(N, 1)},
        )

    return build


def _balanced_mse(r: _Rng) -> Built:
    edges = torch.linspace(-3.0, 3.0, 5, dtype=torch.float64)
    loss = L.BalancedMSELoss(edges).fit(r.normal(64, 1))
    return loss, (r.normal(N, 1), r.normal(N, 1)), {}


def _bin_reweighted(r: _Rng) -> Built:
    loss = L.BinReweightedMSELoss(num_bins=4).fit(r.normal(64, 1))
    return loss, (r.normal(N, 1), r.normal(N, 1)), {}


def _focal_r(r: _Rng) -> Built:
    return L.FocalRLoss(), (r.normal(N, 1), r.normal(N, 1)), {}


def _lds(r: _Rng) -> Built:
    loss = L.LDSLoss()
    loss.fit(r.normal(64, 1))
    return loss, (r.normal(N, 1), r.normal(N, 1)), {}


def _density_weighted(r: _Rng) -> Built:
    loss = L.DensityWeightedLoss()
    loss.fit_density(r.normal(64, 1))
    return loss, (r.normal(N, 1), r.normal(N, 1)), {}


def _ordinal(cls: Callable[..., Any], *, cumulative: bool) -> Builder:
    def build(r: _Rng) -> Built:
        k = 5
        width = k - 1 if cumulative else k
        return cls(), (r.normal(N, width), r.ints(N, high=k)), {}

    return build


def _wasserstein1d(r: _Rng) -> Built:
    return (
        L.DiscreteWasserstein1Loss(bin_edges=torch.linspace(-2.0, 2.0, 6, dtype=torch.float64)),
        (r.normal(N, 5), r.normal(N, 1)),
        {},
    )


def _rank_n_contrast(r: _Rng) -> Built:
    return L.RankNContrastLoss(), (r.normal(N, 4), r.normal(N)), {}


def _tweedie_fn(r: _Rng) -> Built:
    return L.tweedie_loss, (r.positive(N, 1), r.positive(N, 1)), {"p": 1.4}


def _quantile_fn(r: _Rng) -> Built:
    return L.quantile_loss, (r.normal(N, 1), r.normal(N, 1)), {"quantile": 0.3}


def _expectile_fn(r: _Rng) -> Built:
    return L.expectile_loss, (r.normal(N, 1), r.normal(N, 1)), {"expectile": 0.3}


def _beta_nll_fn(r: _Rng) -> Built:
    return L.beta_nll_loss, (r.normal(N, 2), r.normal(N, 1)), {"beta": 0.5}


def _skew_normal_fn(r: _Rng) -> Built:
    return L.skew_normal_nll, (0.5 * r.normal(N, 3), r.normal(N, 1)), {}


def _gev_fn(r: _Rng) -> Built:
    return L.gev_nll, (0.5 * r.normal(N, 3), r.normal(N, 1)), {}


def _sqr(r: _Rng) -> Built:
    return L.SQRLoss(n_levels=8), (r.sorted_cols(N, 8), r.normal(N, 1)), {}


def _adaptive_robust(r: _Rng) -> Built:
    return L.AdaptiveRobustLoss(), (r.normal(N, 1), r.normal(N, 1)), {"mask": r.mask(N, 1)}


def _cvar(r: _Rng) -> Built:
    return L.CVaRLoss(alpha=0.25), (r.normal(N), r.normal(N)), {}


def _beta_regression(r: _Rng) -> Built:
    return L.BetaRegressionNLLLoss(), (0.5 * r.normal(N, 2), r.uniform(N, 1, lo=0.1, hi=0.9)), {}


class _CopulaSplineDensity(nn.Module):
    """Expose ``GaussianCopulaSplineHead`` densities as ``fn(context, value, mask, ...)``."""

    def __init__(self, r: _Rng, *, noise: bool) -> None:
        super().__init__()
        self.head = GaussianCopulaSplineHead(2, D, width=8, bins=4)
        self.head.double()
        with torch.no_grad():  # deterministic weights: both devices build the same head
            for parameter in self.head.parameters():
                parameter.copy_(0.3 * r.normal(*parameter.shape))
        self.noise = noise

    def forward(self, context: torch.Tensor, value: torch.Tensor, mask: torch.Tensor, *rest: Any):
        if self.noise:
            return self.head.observed_log_prob(context, value, *rest[:1], mask, *rest[1:])
        return self.head.intrinsic_log_prob(context, value, mask)


def _copula_spline(*, noise: bool, complete: bool) -> Builder:
    """Ragged missingness (batched marginal path) or complete rows (direct Cholesky path)."""

    def build(r: _Rng) -> Built:
        module = _CopulaSplineDensity(r, noise=noise)
        mask = torch.ones(N, D, dtype=torch.bool) if complete else r.mask(N, D)
        if not complete:
            mask[1] = False  # an empty row
            mask[2] = torch.tensor([False, True, False])
        args: tuple[Any, ...] = (r.normal(N, 2), r.normal(N, D), mask)
        if noise:
            args = (*args, 0.2 * r.positive(N, D), r.normal(4, D))
        return module, args, {}

    return build


LOSS_CASES: dict[str, Builder] = {
    # Weighted point losses
    "WeightedMSELoss": _point(L.WeightedMSELoss),
    "WeightedL1Loss": _point(L.WeightedL1Loss),
    "WeightedHuberLoss": _point(L.WeightedHuberLoss),
    # Gaussian family
    "GaussianNLLLoss[packed]": _gaussian_packed,
    "GaussianNLLLoss[tuple,multivariate]": _gaussian_tuple,
    "GaussianNLLLoss[fixed_variance]": _gaussian_fixed_var,
    "GaussianCRPSLoss": _gaussian_crps,
    "BetaNLLLoss": _beta_nll,
    "beta_nll_loss": _beta_nll_fn,
    "FaithfulGaussianLoss": _faithful,
    "MultivariateGaussianLoss": _mvn,
    "LowRankGaussianLoss": _lowrank,
    "GaussianWassersteinBoundLoss": _gw_bound,
    "StudentTLoss": _point(L.StudentTLoss, nu=3.0),
    # Mixture density networks
    "MixtureDensityLoss[diagonal]": _mdn(L.MixtureDensityLoss, "diagonal"),
    "MixtureDensityLoss[full]": _mdn(L.MixtureDensityLoss, "full"),
    # Quantile / expectile
    "QuantileLoss": _point(L.QuantileLoss, quantile=0.3),
    "quantile_loss": _quantile_fn,
    "MultiQuantileLoss": _quantile_stack(L.MultiQuantileLoss, [0.1, 0.5, 0.9]),
    "QuantileCrossoverLoss": _quantile_stack(L.QuantileCrossoverLoss, [0.1, 0.5, 0.9]),
    "AdaptiveQuantileLoss": _adaptive_quantile,
    "ExpectileLoss": _point(L.ExpectileLoss, expectile=0.3),
    "expectile_loss": _expectile_fn,
    "MultiExpectileLoss": _quantile_stack(L.MultiExpectileLoss, [0.1, 0.5, 0.9]),
    "ExpectileCrossoverLoss": _quantile_stack(L.ExpectileCrossoverLoss, [0.1, 0.5, 0.9]),
    "SQRLoss": _sqr,
    # Robust
    "BarronLoss": _point(L.BarronLoss, alpha=0.5),
    "AdaptiveRobustLoss": _adaptive_robust,
    "CauchyLoss": _point(L.CauchyLoss),
    "CharbonnierLoss": _point(L.CharbonnierLoss),
    "LogCoshLoss": _point(L.LogCoshLoss),
    "PseudoHuberLoss": _point(L.PseudoHuberLoss),
    "TukeyBiweightLoss": _point(L.TukeyBiweightLoss),
    "CVaRLoss": _cvar,
    # Counts / positive support
    "PoissonDevianceLoss": _positive_rate(L.PoissonDevianceLoss, log_input=False),
    "PoissonLikelihoodRatioLoss": _positive_rate(L.PoissonLikelihoodRatioLoss, log_input=False),
    "ZeroInflatedPoissonNLLLoss": _zip,
    "NegativeBinomialNLLLoss": _positive_rate(L.NegativeBinomialNLLLoss, learn_theta=False),
    "NegativeBinomialNLLLoss[learn_theta]": _positive_rate(
        L.NegativeBinomialNLLLoss, learn_theta=True
    ),
    "TweedieLoss": _positive_rate(L.TweedieLoss, p=1.5, link="identity"),
    "tweedie_loss": _tweedie_fn,
    "GammaLoss": _positive_support(L.GammaLoss, link="identity"),
    "InverseGaussianLoss": _positive_support(L.InverseGaussianLoss, link="identity"),
    "CompoundPoissonLoss": _positive_rate(L.CompoundPoissonLoss, link="identity"),
    "PoissonGaussianContaminationMixtureLoss": _poisson_gaussian(
        L.PoissonGaussianContaminationMixtureLoss, initial_variance=0.1, log_input=False
    ),
    "PoissonGaussianLoss": _poisson_gaussian_convolution,
    # Shared-latent multi-source likelihoods (batched Cholesky over objects)
    "MarginalizedMultiSourceGaussianNLLLoss": _multisource(
        L.MarginalizedMultiSourceGaussianNLLLoss("none")
    ),
    "MarginalizedMultiSourceGaussianNLLLoss[information]": _multisource(
        L.MarginalizedMultiSourceGaussianNLLLoss(method="information")
    ),
    "RobustMultiSourceGaussianNLLLoss": _multisource(L.RobustMultiSourceGaussianNLLLoss("none")),
    "PoissonGaussianLikelihoodRatioLoss": _poisson_gaussian(
        L.PoissonGaussianLikelihoodRatioLoss, log_input=False
    ),
    "EnhancedPoissonGaussianContaminationMixtureLoss": _poisson_gaussian(
        L.EnhancedPoissonGaussianContaminationMixtureLoss, gain=1.5, read_noise=0.2, shot_noise=0.1
    ),
    # Censored
    "CensoredQuantileLoss": _censored_quantile,
    "AFTLoss": _aft,
    # Evidential
    "EvidentialRegressionLoss": _evidential,
    "EvidentialRegressionLoss[constrained tuple]": _evidential_tuple,
    # Flexible families
    "SkewNormalNLLLoss": _family(L.SkewNormalNLLLoss, 3),
    "skew_normal_nll": _skew_normal_fn,
    "GEVNLLLoss": _family(L.GEVNLLLoss, 3),
    "gev_nll": _gev_fn,
    "JohnsonSUNLLLoss": _family(L.JohnsonSUNLLLoss, 4),
    "SinhArcsinhNLLLoss": _family(L.SinhArcsinhNLLLoss, 4),
    "SkewTLoss": _family(L.SkewTLoss, 4),
    "AsymmetricLaplaceNLLLoss": _family(L.AsymmetricLaplaceNLLLoss, 3),
    "BetaRegressionNLLLoss": _beta_regression,
    # Imbalanced regression
    "BalancedMSELoss": _balanced_mse,
    "BinReweightedMSELoss": _bin_reweighted,
    "FocalRLoss": _focal_r,
    "LDSLoss": _lds,
    "DensityWeightedLoss": _density_weighted,
    # Conformal-style training losses
    "ConformalLoss[split]": _conformal("split"),
    "ConformalLoss[cqr]": _conformal("cqr"),
    # Target transforms
    "TransformedTargetLoss[log]": _transformed(L.TransformedTargetLoss, transform="log"),
    "TransformedTargetLoss[sqrt]": _transformed(L.TransformedTargetLoss, transform="sqrt"),
    "TransformedTargetLoss[boxcox]": _transformed(
        L.TransformedTargetLoss, transform="boxcox", lam=0.5
    ),
    "TransformedTargetLoss[yeojohnson]": _transformed(
        L.TransformedTargetLoss, transform="yeojohnson", lam=0.5
    ),
    # Ordinal / distributional-target
    "CumulativeLinkLoss": _ordinal(L.CumulativeLinkLoss, cumulative=True),
    "OrdinalCrossEntropyLoss": _ordinal(L.OrdinalCrossEntropyLoss, cumulative=False),
    "DiscreteWasserstein1Loss": _wasserstein1d,
    "RankNContrastLoss": _rank_n_contrast,
    # Correlated spline flow densities (gradient w.r.t. the context)
    "GaussianCopulaSplineHead[intrinsic,ragged]": _copula_spline(noise=False, complete=False),
    "GaussianCopulaSplineHead[intrinsic,complete]": _copula_spline(noise=False, complete=True),
    "GaussianCopulaSplineHead[observed,ragged]": _copula_spline(noise=True, complete=False),
}

# Strict xfails for genuine library device/dtype bugs, keyed by case name (applies to the
# float64 variant: ``f32`` inputs cannot expose float32 drift).  The *_PARITY tables apply
# to the value/gradient parity tests, the *_DTYPE tables to the output device/dtype test.
XFAIL_LOSSES_PARITY: dict[str, str] = {}
XFAIL_LOSSES_DTYPE: dict[str, str] = {}


def _params(cases: dict[str, Builder], xfail: dict[str, str]) -> list[Any]:
    params = []
    for name in cases:
        for dtype, dtype_id in zip(DTYPES, DTYPE_IDS, strict=True):
            marks = []
            if name in xfail and dtype is torch.float64:
                marks.append(pytest.mark.xfail(strict=True, reason=f"device bug: {xfail[name]}"))
            params.append(pytest.param(name, dtype, id=f"{name}-{dtype_id}", marks=marks))
    return params


# --------------------------------------------------------------------------- #
# Metric cases
# --------------------------------------------------------------------------- #
def _metric(fn: Callable[..., Any], *make: Callable[[_Rng], Any], **kwargs: Any) -> Builder:
    """Function metric; ``make`` are per-argument factories."""

    def build(r: _Rng) -> Built:
        return fn, tuple(m(r) for m in make), kwargs

    return build


def _n(r: _Rng) -> torch.Tensor:
    return r.normal(N)


def _nd(r: _Rng) -> torch.Tensor:
    return r.normal(N, D)


def _pos(r: _Rng) -> torch.Tensor:
    return r.positive(N)


def _labels(r: _Rng) -> torch.Tensor:
    return r.ints(N, high=5)


def _bounds(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    centre, width = 0.5 * r.normal(N), r.uniform(N, lo=0.2, hi=1.5)
    return centre - width, centre + width


class _WithDist(nn.Module):
    """Call ``fn(ctor(*params), *args)``: distributions are rebuilt from moved tensors."""

    def __init__(self, fn: Callable[..., Any], ctor: Callable[..., Any]) -> None:
        super().__init__()
        self.fn = fn
        self.ctor = ctor

    def forward(self, params: tuple[torch.Tensor, ...], *args: Any, **kwargs: Any) -> Any:
        return self.fn(self.ctor(*params), *args, **kwargs)


def _normal(loc: torch.Tensor, scale: torch.Tensor) -> torch.distributions.Distribution:
    return torch.distributions.Normal(loc, scale)


def _indep_normal(loc: torch.Tensor, scale: torch.Tensor) -> torch.distributions.Distribution:
    return torch.distributions.Independent(torch.distributions.Normal(loc, scale), 1)


def _mvn_dist(loc: torch.Tensor, cov: torch.Tensor) -> torch.distributions.Distribution:
    return torch.distributions.MultivariateNormal(loc, cov)


def _empirical(samples: torch.Tensor) -> torch.distributions.Distribution:
    return Empirical(samples, event_dims=samples.dim() - 2)


def _quantiles(values: torch.Tensor) -> torch.distributions.Distribution:
    return QuantileDistribution([0.1, 0.25, 0.5, 0.75, 0.9], values)


def _normal_params(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    return r.normal(N), r.positive(N)


def _normal_params_nd(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    return r.normal(N, D), r.positive(N, D)


def _mvn_params(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    return r.normal(N, D), r.spd(N, D)


def _member_params(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    return r.normal(5, N), r.positive(5, N)


def _sample_params(r: _Rng) -> tuple[torch.Tensor]:
    return (r.normal(16, N),)


def _sample_params_nd(r: _Rng) -> tuple[torch.Tensor]:
    return (r.normal(16, N, D),)


def _quantile_params(r: _Rng) -> tuple[torch.Tensor]:
    return (r.sorted_cols(N, 5) + 0.3 * r.normal(N, 1),)


def _histogram_params(r: _Rng) -> tuple[torch.Tensor, torch.Tensor]:
    edges = torch.linspace(-4.0, 4.0, 21, dtype=torch.float64)
    mids = 0.5 * (edges[1:] + edges[:-1])
    centers = r.normal(N, 1)
    probs = torch.exp(-0.5 * (mids[None, :] - centers) ** 2) + 1e-3
    return edges, probs


def _dmetric(
    fn: Callable[..., Any],
    ctor: Callable[..., Any],
    params: Callable[[_Rng], tuple[torch.Tensor, ...]],
    *make: Callable[[_Rng], Any],
    **kwargs: Any,
) -> Builder:
    """Function metric whose first argument is a distribution built from ``params``."""

    def build(r: _Rng) -> Built:
        return _WithDist(fn, ctor), (params(r), *(m(r) for m in make)), kwargs

    return build


def _tail_mae(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return M.mae(y_pred, y_true, mask=M.tail_mask(y_true, quantile=0.8))


# Chunked density-conformal calibrators: calibrate on 3N rows with a chunk size
# that does not divide N, then predict on N rows.  The score below is rational
# (``+ - * /`` only) and row-wise, so it is evaluated identically on every device.
def _rational_nld(ctx: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mean = 0.8 * ctx[:, :1] + 0.3 * ctx[:, 1:2] / (1.0 + ctx[:, 1:2] * ctx[:, 1:2])
    scale = 0.3 + 0.4 * ctx[:, 2:3] * ctx[:, 2:3] / (1.0 + ctx[:, 2:3] * ctx[:, 2:3])
    z = (y.reshape(y.shape[0], -1) - mean) / scale
    return (0.5 * z * z + scale).sum(dim=-1)


def _rational_sampler(ctx: torch.Tensor, n: int) -> torch.Tensor:
    """Deterministic ``[N, n, 2]`` pseudo-samples (no RNG: CPU and CUDA streams differ)."""
    k = torch.arange(n, device=ctx.device, dtype=ctx.dtype).reshape(1, n, 1)
    u = (k * 0.6180339887 + 0.1 * ctx[:, 2:3].unsqueeze(1)) % 1.0 - 0.5
    v = (k * 0.7548776662 + 0.1 * ctx[:, 1:2].unsqueeze(1)) % 1.0 - 0.5
    return ctx[:, :2].unsqueeze(1) + torch.cat([u, 0.3 * u + v], dim=-1)


class _RationalDensity(torch.distributions.Distribution):
    """A density with ``-log p = _rational_nld``: row-wise rational arithmetic, so every
    device evaluates it identically. It has no CDF, like a normalizing flow."""

    arg_constraints: dict = {}

    def __init__(self, ctx: torch.Tensor, d: int) -> None:
        self.ctx = ctx
        super().__init__(ctx.shape[:1], torch.Size([d]), validate_args=False)

    @property
    def dtype(self) -> torch.dtype:
        return self.ctx.dtype

    @property
    def device(self) -> torch.device:
        return self.ctx.device

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return -_rational_nld(self.ctx, value)


def _cti_density_case(d: int) -> Builder:
    # CTI on a density without a CDF: the threshold and the level-set membership
    # (the interval search starts from draws, which differ between devices).
    def build(r: _Rng) -> Built:
        def run(ctx: torch.Tensor, y: torch.Tensor, ctx_t: torch.Tensor, y_t: torch.Tensor) -> Any:
            cp = CP.CTI(alpha=0.2, grid_size=25).fit(_RationalDensity(ctx, d), y)
            return cp.q_hat, contains(cp(_RationalDensity(ctx_t, d)), y_t)

        return run, (r.normal(3 * N, 3), r.normal(3 * N, d), r.normal(N, 3), r.normal(N, d)), {}

    return build


def _waldo_conformal_draws(r: _Rng) -> Built:
    # Deterministic draws (no RNG: CPU and CUDA streams differ), full sample covariance.
    def run(ctx: torch.Tensor, y: torch.Tensor, ctx_t: torch.Tensor, y_t: torch.Tensor) -> Any:
        def draws(c: torch.Tensor) -> Empirical:
            return Empirical(_rational_sampler(c, 16), sample_dim=1, event_dims=1)

        cp = INF.WaldoConformal(alpha=0.2).fit(draws(ctx), y)
        return cp.threshold, contains(cp(draws(ctx_t)), y_t)

    return run, (r.normal(3 * N, 3), r.normal(3 * N, 2), r.normal(N, 3), r.normal(N, 2)), {}


def _waldo_conformal_regressor(r: _Rng) -> Built:
    # A target-dependent critical value: membership and the interval search.
    def run(m: torch.Tensor, y: torch.Tensor, m_t: torch.Tensor) -> Any:
        reg = INF.WaldoCriticalValueRegressor(alpha=0.2, n_bins=4)
        cp = INF.WaldoConformal(alpha=0.2, critical_value_regressor=reg, grid_size=25)
        cp.fit(torch.distributions.Normal(m, 0.5), y)
        out = cp(torch.distributions.Normal(m_t, 0.5))
        lower, upper = interval(out)
        return cp.threshold, contains(out, m_t), lower, upper

    return run, (r.normal(3 * N), r.normal(3 * N), r.normal(N)), {}


METRIC_CASES: dict[str, Builder] = {
    # Point predictions
    "mse": _metric(M.mse, _n, _n),
    "mae": _metric(M.mae, _n, _n),
    "mae[tail]": _metric(_tail_mae, _n, _n),
    "rmse": _metric(M.rmse, _n, _n),
    "r2": _metric(M.r2, _n, _n),
    "bias": _metric(M.bias, _n, _n),
    "nmad": _metric(M.nmad, _n, _n),
    "outlier_fraction": _metric(M.outlier_fraction, _n, _n, threshold=0.5),
    "attenuation_factor": _metric(M.attenuation_factor, _n, _n),
    "quadratic_weighted_kappa": _metric(
        M.quadratic_weighted_kappa, _labels, _labels, num_classes=5
    ),
    "concordance_index": _metric(M.concordance_index, _n, _pos),
    # Proper scores
    "nll": _dmetric(M.nll, _normal, _normal_params, _n),
    "nll[mvn]": _dmetric(M.nll, _indep_normal, _normal_params_nd, _nd),
    "crps": _dmetric(M.crps, _normal, _normal_params, _n),
    "crps[empirical]": _dmetric(M.crps, _empirical, _sample_params, _n),
    "crps[quantiles]": _dmetric(M.crps, _quantiles, _quantile_params, _n),
    "crps[histogram]": _dmetric(M.crps, Histogram, _histogram_params, _n),
    "dawid_sebastiani": _dmetric(M.dawid_sebastiani, _normal, _normal_params, _n),
    "energy_score": _dmetric(M.energy_score, _empirical, _sample_params_nd, _nd),
    "variogram_score": _dmetric(M.variogram_score, _empirical, _sample_params_nd, _nd),
    "variogram_score[gaussian]": _dmetric(
        M.variogram_score, _indep_normal, _normal_params_nd, _nd, p=1.0
    ),
    "pinball": _dmetric(M.pinball, _quantiles, _quantile_params, _n),
    "cde_loss": _dmetric(M.cde_loss, Histogram, _histogram_params, _n),
    "task_agnostic_correlations": _dmetric(
        M.task_agnostic_correlations, _mvn_dist, _mvn_params, _nd
    ),
    # Intervals
    "interval_score": _metric(M.interval_score, _bounds, _n),
    "interval_score[normal]": _dmetric(M.interval_score, _normal, _normal_params, _n),
    "coverage": _metric(M.coverage, _bounds, _n),
    "interval_width": _metric(M.interval_width, _bounds),
    # Calibration
    "pit": _dmetric(M.pit, _normal, _normal_params, _n),
    "pit_ks": _metric(M.pit_ks, lambda r: r.uniform(32)),
    "pit_cvm": _metric(M.pit_cvm, lambda r: r.uniform(32)),
    "hpd_level": _dmetric(M.hpd_level, Histogram, _histogram_params, _n),
    "hpd_level[gaussian]": _dmetric(M.hpd_level, _indep_normal, _normal_params_nd, _nd),
    "hpd_coverage": _dmetric(M.hpd_coverage, Histogram, _histogram_params, _n),
    "tarp_level": _dmetric(M.tarp_level, _empirical, _sample_params_nd, _nd, _nd),
    "sbc_ranks": _dmetric(M.sbc_ranks, _empirical, _sample_params_nd, _nd),
    "calibration_error": _dmetric(M.calibration_error, _quantiles, _quantile_params, _n),
    "marginal_calibration_error": _dmetric(
        M.marginal_calibration_error, _normal, _normal_params, _n
    ),
    # Uncertainty
    "uncertainty_decomposition": _dmetric(
        M.uncertainty_decomposition, _normal, _member_params, dim=0
    ),
    "risk_coverage_curve": _metric(M.risk_coverage_curve, _pos, _pos, n_points=5),
    "mahalanobis_distance": _metric(M.mahalanobis_distance, _nd, _nd, lambda r: r.spd(1, D)[0]),
    "report": _dmetric(M.report, _quantiles, _quantile_params, _n),
    # Density-conformal calibrators
    "CTI[density, one target]": _cti_density_case(1),
    "CTI[density, three targets]": _cti_density_case(3),
    "WaldoConformal[draws]": _waldo_conformal_draws,
    "WaldoConformal[critical value regressor]": _waldo_conformal_regressor,
}

XFAIL_METRICS_PARITY: dict[str, str] = {}
XFAIL_METRICS_DTYPE: dict[str, str] = {}


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("name", "dtype"), _params(LOSS_CASES, XFAIL_LOSSES_PARITY))
def test_loss_value_and_gradient_parity(name: str, dtype: torch.dtype) -> None:
    _assert_parity(LOSS_CASES[name], dtype, grad=True)


@pytest.mark.parametrize(("name", "dtype"), _params(METRIC_CASES, XFAIL_METRICS_PARITY))
def test_metric_value_parity(name: str, dtype: torch.dtype) -> None:
    _assert_parity(METRIC_CASES[name], dtype, grad=False)


@pytest.mark.parametrize(("name", "dtype"), _params(LOSS_CASES, XFAIL_LOSSES_DTYPE))
def test_loss_outputs_on_target_device_with_input_dtype(name: str, dtype: torch.dtype) -> None:
    _assert_device_and_dtype(LOSS_CASES[name], dtype, grad=True)


@pytest.mark.parametrize(("name", "dtype"), _params(METRIC_CASES, XFAIL_METRICS_DTYPE))
def test_metric_outputs_on_target_device_with_input_dtype(name: str, dtype: torch.dtype) -> None:
    _assert_device_and_dtype(METRIC_CASES[name], dtype, grad=False)


def test_case_tables_are_large_enough() -> None:
    assert len({n.split("[")[0] for n in LOSS_CASES}) >= 40
    assert len({n.split("[")[0] for n in METRIC_CASES}) >= 30
