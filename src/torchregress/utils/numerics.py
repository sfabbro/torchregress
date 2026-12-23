"""Numerical helpers shared by the whole library (private)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, Optional, TypeVar, Union, cast

import torch
import torch.utils._pytree as _pytree
from torch import Tensor

_F = TypeVar("_F", bound=Callable[..., Any])

#: ``MAD_TO_SIGMA * MAD`` estimates the standard deviation of a normal sample: 1 / Phi^-1(3/4).
MAD_TO_SIGMA = 1.482602218505602

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

_BLOCK = 1 << 22


def row_blocks(n: int, size: int) -> list[slice]:
    """Slices of ``n`` rows, for work that holds ``size`` numbers for each row: about four million
    in one block."""
    step = max(1, _BLOCK // max(1, size))
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


def nearest_rows(x: Tensor, among: Tensor, k: int, *, skip_self: bool = False) -> Tensor:
    """Indices ``[n, k]`` of the ``k`` rows of ``among`` nearest to each row of ``x``. With
    ``skip_self``, ``x`` is ``among``, and no row is its own neighbour."""
    parts = []
    for rows in row_blocks(len(x), len(among)):
        distance = torch.cdist(x[rows], among)
        if skip_self:
            distance.diagonal(rows.start).fill_(torch.inf)
        parts.append(distance.topk(k, dim=1, largest=False).indices)
    return torch.cat(parts)


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


_HALF = (torch.float16, torch.bfloat16)


def not_half(t: Any) -> Any:
    """``t``, in float32 if it is a tensor of half precision."""
    return t.float() if isinstance(t, Tensor) and t.dtype in _HALF else t


def full_precision(fn: _F) -> _F:
    """``fn`` with its arguments of half precision in float32, and outside of autocast.

    In half precision a matrix product loses digits, and the square of 1e-4 is 0.
    """

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        leaves, tree = _pytree.tree_flatten((args, kwargs))
        tensors = [t for t in leaves if isinstance(t, Tensor)]
        if any(t.dtype in _HALF for t in tensors):
            args, kwargs = _pytree.tree_unflatten([not_half(t) for t in leaves], tree)
        kind = tensors[0].device.type if tensors else "meta"
        if kind == "meta" or not torch.is_autocast_enabled(kind):
            return fn(*args, **kwargs)
        with torch.autocast(kind, enabled=False):
            return fn(*args, **kwargs)

    return cast(_F, run)


def work_dtype(device: torch.device) -> torch.dtype:
    """float64, or float32 on MPS, which has no float64."""
    return torch.float32 if device.type == "mps" else torch.float64


def to_f64(x: Any) -> Tensor:
    """``x``, a tensor or an array-like, in float64: on its device, or on the CPU for MPS.

    Moved first, then cast: a single ``.to(device="cpu", dtype=torch.float64)`` of a
    strided MPS view returns wrong values (zeros for ``diagonal()``) on torch 2.14.
    """
    if not isinstance(x, Tensor):
        return torch.as_tensor(x, dtype=torch.float64)
    return (x.cpu() if x.device.type == "mps" else x).to(torch.float64)


# ---------------------------------------------------------------------------
# Random numbers
# ---------------------------------------------------------------------------


@contextmanager
def seeded(seed: Optional[int]) -> Generator[None]:
    """Run a block with the generators of every device seeded by ``seed`` (``None``: as they are),
    and give the caller's random state back after.

    ``torch.compile`` cannot save that state: there the block draws from the caller's generators.
    """
    if torch.compiler.is_compiling():
        yield
        return
    with torch.random.fork_rng(range(torch.accelerator.device_count())):
        if seed is not None:
            torch.manual_seed(seed)
        yield


# ---------------------------------------------------------------------------
# Standard normal
# ---------------------------------------------------------------------------


def normal_cdf(z: Tensor) -> Tensor:
    """Standard normal CDF ``Phi(z) = 0.5 * erfc(-z / sqrt(2))``.

    The ``erfc`` form keeps full relative precision in the lower tail (``0.5 * (1 +
    erf(z / sqrt(2)))`` cancels to 0 for ``z < -8`` in float64).
    """
    return 0.5 * torch.erfc(-z * _INV_SQRT2)


def normal_icdf(u: Tensor) -> Tensor:
    """Standard normal quantile ``Phi^{-1}(u)`` (:func:`torch.special.ndtri`).

    MPS does not implement the operator; a tensor on that device is evaluated on the CPU
    and moved back (gradients pass through the moves).
    """
    if u.device.type == "mps":
        return torch.special.ndtri(u.cpu()).to(u.device)
    return torch.special.ndtri(u)


def normal_log_cdf(z: Tensor) -> Tensor:
    """``log Phi(z)`` (:func:`torch.special.log_ndtr`), on the CPU for MPS tensors.

    MPS does not implement the operator; gradients pass through the moves.
    """
    if z.device.type == "mps":
        return torch.special.log_ndtr(z.cpu()).to(z.device)
    return torch.special.log_ndtr(z)


def mills_ratio(z: Tensor) -> Tensor:
    r"""``Phi(z) / phi(z)`` as :math:`\sqrt{\pi/2}\, \mathrm{erfcx}(-z / \sqrt 2)`, which
    neither underflows nor cancels for ``z < 0``; on the CPU for MPS tensors."""
    x = -z * _INV_SQRT2
    on_mps = x.device.type == "mps"
    ratio = torch.special.erfcx(x.cpu() if on_mps else x)
    return math.sqrt(math.pi / 2.0) * (ratio.to(z.device) if on_mps else ratio)


# ---------------------------------------------------------------------------
# Scalars and samples
# ---------------------------------------------------------------------------


def lbfgs(loss: Callable[[Tensor], Tensor], start: Tensor, **options: Any) -> Tensor:
    """The minimum of ``loss`` that :class:`torch.optim.LBFGS` reaches from ``start``.

    A point where the loss or its slope is not finite counts as very high, so that the line
    search turns back there. By itself it only makes such a step longer, until it overflows.
    """
    theta = start.detach().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([theta], line_search_fn="strong_wolfe", **options)
    high = []

    def closure() -> Tensor:
        value = loss(theta)
        (slope,) = torch.autograd.grad(value, [theta])
        value = value.detach()
        if not high:
            high.append(1e6 * (1.0 + value.abs()))
        fine = value.isfinite() & slope.isfinite().all()
        theta.grad = torch.where(fine, slope, 0.0)
        return torch.where(fine, value, high[0])

    with torch.enable_grad():
        optimizer.step(closure)  # type: ignore[no-untyped-call]
    return theta.detach()


def inverse_softplus(x: Tensor) -> Tensor:
    """Inverse of ``softplus`` for ``x > 0``: ``log(expm1(x)) = x + log(-expm1(-x))``.

    The second form never overflows (``expm1(x)`` is ``inf`` for ``x > ~88`` in
    float32).
    """
    return x + torch.log(-torch.expm1(-x))


def pinball(y_pred: Tensor, target: Tensor, level: Union[float, Tensor]) -> Tensor:
    r"""Pinball loss :math:`\max\{\tau r, (\tau - 1) r\}` with :math:`r = y - q`.

    The arguments broadcast, so quantiles ``[..., Q]`` take targets ``[..., 1]`` and
    levels ``[Q]``.
    """
    tau = torch.as_tensor(level, dtype=y_pred.dtype, device=y_pred.device)
    residual = target - y_pred
    return torch.maximum(tau * residual, (tau - 1.0) * residual)


def interp(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """``numpy.interp``: the piecewise linear function through the points ``(xp, fp)`` at ``x``,
    constant beyond both ends. ``xp`` is sorted (values may repeat) and either ``[K]``, for ``x``
    of any shape, or ``[n, K]`` for ``x [n, M]``."""
    right = torch.searchsorted(xp.contiguous(), x.detach().contiguous())
    right = right.clamp(1, xp.shape[-1] - 1)

    def take(values: Tensor, index: Tensor) -> Tensor:
        return values[index] if values.dim() == 1 else values.gather(-1, index)

    x0, x1, y0, y1 = (take(v, i) for v in (xp, fp) for i in (right - 1, right))
    share = (x - x0) / (x1 - x0).clamp_min(torch.finfo(xp.dtype).tiny)
    return y0 + share.clamp(0.0, 1.0) * (y1 - y0)


def median(
    values: Tensor,
    dim: Optional[int] = None,
    keepdim: bool = False,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Median that averages the two middle values of an even count, as NumPy does
    (``torch.median`` returns the lower one). NaN for no values; ``dim=None`` takes them all.
    ``mask`` is ``True`` for the values to use."""
    if values.ndim == 0:
        return values.clone()
    if dim is None:
        values, dim, keepdim = values.reshape(-1), 0, False
        mask = None if mask is None else mask.reshape(-1)
    n = values.shape[dim]
    if n == 0:
        return values.sum(dim, keepdim=keepdim) + math.nan
    if mask is not None:  # the masked values sort last
        ordered = torch.where(mask, values, math.nan).sort(dim=dim).values
        count = mask.sum(dim, keepdim=True)
        low, high = ((count - 1) // 2).clamp_min(0), (count // 2).clamp_max(n - 1)
        middle = 0.5 * (ordered.gather(dim, low) + ordered.gather(dim, high))
    else:
        ordered = torch.sort(values, dim=dim).values
        middle = 0.5 * (ordered.narrow(dim, (n - 1) // 2, 1) + ordered.narrow(dim, n // 2, 1))
    return middle if keepdim else middle.squeeze(dim)


# ---------------------------------------------------------------------------
# Covariance matrices
# ---------------------------------------------------------------------------


def safe_cholesky(cov: Tensor, max_rel_jitter: float = 1e-2) -> Tensor:
    """Cholesky factor of ``cov [..., d, d]``, adding diagonal jitter to rows that fail.

    Rows that factorise are untouched.  For the others, a jitter of
    ``16 eps``, then ten times more at each retry (relative to the row's mean
    diagonal), is added until they factorise; past ``max_rel_jitter`` a
    ``ValueError`` is raised.  Differentiable (the jitter is a constant).
    """
    if torch.compiler.is_compiling():  # cannot retry by value: a failure raises there
        return torch.linalg.cholesky(cov)
    chol, info = torch.linalg.cholesky_ex(cov)
    failed = info != 0
    if not bool(failed.any()):
        return chol
    d = cov.shape[-1]
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    scale = cov.detach().diagonal(dim1=-2, dim2=-1).abs().mean(-1)
    scale = scale.clamp_min(torch.finfo(cov.dtype).tiny)
    rel = 16.0 * torch.finfo(cov.dtype).eps
    while bool(failed.any()):
        if rel > max_rel_jitter:
            raise ValueError("covariance is not positive definite even with diagonal jitter")
        jitter = (rel * scale * failed.to(cov.dtype))[..., None, None] * eye
        chol, info = torch.linalg.cholesky_ex(cov + jitter)
        failed = info != 0
        rel *= 10.0
    return chol
