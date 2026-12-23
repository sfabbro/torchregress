"""Special functions shared by the distributions and losses (private).

Regularised incomplete beta by continued fraction and the Student-t log density and log CDF
with tensor-valued degrees of freedom, all evaluated in float64; ``log1mexp``;
quantiles by bisection on a CDF; the lower factor of a covariance given by a square root.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor
from torch.distributions import Distribution

from ..utils.numerics import work_dtype


def _log1mexp(x: Tensor) -> Tensor:
    """``log(1 - exp(x))`` for ``x < 0`` (Maechler 2012, "Accurately computing
    log(1 - exp(-|a|))"). Each formula sees its own values only, so the gradient is finite."""
    near = x > -math.log(2.0)
    small, large = torch.where(near, x, -1.0), torch.where(near, -1.0, x)
    return torch.where(near, torch.log(-torch.expm1(small)), torch.log1p(-torch.exp(large)))


def _lower_factor(root: Tensor) -> Tensor:
    """Lower-triangular ``L [..., D, D]`` with ``L L^T = root root^T``, for ``root [..., D, K]``.

    By QR, which never forms ``root root^T`` and so keeps its precision when that is close to
    singular. The diagonal is positive.
    """
    r = torch.linalg.qr(root.mT).R
    sign = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0).to(r.dtype)
    return (r * sign.unsqueeze(-1)).mT


def _icdf_by_bisection(
    dist: Distribution, q: Tensor, cdf: Callable[[Tensor], Tensor] | None = None
) -> Tensor:
    """Quantiles of a scalar-event ``dist`` by bisection on its ``cdf``.

    Used for distributions without ``icdf``. The bracket starts at ``mean +/- 10 stddev``
    (0 and 1 where those are undefined or infinite, as for heavy tails), doubles until it holds
    ``q`` and stays inside the support. ``cdf`` replaces ``dist.cdf`` when given. With autograd
    on, the result carries the implicit-function gradient (see :func:`_implicit_gradient`).
    """
    if len(dist.event_shape) != 0:
        raise NotImplementedError(
            f"{type(dist).__name__} has no icdf, and bisection needs a scalar event"
        )
    cdf = dist.cdf if cdf is None else cdf
    with torch.no_grad():
        try:
            mean, std = dist.mean, dist.stddev
        except NotImplementedError:
            mean, std = q.new_zeros(()), q.new_ones(())
        mean = torch.where(torch.isfinite(mean), mean, 0.0)
        std = torch.where(torch.isfinite(std), std, 1.0).clamp_min(torch.finfo(q.dtype).eps)
        try:
            support = dist.support
        except NotImplementedError:
            support = None
        first, last = (
            torch.as_tensor(getattr(support, name, default)).to(q)
            for name, default in (("lower_bound", -math.inf), ("upper_bound", math.inf))
        )
        lo = torch.maximum((mean - 10.0 * std).to(q.dtype), first)
        hi = torch.minimum((mean + 10.0 * std).to(q.dtype), last)
        lo, hi, _ = torch.broadcast_tensors(lo, hi, q)
        # torch.compile and vmap cannot stop on a value: they double the bracket a fixed 24
        # times (2**24 initial widths), which changes nothing once the bracket holds q.
        fixed = torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active()
        for _ in range(24 if fixed else 60):
            below = cdf(lo) > q
            above = cdf(hi) < q
            if not fixed and not bool(below.any() or above.any()):
                break
            width = hi - lo
            lo = torch.where(below, torch.maximum(lo - width, first), lo)
            hi = torch.where(above, torch.minimum(hi + width, last), hi)
        for _ in range(80 if q.dtype == torch.float64 else 48):  # down to the rounding of cdf
            mid = 0.5 * (lo + hi)
            left = cdf(mid) < q
            lo = torch.where(left, mid, lo)
            hi = torch.where(left, hi, mid)
    x = 0.5 * (lo + hi)
    if torch.is_grad_enabled():
        x = _implicit_gradient(dist, x, q, cdf)
    return x


def _implicit_gradient(
    dist: Distribution, x: Tensor, q: Tensor, cdf: Callable[[Tensor], Tensor]
) -> Tensor:
    r"""``x``, the root of ``cdf(x) = q``, with the implicit-function gradient attached.

    The value stays ``x``; the gradient is that of one Newton step from the root,
    :math:`\partial x / \partial \theta = -(\partial F / \partial \theta) / f(x)` and
    :math:`\partial x / \partial q = 1 / f(x)`. Rows where the density vanishes (``q``
    falls in a gap between mixture components) get no gradient, and neither do
    discrete distributions, whose quantiles are piecewise constant.
    """
    try:
        if dist.support.is_discrete:
            return x
    except NotImplementedError:
        pass
    level = cdf(x)
    if not (level.requires_grad or q.requires_grad):
        return x
    density = dist.log_prob(x).exp()
    positive = density > torch.finfo(density.dtype).tiny
    safe = torch.where(positive, density, torch.ones_like(density))
    step = torch.where(positive, (q - level) / safe, torch.zeros_like(density))
    return x + (step - step.detach())


#: Above ``x = nu/2`` of this size :func:`_lgamma_ratio` uses the difference of two
#: Stirling series instead of ``lgamma(x + a) - lgamma(x)`` (which cancels to an
#: absolute error of ``eps * x log x``). The series truncation error at 50 is below
#: ``1e-15`` for any ``a >= 0``.
_LGAMMA_SERIES_X = 50.0

_LOG_2PI = math.log(2.0 * math.pi)


def _lgamma_ratio(x: Tensor, a: Tensor) -> Tensor:
    r"""``log Γ(x + a) − log Γ(x) − a log x`` for finite ``x > 0``, ``a ≥ 0``.

    Tends to 0 as ``x → ∞`` (it is the ``nu``-dependent part of the Student-t
    normaliser). Below ``_LGAMMA_SERIES_X`` it is the ``lgamma`` difference; above,
    the difference of the Stirling series of both terms,

    .. math::

        (x + a - \tfrac12)\log(1 + a/x) - a + \sum_m \frac{B_{2m}}{2m(2m-1)}
        \left[(x+a)^{1-2m} - x^{1-2m}\right],

    which has no cancellation worse than ``eps * a``.
    """
    small = x < _LGAMMA_SERIES_X
    xs = torch.where(small, x, torch.full_like(x, _LGAMMA_SERIES_X))
    direct = torch.lgamma(xs + a) - torch.lgamma(xs) - a * torch.log(xs)
    xl = torch.where(small, torch.full_like(x, _LGAMMA_SERIES_X), x)
    inv = 1.0 / xl
    inva = 1.0 / (xl + a)
    inv2, inva2 = inv * inv, inva * inva
    series = (
        (xl + a - 0.5) * torch.log1p(a * inv)
        - a
        + (inva - inv) / 12.0
        - (inva * inva2 - inv * inv2) / 360.0
        + (inva * inva2 * inva2 - inv * inv2 * inv2) / 1260.0
    )
    return torch.where(small, direct, series)


def _compact(t: Tensor) -> Tensor:
    """View of ``t`` with every broadcast (stride-0) dimension reduced to size 1.

    Functions of ``df`` alone (the ``lgamma`` normaliser) are then evaluated once
    per distinct value instead of once per row and component; the result
    broadcasts back (and autograd sums its gradient over the broadcast, exactly
    as through the original ``expand``).
    """
    for i, (stride, size) in enumerate(zip(t.stride(), t.shape, strict=True)):
        if stride == 0 and size > 1:
            t = t.narrow(i, 0, 1)
    return t


def _t_log_density(quad: Tensor, half_log_det: Tensor, df: Tensor, dim: Tensor) -> Tensor:
    r"""Log density of a ``dim``-variate ``t_df`` from its Mahalanobis term.

    .. math::

        \log t_\nu = \log\Gamma(\tfrac{\nu+d}{2}) - \log\Gamma(\tfrac\nu2)
        - \tfrac d2\log(\nu\pi) - \tfrac12\log|\Sigma|
        - \tfrac{\nu+d}{2}\log\!\left(1 + \frac{q}{\nu}\right),

    evaluated in float64 (it is ``O(rows x K)``) and returned in ``quad``'s dtype;
    ``df = inf`` gives the Gaussian exactly, and the infinite branch never
    receives a NaN gradient. ``dim = 0`` gives 0 (no observation).
    """
    out_dtype = torch.promote_types(quad.dtype, half_log_det.dtype)
    work = work_dtype(quad.device)
    q = quad.to(work)
    # The normaliser depends on (df, dim) only: evaluate it on their compact views.
    nu_c = _compact(df).to(work)
    d_c = _compact(dim).to(work)
    inf_c = torch.isinf(nu_c)
    norm = _lgamma_ratio(0.5 * torch.where(inf_c, torch.ones_like(nu_c), nu_c), 0.5 * d_c)
    nu = df.to(work)
    d = dim.to(work)
    inf = torch.isinf(nu)
    nu_s = torch.where(inf, torch.ones_like(nu), nu)
    half_d = 0.5 * d
    finite = norm - 0.5 * (nu_s + d) * torch.log1p(q / nu_s)
    gauss = -0.5 * q
    core = torch.where(inf, gauss, finite) - half_d * _LOG_2PI
    return core.to(out_dtype) - half_log_det.to(out_dtype)


def _betacf(a: Tensor, b: Tensor, x: Tensor, itmax: int = 300, eps: float = 3e-14) -> Tensor:
    """Continued-fraction evaluation of the incomplete beta function
    (modified Lentz's method), vectorized over ``x``."""
    tiny = torch.finfo(x.dtype).tiny ** 0.5
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = torch.ones_like(x)
    d = 1.0 - qab * x / qap
    d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = 1.0 + aa / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1.0 / d
        h = h * d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = 1.0 + aa / c
        c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        d = 1.0 / d
        delta = d * c
        h = h * delta
        if bool((delta - 1.0).abs().max() < eps):
            break
    return h


# Depth of the fixed continued fraction below: partial numerators d_0 .. d_{N-1}
# (N / 2 - 1 = 63 Lentz iterations of ``_betacf``; N must be a power of two).
# On the Student-t CDF branches (a or b = df/2 with df >= 1 and the argument on
# the convergent side of the ``betai`` switch) the early-exit Lentz loop never
# needs more than ~70 iterations to reach 3e-14 for df <= 1e10, and this depth
# agrees with it to float64 rounding (tests/distributions/test_special.py).
_CF_TERMS = 128
# Elements per chunk of the [N/2, n] convergent stack (bounds the temporary
# memory of large no-grad evaluations; shape-static, so sync-free).
_CF_CHUNK = 16384


def _bit_reversed_arange(n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """``0 .. n-1`` (``n`` a power of two) in bit-reversed order, built on
    ``device`` (no host-to-device copy, so it is CUDA-graph capturable)."""
    bits = n.bit_length() - 1
    idx = torch.arange(n, device=device, dtype=dtype)
    if bits < 2:
        return idx
    return idx.reshape([2] * bits).permute(*reversed(range(bits))).reshape(-1)


def _betacf_fixed(a: Tensor, b: Tensor, x: Tensor) -> Tensor:
    """Fixed-depth, host-sync-free ``_betacf`` (same continued fraction).

    ``_betacf`` evaluates ``1 / (1 + d_1 / (1 + d_2 / (1 + ...)))`` with
    modified Lentz and a data-dependent ``bool(...)`` convergence test every
    iteration (a device-to-host sync and ~25 kernel launches per term). Here
    the first ``_CF_TERMS`` partial numerators are built in one vectorised pass
    and the convergents ``A_N``, ``B_N`` (``A_n = A_{n-1} + d_n A_{n-2}``, same
    for ``B_n``) come from the ordered product of the recurrence matrices
    ``M_n = [[1, 1], [d_n, 0]]``, ``[[A_N, .], [B_N, .]] = M_0 M_1 ... M_{N-1}``,
    reduced as a balanced binary tree in ``log2(N)`` elementwise levels. The
    columns are laid out in bit-reversed order so every level multiplies the
    left half by the right half (contiguous slices). With ``|d_n| <= 1`` on the
    convergent side of the switch the entries stay within ``2^N`` of 1, so no
    rescaling is needed in float64. The result is ``B_N / A_N``. No Python
    control flow depends on tensor values: forward and backward are CUDA-graph
    capturable.
    """
    shape = torch.broadcast_shapes(a.shape, b.shape, x.shape)
    a_f = a.expand(shape).reshape(1, -1)
    b_f = b.expand(shape).reshape(1, -1)
    x_f = x.expand(shape).reshape(1, -1)
    # Row k holds the pair (M_{2k}, M_{2k+1}); rows sit at bit-reversed positions
    # (term axis first, so every tree level slices contiguous blocks).
    k = _bit_reversed_arange(_CF_TERMS // 2, x.device, x.dtype).unsqueeze(-1)
    first = k == 0.0
    # 2k - 1, except 0 for k = 0 (d_0 is replaced below; keeps (a - 1) = 0 at
    # df = 2 out of a denominator, so no 0/0 reaches the backward pass).
    k_shift = torch.where(first, torch.zeros_like(k), 2.0 * k - 1.0)
    out = []
    for a_c, b_c, x_c in zip(
        a_f.split(_CF_CHUNK, dim=1),
        b_f.split(_CF_CHUNK, dim=1),
        x_f.split(_CF_CHUNK, dim=1),
        strict=True,
    ):
        a2k = a_c + 2.0 * k
        # d_{2k} = k (b - k) x / ((a + 2k - 1)(a + 2k)); d_0 = 1 encodes the
        # initial [[A_0, A_{-1}], [B_0, B_{-1}]] = [[1, 1], [1, 0]].
        d_e = k * (b_c - k) * x_c / ((a_c + k_shift) * a2k)
        d_e = torch.where(first, torch.ones_like(d_e), d_e)
        # d_{2k+1} = -(a + k)(a + b + k) x / ((a + 2k)(a + 2k + 1)).
        d_o = -(a_c + k) * (a_c + b_c + k) * x_c / (a2k * (a2k + 1.0))
        # First level in closed form:
        # [[1, 1], [d_e, 0]] @ [[1, 1], [d_o, 0]] = [[1 + d_o, 1], [d_e, d_e]].
        p00, p01, p10, p11 = 1.0 + d_o, torch.ones_like(d_o), d_e, d_e
        while p00.shape[0] > 1:
            h = p00.shape[0] // 2
            l00, l01, l10, l11 = p00[:h], p01[:h], p10[:h], p11[:h]
            r00, r01, r10, r11 = p00[h:], p01[h:], p10[h:], p11[h:]
            p00 = l00 * r00 + l01 * r10
            p01 = l00 * r01 + l01 * r11
            p10 = l10 * r00 + l11 * r10
            p11 = l10 * r01 + l11 * r11
        out.append(p10[0] / p00[0])
    return torch.cat(out).reshape(shape)


def _cf_fixed_depth(device: torch.device) -> bool:
    """Use ``_betacf_fixed`` off the CPU, under ``vmap`` and while compiling.

    On the CPU ``bool(tensor)`` is a plain memory read, and the early-exit
    Lentz loop stops after ~10 terms for typical dof, so it stays faster there
    than the fixed 64-pair tree. On accelerators every convergence test is a
    device-to-host sync (and blocks CUDA-graph capture), so the fixed depth wins.
    ``vmap`` and ``torch.compile(fullgraph=True)`` cannot branch on tensor values.
    """
    if device.type != "cpu" or torch.compiler.is_compiling():
        return True
    return torch._C._are_functorch_transforms_active()


def _student_t_log_cdf_vec(x: Tensor, df: Tensor) -> Tensor:
    """Log CDF of Student-t with elementwise dof ``df`` (tensor-valued).

    Two continued-fraction branches of the regularised incomplete beta, each
    used where it converges (Numerical Recipes ``betai`` switch), computed in
    float64 and returned in the dtype of ``x``:

    * centre, ``u = x^2 / (df + x^2) < 1.5 / (df/2 + 2.5)``:
      ``T(x) = 1/2 + 1/2 sign(x) I_u(1/2, df/2)``. The prefactor
      ``sign(x) u^{1/2} = x / sqrt(df + x^2)`` is written without ``|x|`` or
      ``log u``, so the value and its gradient are smooth through ``x = 0``
      (``dT/dx = t_df(0)`` there).
    * tails: ``T(x) = 1/2 I_{df/(df+x^2)}(df/2, 1/2)`` for ``x < 0`` (and
      ``1 -`` that for ``x > 0``), evaluated in log space.

    The tail form alone would have a zero gradient at ``x = 0``, where
    ``d/dx [df/(df+x^2)] = 0``, and a skew-t could not learn its ``alpha`` from 0.
    """
    dtype = x.dtype
    f64 = torch.float64
    x64 = x.to(f64).clamp(-1e150, 1e150)  # finite squares, also at infinity
    df64 = df.to(f64)
    x2 = x64 * x64
    denom = df64 + x2
    u = x2 / denom  # 1 - xb, exact for small |x|
    xb = df64 / denom
    half_df = 0.5 * df64
    central = u < 1.5 / (half_df + 2.5)
    # One continued-fraction call for both branches: I_u(1/2, df/2) in the
    # centre, I_xb(df/2, 1/2) in the tails. Unused-branch inputs are replaced
    # by safe values so no inf/NaN reaches the backward pass through where().
    # Off the CPU at fixed depth (no host sync): see ``_cf_fixed_depth``.
    aa = torch.where(central, torch.full_like(df64, 0.5), half_df)
    bb = torch.where(central, half_df, torch.full_like(df64, 0.5))
    xx = torch.where(central, u, xb)
    cf = _betacf_fixed(aa, bb, xx) if _cf_fixed_depth(x.device) else _betacf(aa, bb, xx)
    ln_norm = torch.lgamma(aa + bb) - torch.lgamma(aa) - torch.lgamma(bb) - torch.log(aa)

    # centre: s = sign(x) I_u(1/2, df/2) = x / sqrt(df + x^2) * xb^{df/2} * norm * cf
    x_c = torch.where(central, x64, torch.zeros_like(x64))
    denom_c = torch.where(central, denom, torch.ones_like(denom))
    xb_c = torch.where(central, xb, torch.ones_like(xb))
    s = x_c / torch.sqrt(denom_c) * torch.exp(ln_norm + bb * torch.log(xb_c)) * cf
    log_central = math.log(0.5) + torch.log1p(s)

    # tails: log(1/2 I_xb(df/2, 1/2)) = log 1/2 + norm + df/2 log xb + 1/2 log u + log cf
    tiny = torch.finfo(f64).tiny
    xb_t = torch.where(central, torch.full_like(xb, 0.5), xb).clamp_min(tiny)
    u_t = torch.where(central, torch.full_like(u, 0.5), u)
    cf_t = torch.where(central, torch.ones_like(cf), cf).clamp_min(tiny)
    half_log = (
        math.log(0.5) + ln_norm + aa * torch.log(xb_t) + bb * torch.log(u_t) + torch.log(cf_t)
    )
    upper = torch.log1p(-torch.exp(torch.where(x64 > 0.0, half_log, torch.full_like(x64, -1.0))))
    log_tail = torch.where(x64 > 0.0, upper, half_log)
    out = torch.where(central, log_central, log_tail).to(dtype)
    return torch.where(x.isinf(), (x > 0.0).to(dtype).log(), out)


def _reg_inc_beta(
    a: Tensor, b: Tensor, x: Tensor, upper: bool = False, log: bool = False
) -> Tensor:
    """Regularized incomplete beta I_x(a, b), elementwise, with the standard
    symmetry branch ``I_x(a, b) = 1 - I_{1-x}(b, a)`` for large x (the
    continued fraction only converges well away from x = 1). ``1 - I_x(a, b)``
    if ``upper``, without a rounding error in either tail; ``log`` for its logarithm.

    Computed internally in float64: at fp32 the ``log1p(-x)``/``lgamma``
    backward passes overflow to inf for boundary inputs (x→1, large a/b),
    NaN-ing any net in a few steps (found via skew-t harness smoke).
    """
    a, b, x = torch.broadcast_tensors(a, b, x)
    dtype = x.dtype
    device = x.device
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    x64 = x.to(torch.float64).clamp(torch.finfo(torch.float64).tiny, 1.0 - 1e-15)
    ln_bt = (
        torch.lgamma(a64 + b64)
        - torch.lgamma(a64)
        - torch.lgamma(b64)
        + a64 * torch.log(x64)
        + b64 * torch.log1p(-x64)
    )
    bt = torch.exp(ln_bt)
    sym = x64 > (a64 + 1.0) / (a64 + b64 + 2.0)
    xs = torch.where(sym, 1.0 - x64, x64)
    aa = torch.where(sym, b64, a64)
    bb = torch.where(sym, a64, b64)
    cf = _betacf_fixed(aa, bb, xs) if _cf_fixed_depth(device) else _betacf(aa, bb, xs)
    # Numerical Recipes ``betai``: I_x(a, b) = bt * cf(a, b, x) / a, and under
    # symmetry 1 - bt * cf(b, a, 1 - x) / b. ``aa`` already holds b on the
    # symmetric branch, so both branches divide by ``aa``.
    near = bt * cf / aa
    return _tail(torch.where(sym == upper, near, 1.0 - near), log, dtype)


def _reg_inc_gamma(
    a: Tensor, x: Tensor, upper: bool = False, log: bool = False, *, shape_gradient: bool = False
) -> Tensor:
    r"""Regularized incomplete gamma ``P(a, x)``, or ``1 - P(a, x)`` if ``upper``, or its logarithm.

    torch has no derivative in ``a``. With ``shape_gradient`` it is the one of a gamma draw at a
    fixed level, :math:`\partial_a P = -p(x)\, \partial_a x`, to first order.
    """
    dtype = torch.promote_types(a.dtype, x.dtype)
    a, x = a.to(torch.float64), x.to(torch.float64)
    p = (torch.special.gammaincc if upper else torch.special.gammainc)(a.detach(), x)
    if shape_gradient:
        with torch.no_grad():
            at, y = torch.broadcast_tensors(a, x.clamp_min(torch.finfo(torch.float64).tiny))
            slope = torch._standard_gamma_grad(at, y)
            slope = slope * ((at - 1.0) * y.log() - y - torch.lgamma(at)).exp()
        p = p + (slope if upper else -slope) * (a - a.detach())
    return _tail(p, log, dtype)


def _tail(p: Tensor, log: bool, dtype: torch.dtype) -> Tensor:
    p = p.clamp(0.0, 1.0)
    return (p.clamp_min(torch.finfo(p.dtype).tiny).log() if log else p).to(dtype)
