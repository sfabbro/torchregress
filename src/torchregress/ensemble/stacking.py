r"""Stacking weights for a linear pool of predictive distributions.

:func:`stacking_weights` returns the simplex weights of the linear pool
:math:`\sum_k w_k P_k` that minimise a mean held-out proper score (Yao et al. 2018).
They go to :func:`torchregress.distributions.mixture` as logits::

    w = stacking_weights(members_val, y_val, dim=0)
    pooled = mixture(members_test, logits=w.log(), dim=0)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal

from torchregress.distributions._support import log_density
from torchregress.distributions.pytree import _map_params, _reference_tensor
from torchregress.utils.quadratic import simplex_program

__all__ = ["stacking_weights"]

_F64 = torch.float64
# Elements of one [rows, K, K, S] block in the pairwise CRPS terms of draws.
_BLOCK = 1 << 22


def stacking_weights(
    components: Union[Distribution, Sequence[Distribution]],
    y: Tensor,
    *,
    score: str = "log",
    dim: Optional[int] = None,
    n_samples: int = 1000,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> Tensor:
    r"""Linear-pool weights that minimise a held-out proper score (stacking).

    For members :math:`P_1, \dots, P_K` and held-out targets :math:`y_1, \dots, y_n`,
    the stacking weights (Yao et al. 2018) are

    .. math::

        \hat w = \arg\min_{w \in \Delta_K} \frac1n \sum_{i=1}^n
        S\Bigl(\sum_{k=1}^K w_k P_{k i},\; y_i\Bigr).

    ``score="log"`` is the log score :math:`-\log \sum_k w_k p_k(y_i)`, minimised by EM.
    ``score="crps"`` is the CRPS, which for a pool is the quadratic

    .. math::

        \mathrm{CRPS}\Bigl(\sum_k w_k P_k,\, y\Bigr)
        = \sum_k w_k\, \mathbb E\,|X_k - y|
        - \tfrac12 \sum_{k, l} w_k w_l\, \mathbb E\,|X_k - X_l'|,

    convex on the simplex because :math:`|x - x'|` is a negative definite kernel
    (Gneiting and Raftery 2007), and minimised exactly by an active-set QP. Normal
    members use closed forms; other members use ``n_samples`` draws per member and row,
    and the weights are then exact for the pool of the empirical distributions. For a
    vector event the CRPS is summed over components: the marginals of a pool are the
    pools of the members' marginals.

    Fit the weights on rows that did not train the members. Pooling calibrated members
    gives an over-dispersed pool (Gneiting and Ranjan 2013), so check the calibration of
    the pool, not only of the members.

    Args:
        components: ``K`` member distributions with the same event shape, whose batch
            shapes broadcast to the rows of ``y``; or one distribution whose batch axis
            ``dim`` indexes the members, such as the output of a ``vmap`` ensemble.
        y: Held-out targets, shape ``batch_shape + event_shape`` without the member axis.
        score: ``"log"`` or ``"crps"``.
        dim: The member axis when ``components`` is one distribution.
        n_samples: Draws per member and row for the CRPS of members that are not
            Normal.
        max_iter: Maximum EM iterations (log score).
        tol: EM stops when the mean log score improves by less than this.

    Returns:
        Weights ``[K]`` on the simplex, in the members' dtype.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import mixture
        >>> from torchregress.ensemble import stacking_weights
        >>> g = torch.Generator().manual_seed(0)
        >>> second = torch.rand(2000, generator=g) < 0.3
        >>> y = torch.randn(2000, generator=g) + 3.0 * second  # 70% N(0, 1), 30% N(3, 1)
        >>> members = Normal(torch.tensor([[0.0], [3.0]]), torch.ones(2, 1))  # 2 members
        >>> w = stacking_weights(members, y, dim=0)
        >>> w.round(decimals=2)
        tensor([0.7000, 0.3000])
        >>> pooled = mixture(members, logits=w.log(), dim=0)  # batch [1], broadcasts to y
    """
    if score not in ("log", "crps"):
        raise ValueError(f"score must be 'log' or 'crps', got {score!r}")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter!r}")
    members = _members(components, dim)
    ref = _reference_tensor(members if isinstance(members, Distribution) else members[0])
    y = torch.as_tensor(y, dtype=ref.dtype, device=ref.device)
    with torch.no_grad():
        if score == "log":
            weights = _log_score_weights(members, y, max_iter=max_iter, tol=tol)
        else:
            weights = _crps_weights(members, y, n_samples=n_samples)
    return weights.to(dtype=ref.dtype)


_Members = Union[Distribution, list[Distribution]]


def _members(
    components: Union[Distribution, Sequence[Distribution]], dim: Optional[int]
) -> _Members:
    """The members as a list, or as one distribution with the member axis last in its
    batch (so that the other batch axes align with the rows of ``y`` from the right)."""
    if isinstance(components, Distribution):
        if dim is None:
            raise ValueError("pass dim= to read the members along a batch axis of one distribution")
        nb = len(components.batch_shape)
        if not -nb <= dim < nb:
            raise ValueError(
                f"dim={dim} is not a batch axis of batch shape {components.batch_shape}"
            )
        axis = dim % nb
        return _map_params(lambda t: t.movedim(axis, nb - 1), components)
    if dim is not None:
        raise ValueError("dim= is for one distribution with a member axis")
    members = list(components)
    if not members:
        raise ValueError("stacking_weights needs at least one member")
    event = members[0].event_shape
    if any(m.event_shape != event for m in members):
        raise ValueError("members need the same event shape")
    return members


def _event_shape(members: _Members) -> torch.Size:
    return (members if isinstance(members, Distribution) else members[0]).event_shape


def _rows(members: _Members, y: Tensor) -> torch.Size:
    """Batch shape of ``y`` (its rows), checked against the members'."""
    event = _event_shape(members)
    rows = y.shape[: y.dim() - len(event)]
    if y.shape[y.dim() - len(event) :] != event:
        raise ValueError(
            f"y has shape {tuple(y.shape)}; it needs the members' event shape {tuple(event)} last"
        )
    if isinstance(members, Distribution):
        shapes = [members.batch_shape[:-1]]
    else:
        shapes = [m.batch_shape for m in members]
    try:
        common = torch.broadcast_shapes(rows, *shapes)
    except RuntimeError:
        common = None
    if common != rows:
        raise ValueError(
            f"the members' batch shapes {[tuple(b) for b in shapes]} (without the member "
            f"axis) must broadcast to the rows of y, {tuple(rows)}"
        )
    return rows


def _lift(t: Tensor, lead: int, rows: torch.Size, batch: int) -> Tensor:
    """Insert singleton axes after the first ``lead`` axes of ``t`` so that its ``batch``
    axes that follow align with ``rows`` from the right."""
    pad = len(rows) - batch
    return t.reshape(t.shape[:lead] + (1,) * pad + t.shape[lead:])


def _member_log_prob(members: _Members, y: Tensor, rows: torch.Size) -> Tensor:
    """Member log densities ``[K, N]``."""
    if isinstance(members, Distribution):
        lp = log_density(members, y.unsqueeze(len(rows)))  # [*rows, K]
        return lp.reshape(-1, lp.shape[-1]).T
    return torch.stack([log_density(m, y).expand(rows).reshape(-1) for m in members])


def _em_mixture_weights(log_density: Tensor, *, max_iter: int = 1000, tol: float = 1e-10) -> Tensor:
    r"""Weights ``[K]`` that maximise :math:`\frac1N \sum_i \log \sum_k w_k p_k(y_i)`, by EM.

    ``log_density`` is ``[K, N]`` (``-inf``: a member with zero density on a row). From equal
    weights, each step sets :math:`w_k` to the mean responsibility of member :math:`k`, which
    never lowers the (concave) objective; it stops once a step gains less than ``tol``.
    """
    log_w = log_density.new_full(log_density.shape[:1], -math.log(len(log_density)))
    previous = -math.inf
    for _ in range(max_iter):
        joint = log_density + log_w.unsqueeze(1)
        pool = torch.logsumexp(joint, dim=0)
        log_w = torch.logsumexp(joint - pool, dim=1) - math.log(log_density.shape[1])
        current = float(pool.mean())
        if current - previous < tol:
            break
        previous = current
    return torch.softmax(log_w, dim=0)


def _log_score_weights(members: _Members, y: Tensor, *, max_iter: int, tol: float) -> Tensor:
    rows = _rows(members, y)
    lp = _member_log_prob(members, y, rows).to(_F64)
    if torch.isnan(lp).any():
        raise ValueError("member log densities are NaN on some rows")
    if bool((lp == -math.inf).all(dim=0).any()):
        raise ValueError("every member has zero density on some rows of y")
    return _em_mixture_weights(lp, max_iter=max_iter, tol=tol)


# --------------------------------------------------------------------------- CRPS


def _normal(d: Distribution) -> Optional[Normal]:
    while isinstance(d, Independent):
        d = d.base_dist
    return d if type(d) is Normal else None


def _normal_params(members: _Members, rows: torch.Size) -> Optional[tuple[Tensor, Tensor]]:
    """``(loc, scale)``, each ``[K, N]``, when every member is a Normal (or an
    ``Independent`` Normal); else ``None``."""
    event = _event_shape(members)
    if isinstance(members, Distribution):
        base = _normal(members)
        if base is None:
            return None
        nb = len(members.batch_shape) - 1  # without the member axis

        def flat(t: Tensor) -> Tensor:
            t = _lift(t, 0, rows, nb)  # [*rows, K, *event]
            t = t.expand(rows + t.shape[len(rows) : len(rows) + 1] + event)
            return t.movedim(len(rows), -1).reshape(-1, t.shape[len(rows)]).T

        return flat(base.loc), flat(base.scale)
    bases = [_normal(m) for m in members]
    if any(b is None for b in bases):
        return None
    shape = rows + event

    def column(m: Distribution, t: Tensor) -> Tensor:
        return _lift(t, 0, rows, len(m.batch_shape)).expand(shape).reshape(-1)

    locs = [column(m, b.loc) for m, b in zip(members, bases) if b is not None]
    scales = [column(m, b.scale) for m, b in zip(members, bases) if b is not None]
    return torch.stack(locs), torch.stack(scales)


def _abs_normal(mean: Tensor, sd: Tensor) -> Tensor:
    r""":math:`\mathbb E|Z|` for :math:`Z \sim N(m, s^2)`."""
    z = mean / sd
    phi = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    return sd * (2.0 * phi + z * torch.erf(z / math.sqrt(2.0)))


def _crps_terms_normal(loc: Tensor, scale: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """``a [K]`` and ``B [K, K]`` of the pooled CRPS for Normal members ``[K, N]``."""
    a = _abs_normal(y.unsqueeze(0) - loc, scale).mean(1)
    diff = loc.unsqueeze(1) - loc.unsqueeze(0)  # [K, K, N]
    sd = torch.sqrt(scale.square().unsqueeze(1) + scale.square().unsqueeze(0))
    return a, _abs_normal(diff, sd).mean(-1)


def _draws(members: _Members, rows: torch.Size, n: int) -> Tensor:
    """Draws ``[N, K, S]``: rows (and event components) first, draws last."""
    event = _event_shape(members)
    if isinstance(members, Distribution):
        nb = len(members.batch_shape) - 1
        x = _lift(members.sample((n,)), 1, rows, nb)  # [S, *rows, K, *event]
        k = x.shape[1 + len(rows)]
        x = x.expand((n,) + rows + (k,) + event).movedim(1 + len(rows), -1)
        return x.reshape(n, -1, k).permute(1, 2, 0)
    shape = (n,) + rows + event
    columns = [
        _lift(m.sample((n,)), 1, rows, len(m.batch_shape)).expand(shape).reshape(n, -1)
        for m in members
    ]
    return torch.stack(columns, -1).permute(1, 2, 0)


def _crps_terms_draws(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    r"""``a [K]`` and ``B [K, K]`` for the empirical distributions of draws ``x [N, K, S]``.

    :math:`B_{kl}` is the mean over rows of :math:`S^{-2} \sum_{s,t} |x_{ks} - x_{lt}|`,
    from sorted draws and prefix sums: for one row,
    :math:`\sum_t |u - v_t| = (2c - S)\,u + V - 2 P_c`, with :math:`c` the number of
    draws :math:`v_t < u`, :math:`P_c` their sum and :math:`V` the total.
    """
    n_rows, k, s = x.shape
    a = (x - y.unsqueeze(-1).unsqueeze(-1)).abs().mean(dim=(0, 2))
    v, _ = torch.sort(x, dim=-1)
    prefix = torch.cat([v.new_zeros(n_rows, k, 1), v.cumsum(-1)], -1)  # [N, K, S + 1]
    total = prefix[..., -1]  # [N, K]
    pair_sum = x.new_zeros(k, k)
    step = max(1, _BLOCK // (k * k * s))
    for start in range(0, n_rows, step):
        sl = slice(start, start + step)
        m = v[sl].shape[0]
        u = x[sl].unsqueeze(2).expand(m, k, k, s).contiguous()  # draws of member k
        seq = v[sl].unsqueeze(1).expand(m, k, k, s).contiguous()  # sorted draws of l
        c = torch.searchsorted(seq, u)  # how many draws of l lie below each draw of k
        pre = torch.gather(prefix[sl].unsqueeze(1).expand(m, k, k, s + 1), -1, c)
        tot = total[sl].unsqueeze(1).unsqueeze(-1)  # [m, 1, l, 1]
        inner = (2.0 * c.to(x.dtype) - s) * u + tot - 2.0 * pre
        pair_sum += inner.sum(dim=(0, 3))
    b = pair_sum / (n_rows * s * s)
    return a, 0.5 * (b + b.T)


def _crps_weights(members: _Members, y: Tensor, *, n_samples: int) -> Tensor:
    rows = _rows(members, y)
    target = y.reshape(-1).to(_F64)
    params = _normal_params(members, rows)
    if params is not None:
        a, b = _crps_terms_normal(params[0].to(_F64), params[1].to(_F64), target)
    else:
        a, b = _crps_terms_draws(_draws(members, rows, n_samples).to(_F64), target)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("the CRPS terms are not finite: do the members have a finite mean?")
    k = a.shape[0]
    if k == 1:
        return a.new_ones(1)
    # min a'w - w'Bw / 2 on the simplex. -B is positive semi-definite on sum(w) = 0.
    # A ridge of 1e-6 of its scale makes it definite and well conditioned: (near-)
    # duplicated members split their weight evenly, and the other weights move by
    # about 1e-6, far below their sampling error.
    ridge = 1e-6 * (float(b.abs().max()) or 1.0)
    hessian = -b + ridge * torch.eye(k, dtype=_F64, device=b.device)
    w = simplex_program(hessian, a, torch.full_like(a, 1.0 / k), tol=1e-9)
    w = w.clamp_min(0.0)
    return w / w.sum()
