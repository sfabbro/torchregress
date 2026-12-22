"""Quadrature and sample representations of a latent-label predictive ``p(y | x)``.

Every latent-label likelihood in :mod:`torchregress.experimental.latent` integrates over the
true label ``y``. The predictive is handed over as weighted nodes, so that

.. math::

    \\int p(y \\mid x)\\, f(y)\\, dy \\approx \\sum_q w_q\\, f(y_q),
    \\qquad \\sum_q w_q = 1 .

The constructors below keep the nodes differentiable in the predictive's
parameters (location-scale reparametrisation for Gaussian and mixture heads,
logits for binned heads, reparametrised samples for flows), so the marginal
likelihood trains the predictive directly.

Prior-centred nodes fail when a label is much more precise than the
predictive (node spacing wider than the measurement error).
:func:`focused_nodes` fixes this in the spirit of adaptive Gauss–Hermite
quadrature (Liu & Pierce 1994): a narrow rule centred on a guess of the
posterior handles the sharp measurement factor, a broad rule on the
predictive handles the rest, and a partition of unity splits the integral
between them exactly.
:meth:`torchregress.experimental.latent.LatentLabelNLL.adaptive_nodes` builds
the proposal from the labels.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "LatentNodes",
    "gaussian_nodes",
    "mixture_nodes",
    "grid_nodes",
    "sample_nodes",
    "focused_nodes",
    "concat_nodes",
    "gaussian_log_prob",
]

_SQRT2 = math.sqrt(2.0)
_MAX_TENSOR_NODES = 4096
_WINDOW_SOFTNESS = 1.0


@dataclass(frozen=True)
class LatentNodes:
    """Weighted latent nodes: ``values`` is ``[B, Q, D]``, ``log_weights`` is ``[B, Q]``.

    ``log_weights`` are normalised per row (``logsumexp == 0``) for a plain rule.

    ``branches`` (optional, boolean ``[B, Q, S]``) splits the integral by
    failure pattern: a node with ``branches[..., j]`` set integrates the
    *failed* branch of the outlier-mixture source ``branch_sources[j]`` and
    the others the good branch. Each pattern then carries a complete rule, so
    the weights of such nodes sum to the number of patterns.
    :meth:`~torchregress.experimental.latent.LatentLabelNLL.adaptive_nodes` builds them;
    see :func:`concat_nodes`.

    ``pieces`` (optional) splits the integral over the components of a
    reported distribution: it maps a source to ``(node_piece [B, Q],
    component_piece [B, K])`` (integers), and a node then sees only the
    report components of its own piece.
    """

    values: Tensor
    log_weights: Tensor
    branches: Tensor | None = None
    branch_sources: tuple[str, ...] = ()
    pieces: Mapping[str, tuple[Tensor, Tensor]] | None = None

    def __post_init__(self) -> None:
        if self.values.dim() != 3:
            raise ValueError("values must have shape [B, Q, D]")
        if self.log_weights.shape != self.values.shape[:2]:
            raise ValueError("log_weights must have shape [B, Q] matching values")
        if self.branches is not None and self.branches.shape != (
            *self.values.shape[:2],
            len(self.branch_sources),
        ):
            raise ValueError("branches must have shape [B, Q, len(branch_sources)]")
        for name, (node_piece, comp_piece) in (self.pieces or {}).items():
            if (
                node_piece.shape != self.values.shape[:2]
                or comp_piece.shape[0] != node_piece.shape[0]
            ):
                raise ValueError(f"pieces[{name!r}] must be ([B, Q], [B, K])")

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.values.shape[1])

    @property
    def dim(self) -> int:
        return int(self.values.shape[2])

    def mean(self) -> Tensor:
        """Mean ``[B, D]`` implied by the nodes (weights renormalised)."""
        w = torch.softmax(self.log_weights, dim=1)
        return (w.unsqueeze(-1) * self.values).sum(dim=1)


@lru_cache(maxsize=32)
def _hermite_rule(order: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.hermite.hermgauss(order)
    if dim == 1:
        return t[:, None], np.log(w / math.sqrt(math.pi))
    grid = np.array(list(itertools.product(t, repeat=dim)))
    log_w = np.array([np.log(np.array(c)).sum() for c in itertools.product(w, repeat=dim)])
    return grid, log_w - dim * 0.5 * math.log(math.pi)


def _as_2d(t: Tensor, name: str) -> Tensor:
    if t.dim() == 1:
        return t.unsqueeze(-1)
    if t.dim() != 2:
        raise ValueError(f"{name} must have shape [B] or [B, D]")
    return t


def gaussian_nodes(mean: Tensor, std: Tensor, order: int = 24) -> LatentNodes:
    """Gauss–Hermite nodes of ``N(mean, diag(std**2))``.

    ``mean`` and ``std`` are ``[B]`` or ``[B, D]``. A tensor-product rule is
    used, so the node count is ``order**D``; it is refused above 4096 nodes
    (use :func:`sample_nodes` for higher dimensions).
    """
    mean = _as_2d(mean, "mean")
    std = _as_2d(std, "std").expand_as(mean)
    dim = mean.shape[-1]
    if order < 1:
        raise ValueError("order must be >= 1")
    if order**dim > _MAX_TENSOR_NODES:
        raise ValueError(
            f"order**D = {order**dim} nodes exceeds {_MAX_TENSOR_NODES}; "
            "lower order or use sample_nodes"
        )
    t_np, log_w_np = _hermite_rule(order, dim)
    t = torch.as_tensor(t_np, dtype=mean.dtype, device=mean.device)
    log_w = torch.as_tensor(log_w_np, dtype=mean.dtype, device=mean.device)
    values = mean.unsqueeze(1) + _SQRT2 * std.unsqueeze(1) * t.unsqueeze(0)
    return LatentNodes(values, log_w.expand(mean.shape[0], -1))


def mixture_nodes(logits: Tensor, means: Tensor, stds: Tensor, order: int = 16) -> LatentNodes:
    """Gauss–Hermite nodes of a diagonal Gaussian mixture (an MDN head).

    ``logits`` is ``[B, K]``; ``means`` and ``stds`` are ``[B, K]`` or ``[B, K, D]``.
    """
    if means.dim() == 2:
        means, stds = means.unsqueeze(-1), stds.unsqueeze(-1)
    b, k, d = means.shape
    comp = gaussian_nodes(means.reshape(b * k, d), stds.expand_as(means).reshape(b * k, d), order)
    q = comp.num_nodes
    values = comp.values.reshape(b, k * q, d)
    log_w = (
        torch.log_softmax(logits, dim=-1).unsqueeze(-1) + comp.log_weights.reshape(b, k, q)
    ).reshape(b, k * q)
    return LatentNodes(values, log_w)


def grid_nodes(logits: Tensor, centres: Tensor) -> LatentNodes:
    """Nodes of a binned (categorical) predictive.

    ``logits`` is ``[B, Q]`` and ``centres`` is ``[Q]`` or ``[Q, D]``. The
    likelihood then treats each bin as a point mass at its centre, which is
    exact for the discretised model and needs no smoothness assumption.
    """
    if centres.dim() == 1:
        centres = centres.unsqueeze(-1)
    if logits.shape[-1] != centres.shape[0]:
        raise ValueError("logits and centres disagree on the number of bins")
    values = centres.to(logits).unsqueeze(0).expand(logits.shape[0], -1, -1)
    return LatentNodes(values, torch.log_softmax(logits, dim=-1))


def sample_nodes(samples: Tensor) -> LatentNodes:
    """Equal-weight Monte Carlo nodes from ``[B, S]`` or ``[B, S, D]`` samples.

    Use reparametrised samples (for example ``flow.rsample``) to keep the
    estimate differentiable. ``log mean exp`` of a Monte Carlo average is a
    biased (Jensen) estimate of the log marginal; the bias shrinks as ``1/S``.
    """
    if samples.dim() == 2:
        samples = samples.unsqueeze(-1)
    b, s, _ = samples.shape
    log_w = torch.full((b, s), -math.log(s), dtype=samples.dtype, device=samples.device)
    return LatentNodes(samples, log_w)


def gaussian_log_prob(mean: Tensor, std: Tensor) -> Callable[[Tensor], Tensor]:
    """Log-density callable ``values [B, Q, D] -> [B, Q]`` of ``N(mean, diag(std**2))``."""
    mean = _as_2d(mean, "mean")
    std = _as_2d(std, "std").expand_as(mean)

    def log_prob(values: Tensor) -> Tensor:
        z = (values - mean.unsqueeze(1)) / std.unsqueeze(1)
        return (-0.5 * z.square() - std.log().unsqueeze(1) - 0.5 * math.log(2 * math.pi)).sum(-1)

    return log_prob


def focused_nodes(
    log_prob: Callable[[Tensor], Tensor],
    predictive: tuple[Tensor, Tensor],
    focus: tuple[Tensor, Tensor] | list[tuple[Tensor, Tensor]],
    order: int = 16,
    *,
    window: float = 7.0,
) -> LatentNodes:
    r"""Gauss–Hermite rules glued by a partition of unity, for very precise labels.

    A broad rule on ``q_0 = N(predictive)`` and a narrow rule on each focus
    ``q_k = N(focus_k)`` (guesses of where the posterior mass sits) share the
    integral through flat-topped windows ``u_k = erfc(r_k - window) / 2``,
    where ``r_k`` is the distance to focus ``k`` in its standard deviations.
    Narrower foci claim first (stick-breaking, ordered by focus width per row):

    .. math::

        h_k = u_k \prod_{j \prec k} (1 - u_j), \qquad
        h_0 = \prod_k (1 - u_k), \qquad
        \int p f = \sum_{k \ge 0} \int q_k \frac{p}{q_k} h_k f .

    This is an identity for any partition of unity. Each narrow rule sees a
    sharp measurement factor (exactly constant for a Gaussian predictive, a
    Gaussian measurement and an exact focus) and the broad rule sees the rest
    (outlier components, selection terms, unlabelled rows) with the peaks cut
    out. The broad rule cannot resolve a cut much narrower than the
    predictive, so broad factors carry a relative error of order
    ``window * focus_std / predictive_std``. Node positions and the partition
    are detached; gradients reach the predictive through ``log_prob`` only, so
    the weights sum to ``~1``, not exactly.

    Args:
        log_prob: ``values [B, Q, D] -> [B, Q]`` predictive log-density
            (see :func:`gaussian_log_prob`).
        predictive: ``(mean, std)`` moment match of the predictive, ``[B]`` or ``[B, D]``.
        focus: One ``(mean, std)`` guess of the posterior, or a list of them
            (one per hypothesis: all labels good, one source failed, ...).
        order: Gauss–Hermite order per rule and dimension.
        window: Radius of the flat top of the windows, in focus standard deviations.
    """
    foci = [focus] if isinstance(focus, tuple) else list(focus)
    if not foci:
        raise ValueError("at least one focus is required")
    m_a, s_a = (_as_2d(t.detach(), n) for t, n in zip(predictive, ("mean", "std")))
    s_a = s_a.expand_as(m_a)
    foci = [(_as_2d(m.detach(), "mean"), _as_2d(s.detach(), "std").expand_as(m_a)) for m, s in foci]
    rules = [gaussian_nodes(m_a, s_a, order)] + [gaussian_nodes(m, s, order) for m, s in foci]
    values = torch.cat([r.values for r in rules], dim=1)
    q = rules[0].num_nodes
    log_u, log_scale = [], []
    for m, s in foci:
        radius = ((values - m.unsqueeze(1)) / s.unsqueeze(1)).norm(dim=-1)
        edge = (radius - window) / _WINDOW_SOFTNESS
        log_u.append(torch.special.log_ndtr(-edge * _SQRT2))  # 0.5 erfc(edge)
        log_scale.append(s.log().sum(-1))
    log_u_t = torch.stack(log_u, 0)  # [K, B, N]
    log_not = torch.log1p(-log_u_t.exp())  # may be -inf deep inside a window
    # stick-breaking, narrowest focus first: h_k = u_k * prod_{j narrower} (1 - u_j)
    order_k = torch.stack(log_scale, 0).argsort(dim=0)  # [K, B]
    idx = order_k.unsqueeze(-1).expand_as(log_not)
    sorted_not = log_not.gather(0, idx)
    before = torch.cat([torch.zeros_like(sorted_not[:1]), torch.cumsum(sorted_not, 0)[:-1]], 0)
    log_hk = torch.empty_like(log_u_t).scatter_(0, idx, log_u_t.gather(0, idx) + before)
    log_h0 = log_not.sum(0)
    log_q = [gaussian_log_prob(m_a, s_a)(values)] + [
        gaussian_log_prob(m, s)(values) for m, s in foci
    ]
    log_h = [log_h0, *log_hk.unbind(0)]
    pieces = []
    for k, rule in enumerate(rules):
        sl = slice(k * q, (k + 1) * q)
        pieces.append(rule.log_weights - log_q[k][:, sl] + log_h[k][:, sl])
    return LatentNodes(values, torch.cat(pieces, dim=1) + log_prob(values))


def concat_nodes(
    parts: list[LatentNodes],
    branches: list[Tensor] | None = None,
    branch_sources: tuple[str, ...] = (),
    pieces: list[Mapping[str, int]] | None = None,
    assignments: Mapping[str, Tensor] | None = None,
) -> LatentNodes:
    """Concatenate node sets along the node axis, optionally tagging each part.

    ``branches[i]`` is a boolean ``[S]`` (or ``[B, S]``) failure pattern for
    ``parts[i]``; ``pieces[i]`` maps a reported source to the piece of its
    report that ``parts[i]`` integrates, with ``assignments[source] [B, K]``
    the piece of each report component.
    """
    values = torch.cat([p.values for p in parts], dim=1)
    log_w = torch.cat([p.log_weights for p in parts], dim=1)
    tagged = None
    if branches is not None:
        tags = []
        for p, br in zip(parts, branches):
            br = br.to(torch.bool).to(values.device)
            if br.dim() == 1:
                br = br.expand(p.batch_size, -1)
            tags.append(br.unsqueeze(1).expand(-1, p.num_nodes, -1))
        tagged = torch.cat(tags, dim=1)
    node_pieces = None
    if pieces is not None and assignments:
        node_pieces = {}
        for name, assign in assignments.items():
            ids = [
                torch.full((p.batch_size, p.num_nodes), piece.get(name, 0), device=values.device)
                for p, piece in zip(parts, pieces)
            ]
            node_pieces[name] = (torch.cat(ids, dim=1), assign.to(values.device))
    return LatentNodes(
        values, log_w, tagged, tuple(branch_sources) if tagged is not None else (), node_pieces
    )
