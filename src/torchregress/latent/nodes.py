"""Quadrature and sample representations of a latent-label predictive ``p(y | x)``.

Every latent-label likelihood in :mod:`torchregress.latent` integrates over the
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
between them exactly. :meth:`torchregress.latent.LatentLabelNLL.adaptive_nodes` builds the
proposal from the labels.
"""

from __future__ import annotations

import itertools
import math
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
    "gaussian_log_prob",
]

_SQRT2 = math.sqrt(2.0)
_MAX_TENSOR_NODES = 4096
_WINDOW_SOFTNESS = 1.0


@dataclass(frozen=True)
class LatentNodes:
    """Weighted latent nodes: ``values`` is ``[B, Q, D]``, ``log_weights`` is ``[B, Q]``.

    ``log_weights`` are normalised per row (``logsumexp == 0``).
    """

    values: Tensor
    log_weights: Tensor

    def __post_init__(self) -> None:
        if self.values.dim() != 3:
            raise ValueError("values must have shape [B, Q, D]")
        if self.log_weights.shape != self.values.shape[:2]:
            raise ValueError("log_weights must have shape [B, Q] matching values")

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
        """Predictive mean ``[B, D]`` implied by the nodes."""
        return (self.log_weights.exp().unsqueeze(-1) * self.values).sum(dim=1)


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


def gaussian_log_prob(mean: Tensor, std: Tensor):
    """Log-density callable ``values [B, Q, D] -> [B, Q]`` of ``N(mean, diag(std**2))``."""
    mean = _as_2d(mean, "mean")
    std = _as_2d(std, "std").expand_as(mean)

    def log_prob(values: Tensor) -> Tensor:
        z = (values - mean.unsqueeze(1)) / std.unsqueeze(1)
        return (-0.5 * z.square() - std.log().unsqueeze(1) - 0.5 * math.log(2 * math.pi)).sum(-1)

    return log_prob


def focused_nodes(
    log_prob,
    predictive: tuple[Tensor, Tensor],
    focus: tuple[Tensor, Tensor],
    order: int = 16,
    *,
    window: float = 7.0,
) -> LatentNodes:
    r"""Two Gauss–Hermite rules glued by a partition of unity, for very precise labels.

    A broad rule on ``q_A = N(predictive)`` and a narrow rule on
    ``q_B = N(focus)`` (a guess of the posterior) share the integral through
    a flat-topped window ``h_B = erfc((r - window)) / 2`` and ``h_A = 1 - h_B``,
    where ``r`` is the distance to the focus mean in focus standard deviations:

    .. math::

        \int p f = \int q_A \frac{p}{q_A} h_A f + \int q_B \frac{p}{q_B} h_B f .

    This is an identity for any ``h``. The narrow rule sees the sharp
    measurement factor (exactly constant for a Gaussian predictive, a Gaussian
    measurement and an exact focus), and the broad rule sees the rest (outlier
    components, selection terms, unlabelled rows) with the peak cut out.
    The broad rule cannot resolve the cut when the focus is much narrower than
    the predictive, so broad factors carry a relative error of order
    ``window * focus_std / predictive_std``; the sharp factor stays exact. Node
    positions and the partition are detached; gradients reach the predictive
    through ``log_prob`` only, so the weights sum to ``~1``, not exactly.

    Args:
        log_prob: ``values [B, Q, D] -> [B, Q]`` predictive log-density
            (see :func:`gaussian_log_prob`).
        predictive: ``(mean, std)`` moment match of the predictive, ``[B]`` or ``[B, D]``.
        focus: ``(mean, std)`` guess of the posterior given the labels.
        order: Gauss–Hermite order per rule and dimension.
        window: Radius of the flat top of the window, in focus standard deviations.
    """
    (m_a, s_a), (m_b, s_b) = [(m.detach(), s.detach()) for m, s in (predictive, focus)]
    rule_a, rule_b = gaussian_nodes(m_a, s_a, order), gaussian_nodes(m_b, s_b, order)
    values = torch.cat([rule_a.values, rule_b.values], dim=1)
    q = rule_a.num_nodes
    log_qa = gaussian_log_prob(m_a, s_a)(values)
    log_qb = gaussian_log_prob(m_b, s_b)(values)
    radius = ((values - _as_2d(m_b, "mean").unsqueeze(1)) / _as_2d(s_b, "std").unsqueeze(1)).norm(
        dim=-1
    )
    edge = (radius - window) / _WINDOW_SOFTNESS
    log_hb = torch.special.log_ndtr(-edge * _SQRT2)  # 0.5 erfc(edge): flat top, smooth fall
    log_ha = torch.special.log_ndtr(edge * _SQRT2)
    log_rule = torch.cat([rule_a.log_weights, rule_b.log_weights], dim=1)
    log_prop = torch.cat([log_qa[:, :q], log_qb[:, q:]], dim=1)
    log_h = torch.cat([log_ha[:, :q], log_hb[:, q:]], dim=1)
    return LatentNodes(values, log_rule + log_prob(values) - log_prop + log_h)
