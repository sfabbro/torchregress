"""Conditional flow matching: learn the velocity that carries noise to the targets."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor, nn
from torch.distributions import Distribution, constraints

from ..distributions.pytree import _register
from ..utils.validation import match_shape
from .base import DistributionLoss

__all__ = ["FlowMatchingLoss"]


class _EulerFlow(Distribution):
    """Law of ``n_steps`` Euler steps from normal noise along a velocity field (private)."""

    arg_constraints: dict[str, constraints.Constraint] = {}
    support = constraints.real_vector
    has_rsample = True
    has_density = False

    def __init__(self, velocity: nn.Module, context: Tensor, n_targets: int, n_steps: int) -> None:
        self.velocity, self.context, self.n_steps = velocity, context, n_steps
        super().__init__(context.shape[:-1], torch.Size([n_targets]), validate_args=False)

    def expand(self, batch_shape: Any, _instance: Any = None) -> _EulerFlow:
        context = self.context.expand(*batch_shape, self.context.shape[-1])
        return _EulerFlow(self.velocity, context, self.event_shape[0], self.n_steps)

    def rsample(self, sample_shape: Any = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        context = self.context.expand(*shape[:-1], self.context.shape[-1])
        y = torch.randn(shape, dtype=context.dtype, device=context.device)
        for step in range(self.n_steps):
            t = y.new_full(shape[:-1], step / self.n_steps)
            y = y + self.velocity(y, t, context) / self.n_steps
        return y

    def log_prob(self, value: Tensor) -> Tensor:
        raise NotImplementedError(
            "flow matching gives draws, not a density: score them with metrics.energy_score "
            "or metrics.crps(..., n_samples=1000), or fit a flow with NormalizingFlowLoss"
        )


_register(
    _EulerFlow,
    lambda d: (("context",), [d.context], (d.velocity, d.event_shape[0], d.n_steps)),
    lambda children, static: _EulerFlow(static[0], children[0], *static[1:]),
)


class FlowMatchingLoss(DistributionLoss):
    r"""Conditional flow-matching loss, for densities that are only sampled.

    A velocity field :math:`v(y, t, c)` carries normal noise :math:`y_0` at :math:`t = 0` to
    the targets at :math:`t = 1`, given the context :math:`c` that the network outputs. It
    regresses the velocity of the straight lines between the two,

    .. math::

        \ell = \frac{1}{D} \bigl\lVert v(y_t, t, c) - (y - y_0) \bigr\rVert^2 ,
        \qquad y_t = (1 - t)\, y_0 + t\, y ,
        \quad y_0 \sim \mathcal N(0, I), \quad t \sim \mathcal U(0, 1) .

    Training needs no Jacobian, so the field is any network. The price is that the model has
    no density: :meth:`distribution` draws, in ``n_steps`` Euler steps, but has no
    ``log_prob``. For a likelihood use :class:`NormalizingFlowLoss`.

    Args:
        velocity: The field, called as ``velocity(y, t, context)`` on ``[..., D]``, ``[...]``
            and ``[..., C]``: a :class:`~torchregress.models.FlowMatchingMLP` or any module.
        n_targets: Number of targets ``D``.
        n_steps: Euler steps of a draw.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is the context ``[..., C]``, ``target`` is ``[..., D]``, or ``[...]`` when
        ``D = 1``. ``mask`` and ``weights`` are ``[...]``: a mask drops whole rows.

    Example:
        >>> import torch
        >>> from torchregress.losses import FlowMatchingLoss
        >>> from torchregress.models import FlowMatchingMLP
        >>> net = torch.nn.Linear(5, 8)
        >>> loss_fn = FlowMatchingLoss(FlowMatchingMLP(n_targets=2, context_dim=8), n_targets=2)
        >>> x, y = torch.randn(32, 5), torch.randn(32, 2)
        >>> loss_fn(net(x), y).shape
        torch.Size([])
        >>> loss_fn.distribution(net(x)).sample((100,)).shape
        torch.Size([100, 32, 2])

    Reference:
        Lipman et al. (2023), "Flow Matching for Generative Modeling", ICLR,
        arXiv:2210.02747.
    """

    def __init__(
        self, velocity: nn.Module, n_targets: int, *, n_steps: int = 32, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        if n_targets < 1 or n_steps < 1:
            raise ValueError("n_targets and n_steps must be positive")
        self.velocity = velocity
        self.n_targets, self.n_steps = int(n_targets), int(n_steps)

    def distribution(self, y_pred: Tensor) -> Distribution:
        """The predicted law of the targets, which only samples."""
        return _EulerFlow(self.velocity, self._outputs(y_pred), self.n_targets, self.n_steps)

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        context = self._outputs(y_pred)
        rows = context.shape[:-1]
        target = match_shape(target, rows + (self.n_targets,)).to(context)
        if mask is not None:
            mask = match_shape(mask, rows).to(torch.bool)
            target = torch.where(mask.unsqueeze(-1), target, 0.0)
        noise = torch.randn_like(target)
        t = torch.rand(rows, dtype=target.dtype, device=target.device)
        y_t = torch.lerp(noise, target, t.unsqueeze(-1))
        error = self.velocity(y_t, t, context) - (target - noise)
        return self._reduce(error.square().mean(-1), mask, weights)
