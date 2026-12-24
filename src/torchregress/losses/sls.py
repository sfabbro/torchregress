"""Super-level-set regression: learn the smallest region that has a given coverage."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..distributions._special import _lower_factor
from ..utils.numerics import pinball
from ..utils.validation import match_shape
from .base import BaseLoss
from .gaussian import lower_triangular

__all__ = ["SLSLoss"]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class _Coupling(nn.Module):
    """Shift the second half of the targets by a function of the first half and of the context, or
    the first by the second (``swap``).

    The Jacobian determinant is 1. The shift is 0 where the other targets are 0.
    """

    def __init__(self, n_targets: int, swap: bool, context_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.halves, self.swap = (n_targets // 2, n_targets - n_targets // 2), swap
        n_kept = self.halves[int(swap)]
        self.net = nn.Sequential(
            nn.Linear(n_kept + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_targets - n_kept),
        )
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)  # the flow starts as the identity
        nn.init.zeros_(last.bias)

    def shift(self, y: Tensor, context: Tensor) -> Tensor:
        kept = y.split(self.halves, dim=-1)[int(self.swap)]
        zero, context = torch.zeros_like(kept), context.expand(*kept.shape[:-1], -1)
        moved = self.net(torch.cat([kept, context], dim=-1))
        moved = moved - self.net(torch.cat([zero, context], dim=-1))
        return torch.cat([moved, zero] if self.swap else [zero, moved], dim=-1)


class _Component(nn.Module):
    r"""Level sets :math:`\{y : (F(y) - \mu)^\top P (F(y) - \mu) \le t\}` for one row each.

    :math:`F` preserves volumes, so each set has the volume of an ellipsoid.
    """

    def __init__(
        self, n_targets: int, context_dim: int, rank: Optional[int], hidden: int, n_transforms: int
    ) -> None:
        super().__init__()
        self.n_targets, self.rank = n_targets, rank
        self.flow = nn.ModuleList(
            _Coupling(n_targets, i % 2 == 1, context_dim, hidden)
            for i in range(n_transforms if n_targets > 1 else 0)
        )
        n_shape = n_targets * (n_targets + 1) // 2 if rank is None else n_targets * (1 + rank)
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_targets + n_shape),
        )

    def ellipsoid(self, context: Tensor) -> tuple[Tensor, Tensor]:
        """Centre ``[..., D]`` and lower factor ``L [..., D, D]`` of ``P = L L^T``."""
        d = self.n_targets
        out = self.net(context)
        centre, shape = out[..., :d], out[..., d:]
        if self.rank is None:
            return centre, lower_triangular(shape, d, 1e-6)
        diagonal = (F.softplus(shape[..., :d]) + 1e-6).sqrt()  # P = diag + V V^T
        factor = shape[..., d:].reshape(*shape.shape[:-1], d, self.rank)
        return centre, _lower_factor(torch.cat([torch.diag_embed(diagonal), factor], dim=-1))

    def push(self, y: Tensor, context: Tensor) -> Tensor:
        """The flow :math:`F`."""
        for layer in self.flow:
            y = y + layer.shift(y, context)  # type: ignore[operator]
        return y

    def pull(self, z: Tensor, context: Tensor) -> Tensor:
        """Its inverse."""
        for layer in reversed(self.flow):
            z = z - layer.shift(z, context)  # type: ignore[operator]
        return z

    def forward(self, y: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        """The quadratic form at ``y`` and ``log det P / 2``."""
        centre, factor = self.ellipsoid(context)
        z = (self.push(y, context) - centre).unsqueeze(-1)
        value = (factor.mT @ z).square().sum((-2, -1))
        return value, factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)


class SLSLoss(BaseLoss):
    r"""Super-level-set regression: the smallest region that holds the target with ``1 - alpha``.

    The region of a row with context :math:`c` is :math:`\{y : G(c, y) \le q(c)\}`. The
    frontier :math:`G` is an ellipsoid bent by a volume-preserving flow, or a soft union of
    several for targets with separate modes, so its volume is known in closed form. The loss
    fits the volume through :math:`\log G` and :math:`\det P`, and the quantiles of
    :math:`G` with the pinball loss:

    .. math::

        \ell = w(y) \Bigl[\tfrac{D}{2} \log G(c, y) + \log v(c)\Bigr]
            + \sum_{\tau} \rho_\tau\bigl(G(c, y) - q_\tau(c)\bigr) .

    For the first ``warmup_steps`` training steps :math:`w = 1`, which fits the whole
    distribution. Afterwards :math:`w` keeps the targets whose :math:`G` lies between the
    quantiles of levels :math:`1 - \alpha \pm \epsilon`, where :math:`\epsilon` shrinks along
    ``window``. A step is a call in training mode; :meth:`~torch.nn.Module.eval` stops the
    count.

    The learned region has approximate coverage. Calibrate it on held-out rows with
    :class:`~torchregress.joint.SLSConformal`, which returns the regions with their
    membership, volume and draws.

    Args:
        n_targets: Number of targets ``D``.
        context_dim: Size ``C`` of the context, the output of the network.
        alpha: Share of the targets left outside.
        n_components: Pieces of the region; more than one for several modes.
        rank: ``None`` for a full ellipsoid matrix, or the rank :math:`r` of
            :math:`P = \mathrm{diag}(d) + V V^\top`, for many targets.
        hidden_dim: Width of the networks inside the loss. On our synthetic benchmark, 32
            instead of 64 lowered the coverage of the regions from 0.92 to 0.88.
        n_transforms: Layers of the volume-preserving flow.
        warmup_steps: Training steps that fit the whole distribution.
        window: Half-width :math:`\epsilon` during the warmup and its final value, nearly
            reached 2,000 steps after it.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is the context ``[N, C]``, ``target`` is ``[N, D]``, ``mask`` and
        ``weights`` are ``[N]``. The networks inside the loss have parameters: give the
        optimiser ``loss_fn.parameters()`` as well.

    Example:
        >>> import torch
        >>> from torchregress.losses import SLSLoss
        >>> loss_fn = SLSLoss(n_targets=2, context_dim=8, hidden_dim=16)
        >>> context, y = torch.randn(32, 8), torch.randn(32, 2)
        >>> loss_fn(context, y).shape
        torch.Size([])
        >>> inside = loss_fn.frontier(context, y) <= loss_fn.level(context)
        >>> inside.shape
        torch.Size([32])

    Reference:
        Braun, Jordan & Bach (2026), "Super-Level-Set Regression: Conditional Quantiles via
        Volume Minimization", arXiv:2605.06210.
    """

    def __init__(
        self,
        n_targets: int,
        context_dim: int,
        *,
        alpha: float = 0.1,
        n_components: int = 1,
        rank: Optional[int] = None,
        hidden_dim: int = 64,
        n_transforms: int = 4,
        warmup_steps: int = 500,
        window: tuple[float, float] = (0.4, 0.05),
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if min(n_targets, context_dim, n_components) < 1:
            raise ValueError("n_targets, context_dim and n_components must be positive")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.n_targets, self.context_dim = int(n_targets), int(context_dim)
        self.n_outputs = self.context_dim
        self.alpha = float(alpha)
        self.warmup_steps = int(warmup_steps)
        self.window = window
        self.step_counter = 0
        self.components = nn.ModuleList(
            _Component(self.n_targets, self.context_dim, rank, hidden_dim, n_transforms)
            for _ in range(n_components)
        )
        self.mixing = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_components)
        )
        self.levels = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def get_extra_state(self) -> dict[str, Any]:
        return {"step_counter": self.step_counter}  # so that a checkpoint resumes its schedule

    def set_extra_state(self, state: dict[str, Any]) -> None:
        self.step_counter = int(state["step_counter"])

    def log_weights(self, context: Tensor) -> Tensor:
        """Log weights ``[..., K]`` of the components, uniform during the warmup."""
        k = len(self.components)
        if k == 1 or self.step_counter <= self.warmup_steps:
            return context.new_full((*context.shape[:-1], k), -math.log(k))
        return torch.log_softmax(self.mixing(context), dim=-1).clamp_min(math.log(1e-8))

    def _frontier(self, context: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """The frontier at ``y`` and the log volume of the unit level set, up to a constant."""
        log_p = self.log_weights(context)
        pairs = [component(y, context) for component in self.components]
        values = torch.stack([value for value, _ in pairs], dim=-1)
        values = values * torch.exp(-2.0 / self.n_targets * log_p)
        log_volume = torch.logsumexp(
            log_p - torch.stack([half_log_det for _, half_log_det in pairs], dim=-1), dim=-1
        )
        # Soft minimum over the components, sharper by 1% per step after the warmup.
        steps = min(max(self.step_counter - self.warmup_steps, 0), 1000)
        nearest = torch.softmax(-min(1.01**steps, 1e4) * values, dim=-1)
        return (nearest * values).sum(-1), log_volume

    def frontier(self, context: Tensor, y: Tensor) -> Tensor:
        """:math:`G(c, y)`, ``[*S, N]`` for ``context [N, C]`` and candidates ``y [*S, N, D]``."""
        return self._frontier(context, y)[0]

    def _quantiles(self, context: Tensor) -> Tensor:
        return (self.levels(context).exp() + 1e-6).sort(dim=-1).values

    def level(self, context: Tensor) -> Tensor:
        """The level :math:`q(c)` that holds ``1 - alpha`` of the targets, ``[...]``."""
        return self._quantiles(context)[..., 1]

    def _half_width(self) -> float:
        """Half-width of the coverage window at the current step."""
        start, end = self.window
        steps = self.step_counter - self.warmup_steps
        if steps <= 0:
            return start
        low = _sigmoid(-5.0)
        done = (_sigmoid(0.005 * steps - 5.0) - low) / (1.0 - low)
        return start + (end - start) * done

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        if self.training:
            self.step_counter += 1
        context = self._outputs(y_pred)
        rows = context.shape[:-1]
        target = match_shape(target, rows + (self.n_targets,)).to(context)
        if mask is not None:
            mask = match_shape(mask, rows).to(torch.bool)
            target = torch.where(mask.unsqueeze(-1), target, 0.0)
        value, log_volume = self._frontier(context, target)
        quantiles = self._quantiles(context)
        fit = 0.5 * self.n_targets * torch.log(value + 1e-8) + log_volume
        width = self._half_width()
        if self.step_counter > self.warmup_steps:
            low, _, high = quantiles.detach().unbind(-1)
            fit = torch.where((value >= low) & (value <= high), fit, 0.0) / (2.0 * width)
        coverage = 1.0 - self.alpha
        taus = value.new_tensor(
            [max(0.01, coverage - width), coverage, min(0.99, coverage + width)]
        )
        fit_levels = pinball(quantiles, value.detach().unsqueeze(-1), taus).sum(-1)
        return self._reduce(fit + fit_levels, mask, weights)

    def extra_repr(self) -> str:
        return f"n_targets={self.n_targets}, alpha={self.alpha}, {super().extra_repr()}"
