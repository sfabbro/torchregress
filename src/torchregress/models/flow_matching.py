"""Velocity network of a flow-matching model."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

__all__ = ["FlowMatchingMLP"]


class FlowMatchingMLP(nn.Module):
    r"""MLP velocity field :math:`v(y, t, c)` for :class:`~torchregress.losses.FlowMatchingLoss`.

    The time enters through sines and cosines of :math:`\pi k t`, :math:`k = 1, 2, \dots`

    Args:
        n_targets: Number of targets ``D``.
        context_dim: Size ``C`` of the context.
        hidden_dims: Widths of the hidden layers.
        time_embedding: Number of time features.

    Shapes:
        ``y`` is ``[..., D]``, ``t`` is ``[...]``, ``context`` is ``[..., C]``; returns
        ``[..., D]``.

    Example:
        >>> import torch
        >>> from torchregress.models import FlowMatchingMLP
        >>> velocity = FlowMatchingMLP(n_targets=2, context_dim=3, hidden_dims=(32,))
        >>> velocity(torch.randn(16, 2), torch.rand(16), torch.randn(16, 3)).shape
        torch.Size([16, 2])
    """

    frequencies: Tensor

    def __init__(
        self,
        n_targets: int,
        context_dim: int,
        *,
        hidden_dims: Sequence[int] = (128, 128),
        time_embedding: int = 16,
    ) -> None:
        super().__init__()
        self.time_embedding = int(time_embedding)
        widths = [int(n_targets) + int(context_dim) + self.time_embedding, *hidden_dims]
        layers: list[nn.Module] = []
        for before, after in zip(widths, widths[1:]):
            layers += [nn.Linear(before, after), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Linear(widths[-1], int(n_targets)))
        k = torch.arange(1, (self.time_embedding + 1) // 2 + 1)
        self.register_buffer("frequencies", torch.pi * k)

    def forward(self, y: Tensor, t: Tensor, context: Tensor) -> Tensor:
        phase = t.unsqueeze(-1) * self.frequencies.to(y.dtype)
        time = torch.cat([phase.sin(), phase.cos()], dim=-1)[..., : self.time_embedding]
        return self.net(torch.cat([y, time, context], dim=-1))
