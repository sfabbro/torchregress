"""Ordered outputs for regression heads.

Positivity, bounds and the simplex use torch's own constraint algebra:
``torch.distributions.transform_to(constraints.positive)``,
``transform_to(constraints.interval(a, b))`` and ``transform_to(constraints.simplex)``
map a raw output onto each set (see the constraints page of the docs). Sorting is not
a bijection, so it stays here.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class NonCrossingSort(nn.Module):
    """Sort outputs along a dimension to enforce non-crossing order.

    Examples:
        >>> import torch
        >>> from torchregress.constraints import NonCrossingSort
        >>> NonCrossingSort()(torch.tensor([[0.3, -0.1, 0.8]]))
        tensor([[-0.1000,  0.3000,  0.8000]])
    """

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        return torch.sort(x, dim=self.dim).values


__all__ = ["NonCrossingSort"]
