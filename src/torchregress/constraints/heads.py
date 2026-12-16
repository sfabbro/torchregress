"""Constraint-aware output heads for regression models."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class NonNegativeHead(nn.Module):
    """Wrap a base head and enforce non-negative outputs via softplus.

    Examples:
        >>> import torch
        >>> from torchregress.constraints import NonNegativeHead
        >>> head = NonNegativeHead(torch.nn.Linear(3, 1))
        >>> bool((head(torch.randn(5, 3)) >= 0).all())
        True
    """

    def __init__(self, module: nn.Module, beta: float = 1.0) -> None:
        super().__init__()
        self.module = module
        self.beta = beta

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        return F.softplus(self.module(x, *args, **kwargs), beta=self.beta)


class BoundedHead(nn.Module):
    """Wrap a base head and map outputs into [low, high] via sigmoid.

    Examples:
        >>> import torch
        >>> from torchregress.constraints import BoundedHead
        >>> head = BoundedHead(torch.nn.Linear(3, 1), low=-1.0, high=2.0)
        >>> y = head(torch.randn(5, 3))
        >>> bool((y > -1).all() and (y < 2).all())
        True
    """

    def __init__(self, module: nn.Module, low: float = 0.0, high: float = 1.0) -> None:
        super().__init__()
        if not low < high:
            raise ValueError("BoundedHead requires low < high")
        self.module = module
        self.low = low
        self.high = high

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        raw = self.module(x, *args, **kwargs)
        return self.low + (self.high - self.low) * torch.sigmoid(raw)


class SimplexHead(nn.Module):
    """Wrap a base head and enforce simplex outputs (non-negative, sum-to-one).

    Examples:
        >>> import torch
        >>> from torchregress.constraints import SimplexHead
        >>> head = SimplexHead(torch.nn.Linear(3, 4))
        >>> head(torch.randn(5, 3)).sum(-1)
        tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000], grad_fn=<SumBackward1>)
    """

    def __init__(self, module: nn.Module, dim: int = -1) -> None:
        super().__init__()
        self.module = module
        self.dim = dim

    def forward(self, x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        raw = self.module(x, *args, **kwargs)
        return torch.softmax(raw, dim=self.dim)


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


class SpectralNormWrapper(nn.Module):
    """Apply spectral normalization to a module and expose a wrapper forward.

    Examples:
        >>> import torch
        >>> from torchregress.constraints import SpectralNormWrapper
        >>> layer = SpectralNormWrapper(torch.nn.Linear(3, 2))
        >>> layer(torch.randn(4, 3)).shape
        torch.Size([4, 2])
    """

    def __init__(self, module: nn.Module, name: str = "weight") -> None:
        super().__init__()
        self.module = nn.utils.parametrizations.spectral_norm(module, name=name)

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        out = self.module(*args, **kwargs)
        if not isinstance(out, torch.Tensor):
            raise TypeError("SpectralNormWrapper expects wrapped module to return a Tensor")
        return out


__all__ = [
    "NonNegativeHead",
    "BoundedHead",
    "SimplexHead",
    "NonCrossingSort",
    "SpectralNormWrapper",
]
