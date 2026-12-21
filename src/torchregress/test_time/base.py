"""Small shared helpers for test-time tooling."""

from __future__ import annotations

from typing import Iterable

import torch


def flatten_adaptation_parameters(
    groups: dict[str, Iterable[torch.nn.Parameter]],
) -> list[torch.nn.Parameter]:
    """
    Flatten a dictionary of parameter groups into a unique list of parameters.

    Parameters
    ----------
    groups : dict[str, Iterable[torch.nn.Parameter]]
        Dictionary mapping group names to iterables of PyTorch parameters.

    Returns
    -------
    list[torch.nn.Parameter]
        A flat list of unique parameters.

    Examples
    --------
    >>> import torch
    >>> from torchregress.test_time import flatten_adaptation_parameters
    >>> net = torch.nn.Linear(2, 1)
    >>> params = flatten_adaptation_parameters({"all": net.parameters(), "bias": [net.bias]})
    >>> len(params)
    2
    """
    seen: set[int] = set()
    params: list[torch.nn.Parameter] = []
    for values in groups.values():
        for param in values:
            ident = id(param)
            if ident not in seen:
                seen.add(ident)
                params.append(param)
    return params


__all__ = ["flatten_adaptation_parameters"]
