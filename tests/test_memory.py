"""No operator, metric or post-hoc step needs memory that grows faster than the rows."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from tests.cases import METRICS, OPERATORS, STEPS, rows


class _Peak(TorchDispatchMode):
    """The most bytes that the tensors made in the block held at once."""

    def __init__(self) -> None:
        super().__init__()
        self.held: dict[int, int] = {}
        self.bytes = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, Tensor) and t.untyped_storage()._cdata not in self.held:
                storage = t.untyped_storage()
                self.held[storage._cdata] = storage.nbytes()
                weakref.finalize(storage, self.held.pop, storage._cdata, None)
                self.bytes = max(self.bytes, sum(self.held.values()))
        return out


@pytest.fixture(autouse=True)
def _small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 1 << 16)


def _peak(call: Callable[..., Any], *args: Tensor) -> int:
    with _Peak() as peak:
        call(*args)
    return peak.bytes


@pytest.mark.parametrize("name", [*OPERATORS, *METRICS])
def test_calls(name: str) -> None:
    call = (OPERATORS | METRICS)[name]
    few, many = (
        _peak(call, torch.linspace(-0.5, 1.0, n), torch.linspace(-1.47, 2.03, n))
        for n in (1000, 4000)
    )
    assert many < 5 * few


@pytest.mark.parametrize("name", STEPS)
def test_post_hoc_steps(name: str) -> None:
    fit, call = STEPS[name].fit, STEPS[name].call
    few, many = rows(1000, 1), rows(4000, 1)
    assert _peak(fit, *many) < 5 * _peak(fit, *few)
    assert _peak(call, fit(*many), *many) < 5 * _peak(call, fit(*few), *few)
