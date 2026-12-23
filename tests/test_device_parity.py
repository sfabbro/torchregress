"""The library gives the same numbers on an accelerator as on the CPU.

These tests carry the ``cuda`` marker and are skipped without a GPU. They also run on another
device, ``TORCHREGRESS_PARITY_DEVICE=mps pytest -m cuda``; with ``cpu`` they still check the
dtypes: float32 inputs must give float32 outputs, close to the float64 ones.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from tests.cases import (
    CALIBRATION,
    LOC,
    LOSSES,
    METRICS,
    NEW,
    OPERATORS,
    STEPS,
    Y,
    loss_call,
)

pytestmark = pytest.mark.cuda
DEVICE = os.environ.get("TORCHREGRESS_PARITY_DEVICE", "cuda")
RANDOM = {"FlowMatchingLoss", "LabelShift"}  # they draw on the device
F64 = torch.float64
DTYPES = {"f32": torch.float32} | ({"f64": F64} if DEVICE != "mps" else {})  # MPS has no float64
every_dtype = pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)


def _tensors(obj: Any) -> list[Tensor]:
    if isinstance(obj, Tensor):
        return [obj]
    if isinstance(obj, dict):
        obj = list(obj.values())
    return [t for v in obj for t in _tensors(v)] if isinstance(obj, tuple | list) else []


def _moved(obj: Any, device: str, dtype: torch.dtype) -> Any:
    if isinstance(obj, nn.Module):
        return copy.deepcopy(obj).to(device, dtype)
    if isinstance(obj, Tensor):
        return obj.to(device, dtype if obj.is_floating_point() else obj.dtype)
    if isinstance(obj, dict):
        return {k: _moved(v, device, dtype) for k, v in obj.items()}
    return type(obj)(_moved(v, device, dtype) for v in obj) if isinstance(obj, tuple) else obj


def _run(build: Callable[..., Any], device: str, dtype: torch.dtype, grad: bool) -> list[Tensor]:
    """The outputs of a case on ``device``, and with ``grad`` their gradient in the first
    argument."""
    fn, args, kwargs = build(lambda obj: _moved(obj, device, dtype))
    first = args[0].clone().requires_grad_(grad)
    out = _tensors(fn(first, *args[1:], **kwargs))
    scored = [v.sum() for v in out if v.requires_grad]
    grads = torch.autograd.grad(sum(scored), first) if scored else ()
    for t in (*out, *grads):
        assert t.device.type == torch.device(device).type
        assert t.dtype == dtype or not t.is_floating_point()
    return [t.detach().cpu() for t in (*out, *grads)]


def _assert_parity(build: Callable[..., Any], dtype: torch.dtype, grad: bool = True) -> None:
    want, got = _run(build, "cpu", F64, grad), _run(build, DEVICE, dtype, grad)
    assert len(got) == len(want)
    tolerance = {"rtol": 1e-7, "atol": 1e-9} if dtype == F64 else {"rtol": 1e-3, "atol": 1e-3}
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a.to(b.dtype), b, equal_nan=True, **tolerance)


@every_dtype
@pytest.mark.parametrize("name", [name for name in LOSSES if name not in RANDOM])
def test_losses(name: str, dtype: torch.dtype) -> None:
    _assert_parity(lambda move: tuple(move(v) for v in loss_call(name)), dtype)


@every_dtype
@pytest.mark.parametrize("name", OPERATORS)
def test_operators(name: str, dtype: torch.dtype) -> None:
    _assert_parity(lambda move: (OPERATORS[name], move((LOC, Y)), {}), dtype)


@every_dtype
@pytest.mark.parametrize("name", METRICS)
def test_metrics(name: str, dtype: torch.dtype) -> None:
    _assert_parity(lambda move: (METRICS[name], move((LOC, Y)), {}), dtype, grad=False)


@every_dtype
@pytest.mark.parametrize("name", [name for name in STEPS if name not in RANDOM])
def test_post_hoc_steps(name: str, dtype: torch.dtype) -> None:
    def build(move: Callable[[Any], Any]) -> tuple:
        fitted = STEPS[name].fit(*move(CALIBRATION))
        return lambda x, y: STEPS[name].call(fitted, x, y), move(NEW), {}

    _assert_parity(build, dtype)
