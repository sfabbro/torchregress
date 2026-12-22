"""Workarounds for PyTorch behaviour."""

import gc
from collections.abc import Generator
from contextlib import contextmanager

import torch


@contextmanager
def _collect_transform_cycles() -> Generator[None]:
    """Free the reference cycles that inverting a ``torch.distributions`` transform leaves.

    ``Transform.inv`` caches its ``_InverseTransform`` with a strong reference
    (torch 2.14), and the inverse references the transform back, so every
    ``t.inv(y)`` call on a freshly built transform leaves a cycle holding that
    transform's parameter tensors.  zuko builds such transforms per call and
    per autoregressive pass (``meta(x).inv(y)``), so sampling an NSF with
    ``N`` draws strands ``O(N * features * transforms * bins)`` floats (about
    11 KiB per 6-D draw, 3 transforms, 8 bins) until Python's cyclic collector
    runs.  Its thresholds count Python objects, not tensor bytes, so on CUDA
    the garbage piles up across calls until the device runs out of memory.

    Automatic collection is paused inside the block so every object it creates
    stays in the youngest generation, then that generation alone is collected
    on exit: the cost scales with the block's own objects, not the heap.
    Results are unchanged; only the lifetime of unreachable tensors is.
    """
    if torch.compiler.is_compiling():  # a compiled graph builds no Python objects per call
        yield
        return
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
        gc.collect(0)
