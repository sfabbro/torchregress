"""Calibration-row fingerprints for post-hoc objects (private).

Every post-hoc object (calibrator, conformal predictor, test-time adapter) keeps the
keys of the rows it was fitted on, and the predictions it returns carry the keys of
every object upstream of them. A conformal fit refuses rows that an upstream object was
fitted on, because reusing them voids its finite-sample guarantee.

A row's key mixes a hash of the row's base prediction (the prediction that entered the
first post-hoc object of the chain) with a hash of its target, so the same rows give the
same keys at every step of a chain. Explicit ``rows=`` ids, when given, are kept as well
and compared with the ids of upstream fits. Keys are 64-bit; two different rows collide
with probability about ``2**-63``. Values are compared in single precision, so a step
that passes the same targets as float64 and another as float32 sees the same rows, and
rows that agree to single precision (the same prediction and the same target) share a
key: they hold the same calibration information.

What carries the keys is an attribute of the returned prediction. Functions that build a
new distribution from it (``tree_map``, the operators, ``to_table``) drop it, and the
check then sees no upstream fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TypeVar, Union

import torch
import torch.utils._pytree as _pytree
from torch import Tensor
from torch.distributions import Distribution

__all__ = ["Provenance", "check_fresh", "mark", "provenance", "row_keys"]

Prediction = Union[Distribution, Tensor]
_Out = TypeVar("_Out", Distribution, Tensor)

_ATTR = "_torchregress_provenance"
_MASK64 = (1 << 64) - 1


def _empty() -> Tensor:
    return torch.zeros(0, dtype=torch.long)


@dataclass(frozen=True)
class Provenance:
    """What a returned prediction carries: its base prediction and the upstream fits."""

    base: Prediction  # rows correspond one to one with the carrying prediction's rows
    fitted: Tensor = field(default_factory=_empty)  # keys of rows used by upstream fits
    fitted_ids: Tensor = field(default_factory=_empty)  # explicit ids used upstream


def _signed(u: int) -> int:
    return u - (1 << 64) if u >= 1 << 63 else u


def _constants(n: int, seed: int) -> list[int]:
    """``n`` odd 64-bit multipliers from splitmix64: the same in every session and version."""
    out, state = [], seed
    for _ in range(n):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        out.append(_signed((z ^ (z >> 31)) | 1))
    return out


def _mix(h: Tensor) -> Tensor:
    """Finaliser that spreads every input bit over the key (int64 arithmetic wraps)."""
    h = h ^ (h >> 31)
    h = h * _signed(0xBF58476D1CE4E5B9)
    h = h ^ (h >> 27)
    h = h * _signed(0x94D049BB133111EB)
    return h ^ (h >> 31)


def _hash_rows(columns: Tensor, seed: int) -> Tensor:
    """One int64 per row of ``columns [n, k]``, from the bits of its values.

    Values are read as float32, so a step that passes the same values in another
    precision or as integers gets the same keys; ``+ 0.0`` makes -0.0 equal 0.0.
    """
    bits = (columns.to(torch.float32) + 0.0).view(torch.int32).to(torch.long)
    consts = torch.tensor(_constants(bits.shape[1], seed), dtype=torch.long, device=bits.device)
    return _mix((bits * consts).sum(1))


def _n_rows(pred: Prediction) -> int:
    if isinstance(pred, Distribution):
        return int(torch.Size(pred.batch_shape).numel())
    return int(pred.shape[0]) if pred.dim() > 0 else 1


def _base_columns(pred: Prediction, n: int) -> Optional[Tensor]:
    """The values that identify each row of a prediction, as ``[n, k]``."""
    if isinstance(pred, Tensor):
        return pred.reshape(n, -1)
    batch = tuple(pred.batch_shape)
    leaves = [leaf for leaf in _pytree.tree_leaves(pred) if isinstance(leaf, Tensor)]
    try:
        columns = [leaf.expand(batch + leaf.shape[len(batch) :]).reshape(n, -1) for leaf in leaves]
        if not columns:  # a class that is not a pytree node
            columns = _summary_columns(pred, n)
    except (RuntimeError, NotImplementedError, AttributeError):
        return None
    return torch.cat([c.to(torch.float64) for c in columns], 1)


def _summary_columns(pred: Distribution, n: int) -> list[Tensor]:
    """The ``center`` of a joint predictive, else the mean and variance. Any Monte
    Carlo draws they cost come from a fixed seed (the caller's RNG state is restored),
    so that two predictions of the same rows get the same keys."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        if hasattr(type(pred), "center"):
            return [getattr(pred, "center").reshape(n, -1)]
        columns = [pred.mean.reshape(n, -1)]
        try:
            columns.append(pred.variance.reshape(n, -1))
        except (NotImplementedError, AttributeError):
            pass
        return columns


def provenance(pred: Prediction) -> Provenance:
    """The provenance ``pred`` carries, or a fresh one with ``pred`` as its own base."""
    carried = getattr(pred, _ATTR, None)
    return carried if isinstance(carried, Provenance) else Provenance(base=pred)


@torch.no_grad()
def row_keys(
    pred: Prediction, y: Tensor, rows: Optional[Tensor] = None
) -> tuple[Optional[Tensor], Optional[Tensor]]:
    """Keys of the calibration rows ``(pred, y)`` and their explicit ids, if any.

    ``y`` holds one target (or target vector) per row of ``pred``. The keys are ``None``
    when the base prediction cannot be read row by row.
    """
    n = _n_rows(pred)
    ids = None
    if rows is not None:
        ids = torch.as_tensor(rows).reshape(-1).to(torch.long)
        if ids.numel() != n:
            raise ValueError(f"rows= has {ids.numel()} ids for {n} calibration rows")
    base = provenance(pred).base
    columns = _base_columns(base, n) if _n_rows(base) == n else None
    if columns is None:
        return None, ids
    target = torch.as_tensor(y).detach().reshape(n, -1).to(columns.device)
    keys = _mix(_hash_rows(columns, seed=1) * _signed(0x2545F4914F6CDD1D) + _hash_rows(target, 2))
    return keys, ids


def check_fresh(pred: Prediction, keys: Optional[Tensor], ids: Optional[Tensor], what: str) -> None:
    """Raise when calibration rows were already used by an object upstream of ``pred``."""
    upstream = provenance(pred)
    reused = 0
    if keys is not None and upstream.fitted.numel():
        reused = int(torch.isin(keys, upstream.fitted.to(keys.device)).sum())
    if ids is not None and upstream.fitted_ids.numel():
        reused = max(reused, int(torch.isin(ids, upstream.fitted_ids.to(ids.device)).sum()))
    if reused:
        n = _n_rows(pred)
        raise ValueError(
            f"{what}: {reused} of {n} calibration rows were already used to fit an object "
            "upstream of this prediction, which voids the coverage guarantee. Fit each "
            "post-hoc step on its own rows, or cross-fit them with cv=."
        )


def mark(
    out: _Out,
    source: Prediction,
    keys: Optional[Tensor],
    ids: Optional[Tensor] = None,
) -> _Out:
    """Attach to ``out`` the provenance of ``source`` plus one object's fitted rows.

    ``out`` keeps the rows of ``source``. Under ``torch.compile`` nothing is attached.
    """
    if torch.compiler.is_compiling():
        return out
    upstream = provenance(source)
    fitted, fitted_ids = upstream.fitted, upstream.fitted_ids
    if keys is not None:
        fitted = torch.cat([fitted.to(keys.device), keys])
    if ids is not None:
        fitted_ids = torch.cat([fitted_ids.to(ids.device), ids])
    try:
        setattr(out, _ATTR, Provenance(upstream.base, fitted, fitted_ids))
    except AttributeError:  # an object that takes no attributes keeps no provenance
        pass
    return out
