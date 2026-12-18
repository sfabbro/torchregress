"""Cross-fitted conformal prediction (CV+) over post-hoc steps (private).

A conformal fit with ``cv=K`` splits its rows into ``K`` folds. Every post-hoc step
upstream of its prediction that was fitted on these rows (a calibrator, another
conformal step) is refitted ``K`` times, each time without one fold, and the fold's
scores come from the copies that never saw it. A new prediction goes through each of
the ``K`` chains of copies, and the sets are combined by the CV+ rule (Barber et al.
2021) for any nested family of sets (Gupta, Kuchibhotla and Ramdas 2022).

Steps are found through the provenance of the prediction (``torchregress._rows``):
each step records the object, how it was fitted and the arguments of its call. A step
whose rows contain all of the conformal rows is refitted without each fold (rows it
saw beyond them stay in every refit, as fixed extra data); a step that saw none of them
stays as it is, unless its own input came from a step that is refitted; a step that saw
only some of them is an error, because no refit of it treats the conformal rows alike.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress._rows import _FIT, Provenance, Step, provenance
from torchregress.distributions.pytree import tree_map

Prediction = Union[Distribution, Tensor]
# Values of one block of CV+ candidates ([calibration rows, test rows, components]).
_BLOCK_VALUES = 1 << 22


def n_rows(pred: Any) -> int:
    if isinstance(pred, Distribution):
        shape = tuple(pred.batch_shape)
        return int(shape[0]) if shape else 1
    t = torch.as_tensor(pred)
    return int(t.shape[0]) if t.dim() else 1


def fold_ids(cv: Union[int, Tensor, Sequence[int], np.ndarray], n: int, who: str) -> Tensor:
    """Fold of each of ``n`` rows, ``0 .. K-1``.

    ``cv`` is a number of folds ``K`` (rows are dealt to the folds in a fixed random
    order, the same in every session) or one fold label per row (spatial blocks, say).
    """
    if isinstance(cv, bool):
        raise TypeError(f"{who}: cv= takes a number of folds or one fold label per row")
    if isinstance(cv, int):
        if not 2 <= cv <= n:
            raise ValueError(f"{who}: cv={cv} needs 2 <= cv <= {n} (the number of rows)")
        order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
        return order % cv
    labels = torch.as_tensor(cv)
    if labels.dim() != 1 or labels.shape[0] != n:
        raise ValueError(
            f"{who}: cv= labels need one entry per row ({n}), got {tuple(labels.shape)}"
        )
    if labels.is_floating_point() or labels.dtype == torch.bool:
        raise TypeError(f"{who}: cv= labels must be integers, got {labels.dtype}")
    _, folds = torch.unique(labels.cpu(), return_inverse=True)
    if int(folds.max()) < 1:
        raise ValueError(f"{who}: cv= labels name a single fold; cross-fitting needs two or more")
    return folds


def take_rows(pred: Any, idx: Tensor) -> Any:
    """Rows ``idx`` of a prediction (tensor, pytree distribution or joint predictive)."""
    if isinstance(pred, Tensor):
        return pred[idx.to(pred.device)]
    if isinstance(pred, np.ndarray):
        return pred[idx.cpu().numpy()]
    select = getattr(type(pred), "select", None)
    if select is not None and hasattr(type(pred), "event_dim"):  # a joint predictive
        return pred.select(idx)
    if not isinstance(pred, Distribution):
        raise TypeError(f"cannot take rows of a {type(pred).__name__}")
    try:
        out = tree_map(lambda t: t[idx.to(t.device)], pred)
    except (AttributeError, TypeError, IndexError, RuntimeError, ValueError) as err:
        raise TypeError(
            f"cannot take rows of a {type(pred).__name__} (it is not a registered "
            "distribution), so its steps cannot be cross-fitted"
        ) from err
    if out is pred or n_rows(out) != idx.numel():
        raise TypeError(f"cannot take rows of a {type(pred).__name__}")
    return out


def take_arg(value: Any, idx: Optional[Tensor], n: int) -> Any:
    """Rows ``idx`` of a per-row argument (a tensor or array with ``n`` rows); other
    arguments as they are."""
    if idx is None:
        return value
    if isinstance(value, Tensor) and value.dim() and value.shape[0] == n:
        return value[idx.to(value.device)]
    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == n:
        return value[idx.cpu().numpy()]
    return value


def _match(fitted: Tensor, ours: Tensor) -> tuple[Optional[Tensor], int]:
    """Where each of ``ours`` sits among ``fitted`` (equal values matched in order, so
    repeated rows pair one to one), and how many of ``ours`` are there.

    Returns ``(positions, count)``: positions when all of ours are among the fitted
    rows, else ``None``.
    """
    fitted = fitted.reshape(-1).cpu()
    ours = ours.reshape(-1).cpu()
    f_sorted, f_perm = torch.sort(fitted, stable=True)
    o_sorted, o_perm = torch.sort(ours, stable=True)
    rank = torch.arange(o_sorted.numel()) - torch.searchsorted(o_sorted, o_sorted)
    lo = torch.searchsorted(f_sorted, o_sorted)
    hi = torch.searchsorted(f_sorted, o_sorted, right=True)
    slot = lo + rank
    found = slot < hi
    count = int(found.sum())
    if count < ours.numel():
        return None, count
    positions = torch.empty_like(o_perm)
    positions[o_perm] = f_perm[slot]
    return positions, count


def _key(step: Step) -> tuple[int, int]:
    """A step's fitted object and fit record: the same pair is the same fitted step,
    wherever it was applied."""
    return (id(step.obj), id(step.fit))


def _through(prov: Provenance, chain: Sequence[Any], idx: Optional[Tensor]) -> Any:
    """Rows ``idx`` (all when ``None``) of the base of ``prov`` through ``chain``, with
    the call arguments of the steps of ``prov``."""
    out = prov.base if idx is None else take_rows(prov.base, idx)
    n = n_rows(prov.base)
    for step, obj in zip(prov.steps, chain):
        call = {name: take_arg(v, idx, n) for name, v in step.call.items()}
        out = obj(out, **call)
    return out


class CrossFit:
    """The ``K`` chains of refitted steps behind a cross-fitted conformal fit."""

    def __init__(
        self,
        pred: Prediction,
        keys: Optional[Tensor],
        ids: Optional[Tensor],
        folds: Tensor,
        who: str,
    ) -> None:
        prov = provenance(pred)
        self.prov: Optional[Provenance] = prov  # the calibration rows, until freeze()
        self.steps: tuple[Step, ...] = prov.steps
        self.folds = folds
        self.k = int(folds.max()) + 1
        self.who = who
        self._keys, self._ids = keys, ids
        # Caches of the fit, keyed by the identity of a step's object and fit record
        # (kept alive by ``steps``); ``freeze`` replaces them by the fold chains.
        self._positions: dict[tuple[int, int], Optional[Tensor]] = {}
        self._needs: dict[tuple[int, int], bool] = {}
        self._versions: list[dict[tuple[int, int], Any]] = [{} for _ in range(self.k)]
        self._chains: Optional[list[list[Any]]] = None
        self.active = any(self._needs_refit(s) for s in self.steps)

    def __deepcopy__(self, memo: dict) -> CrossFit:
        return self  # shared like the records it holds

    # -- which steps are refitted --------------------------------------------

    def _position(self, step: Step) -> Optional[Tensor]:
        """Positions of the conformal rows among the rows ``step`` was fitted on, or
        ``None`` when it saw none of them."""
        key = _key(step)
        if key in self._positions:
            return self._positions[key]
        rec = step.fit
        name = type(step.obj).__name__
        their_keys, their_ids = (
            (rec.keys, rec.ids) if rec is not None else getattr(step.obj, "_rows", (None, None))
        )
        if self._ids is not None and their_ids is not None:
            mine, theirs = self._ids, their_ids
        elif self._keys is not None and their_keys is not None:
            mine, theirs = self._keys, their_keys
        elif their_keys is None and their_ids is None:
            mine = theirs = None  # nothing known of its rows (as for check_fresh)
        else:
            raise ValueError(
                f"{self.who}: cannot match these rows with the rows {name} was fitted "
                "on; pass rows= ids to both fits"
            )
        pos: Optional[Tensor] = None
        if mine is not None and theirs is not None:
            pos, count = _match(theirs, mine)
            if count and rec is None:
                raise ValueError(
                    f"{self.who}: {name} was fitted on {count} of these rows and keeps no "
                    "record of its fit, so cv= cannot refit it"
                )
            if pos is None and count:
                raise ValueError(
                    f"{self.who}: {name} was fitted on {count} of these {mine.numel()} "
                    "rows. cv= refits an upstream step without each fold, so the step "
                    "must have been fitted on all of these rows or on none of them"
                )
        self._positions[key] = pos
        return pos

    def _needs_refit(self, step: Step) -> bool:
        key = _key(step)
        if key not in self._needs:
            self._needs[key] = False  # a step cannot depend on itself
            rec = step.fit
            upstream = provenance(rec.pred).steps if rec is not None else ()
            self._needs[key] = self._position(step) is not None or any(
                self._needs_refit(s) for s in upstream
            )
        return self._needs[key]

    # -- the fold chains -----------------------------------------------------

    def version(self, step: Step, k: int) -> Any:
        """The copy of ``step`` that never saw fold ``k`` (the object itself when no
        refit is needed)."""
        if not self._needs_refit(step):
            return step.obj
        versions = self._versions[k]
        key = _key(step)
        if key not in versions:
            rec = step.fit
            assert rec is not None
            n = n_rows(rec.pred)
            keep = torch.ones(n, dtype=torch.bool)
            pos = self._position(step)
            if pos is not None:
                keep[pos[self.folds == k]] = False
            idx = keep.nonzero().squeeze(1)
            pred = self.apply(provenance(rec.pred), k, idx)
            memo = {id(r): r for r in (rec, getattr(step.obj, _FIT, None)) if r is not None}
            fresh = copy.deepcopy(step.obj, memo)
            args = {name: take_arg(v, idx, n) for name, v in rec.args.items()}
            try:
                fresh.fit(pred, take_arg(torch.as_tensor(rec.y), idx, n), **args)
            except (ValueError, RuntimeError) as err:
                raise type(err)(
                    f"{self.who}: refitting {type(step.obj).__name__} without fold {k} "
                    f"({idx.numel()} of its {n} rows) failed: {err}"
                ) from err
            try:  # nothing refits a copy again: let its fold's rows go
                setattr(fresh, _FIT, None)
            except AttributeError:
                pass
            versions[key] = fresh
        return versions[key]

    def apply(self, prov: Provenance, k: int, idx: Optional[Tensor] = None) -> Any:
        """Rows ``idx`` (all when ``None``) of the base of ``prov`` through the fold-``k``
        versions of its steps (refitting them as needed, during the fit)."""
        chain = [self.version(step, k) for step in prov.steps]
        return _through(prov, chain, idx)

    def freeze(self) -> None:
        """Keep the fold-``k`` versions of the top-level steps, the only ones a call
        uses, and drop what only the fit needed (the calibration rows among it, which a
        pickled predictor would otherwise carry)."""
        self._chains = [[self.version(step, k) for step in self.steps] for k in range(self.k)]
        self._positions, self._needs = {}, {}
        self._versions = [{} for _ in range(self.k)]
        self.steps = tuple(Step(step.obj, step.fit, {}) for step in self.steps)
        self.prov = None

    def predict(self, prov: Provenance, k: int, idx: Optional[Tensor] = None) -> Any:
        """Rows ``idx`` of a new prediction through the fold-``k`` chain (after
        :meth:`check_chain`): each step's call arguments come from ``prov``."""
        assert self._chains is not None, "freeze() the fit first"
        return _through(prov, self._chains[k], idx)

    def check_chain(self, prov: Provenance) -> None:
        """Raise unless ``prov`` went through the steps this fit was cross-fitted over."""
        same = len(prov.steps) == len(self.steps) and all(
            a.obj is b.obj and a.fit is b.fit for a, b in zip(prov.steps, self.steps)
        )
        if not same:
            ours = " -> ".join(type(s.obj).__name__ for s in self.steps) or "none"
            theirs = " -> ".join(type(s.obj).__name__ for s in prov.steps) or "none"
            raise ValueError(
                f"{self.who} was cross-fitted (cv=) over the steps {ours}, so it takes "
                f"predictions made by those fitted steps; this one went through {theirs}. "
                "Call it on the output of the same objects (fit it again after refitting "
                "any of them)."
            )


BoundsAt = Callable[[Any, Tensor, Optional[Tensor]], tuple[Tensor, Tensor]]


def scores_by_fold(scores: Tensor, folds: Tensor) -> tuple[Tensor, ...]:
    """The scores of the rows of each fold, fold ``k`` at position ``k``: split once at
    fit, so that a call (which ``torch.compile`` may trace) selects nothing by value."""
    folds = folds.to(scores.device)
    return tuple(scores[folds == k] for k in range(int(folds.max()) + 1))


def cv_plus(
    fold_pred: Callable[[int, Optional[Tensor]], Any],
    m: int,
    per_row: int,
    by_fold: Sequence[Tensor],
    alpha: float,
    bounds_at: BoundsAt,
    x: Optional[Tensor] = None,
    splittable: bool = True,
) -> tuple[Tensor, Tensor]:
    """CV+ bounds of ``m`` new rows, ``[m, per_row]``.

    ``fold_pred(k, idx)`` is the prediction of rows ``idx`` (all when ``None``) by the
    model that never saw fold ``k``, and ``by_fold[k]`` the scores of the calibration
    rows of fold ``k`` (:func:`scores_by_fold`); ``bounds_at(pred, q, x)`` gives the
    bounds ``[r, rows, per_row]`` of the nested sets of each row at the thresholds
    ``q [r]``. The lower bound is the ``floor(alpha (n+1))``-th smallest of the
    candidates of the ``n`` calibration rows (each with the model of its fold and its
    own score), the upper bound the ``ceil((1-alpha)(n+1))``-th smallest (Barber et al.
    2021, eq. 6).
    """
    n = sum(int(q.numel()) for q in by_fold)
    k_lo = math.floor(alpha * (n + 1))
    k_hi = math.ceil((1.0 - alpha) * (n + 1))
    block = m if not splittable else max(1, _BLOCK_VALUES // max(1, n * per_row))
    lowers, uppers = [], []
    for start in range(0, m, block):
        idx = None if block >= m else torch.arange(start, min(m, start + block))
        x_b = x if x is None or idx is None else x[idx.to(x.device)]
        lo_parts, hi_parts = [], []
        for k, q in enumerate(by_fold):
            if q.numel():
                lo, hi = bounds_at(fold_pred(k, idx), q, x_b)
                lo_parts.append(lo)
                hi_parts.append(hi)
        lo_all = torch.cat(lo_parts)
        hi_all = torch.cat(hi_parts)
        if k_lo >= 1:
            lowers.append(torch.kthvalue(lo_all, k_lo, dim=0).values)
        else:
            lowers.append(torch.full_like(lo_all[0], float("-inf")))
        if k_hi <= n:
            uppers.append(torch.kthvalue(hi_all, k_hi, dim=0).values)
        else:
            uppers.append(torch.full_like(hi_all[0], float("inf")))
    return torch.cat(lowers), torch.cat(uppers)


def splits_by_rows(pred: Any) -> bool:
    """Whether :func:`take_rows` works on ``pred``."""
    try:
        take_rows(pred, torch.zeros(1, dtype=torch.long))
    except TypeError:
        return False
    return True
