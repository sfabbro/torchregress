"""Predictions as tables: tensor columns plus string metadata.

:func:`to_table` turns a distribution into a dict of tensors, one row per batch
element, and a metadata dict of short string keys; :func:`from_table` rebuilds
a distribution from them. The columns and the metadata go into a FITS table or
a Parquet file as they are, for example with torchfits::

    columns, meta = to_table(model_dist, kind="quantiles", levels=[0.16, 0.5, 0.84])
    torchfits.table.write("pred.fits", columns, header=meta)

Kinds:

========== ===================================================== ======================
kind       columns                                               rebuilt as
========== ===================================================== ======================
params     one per parameter (named by its path in the tree)     the same distribution
quantiles  one per level, ``q<level>``                           QuantileDistribution
samples    ``samples``: draws per row                            Empirical
histogram  ``probs`` per bin (``edges`` too when per row)        Histogram
mixture    ``weights``, ``means``, ``scales`` of K Gaussians     MixtureSameFamily
========== ===================================================== ======================

Cells with more than one axis are stored flat; the metadata keeps their shape.
Reading back runs no pickle: ``params`` tables rebuild only registered classes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union, cast

import numpy as np
import torch
import torch.utils._pytree as _pytree
from torch import Tensor
from torch.distributions import Categorical, Distribution, MixtureSameFamily, Normal

from ..utils.numerics import to_f64
from ._univariate import _cdf, _quantile
from .empirical import Empirical, Histogram, QuantileDistribution
from .pytree import _map_params, _reference_tensor

__all__ = ["from_table", "to_table"]

_VERSION = "1"
_KINDS = ("params", "quantiles", "samples", "histogram", "mixture")


def to_table(
    dist: Distribution,
    kind: str = "params",
    *,
    levels: Optional[Union[Tensor, Sequence[float]]] = None,
    n_samples: Optional[int] = None,
    edges: Optional[Union[Tensor, Sequence[float]]] = None,
    chunk_size: Optional[int] = None,
) -> tuple[dict[str, Tensor], dict[str, str]]:
    """Columns and metadata that store ``dist``, one row per batch element.

    Args:
        dist: The predictive distribution.
        kind: ``"params"`` (exact), ``"quantiles"`` (needs ``levels``),
            ``"samples"`` (needs ``n_samples`` unless ``dist`` is
            :class:`Empirical`), ``"histogram"`` (needs ``edges``, shared
            ``[K + 1]`` or per row ``[*batch, K + 1]``; mass outside the edges is
            dropped) or ``"mixture"`` (a Normal or a Gaussian mixture).
        levels: Quantile levels in ``(0, 1)``.
        n_samples: Draws per row.
        edges: Histogram bin edges.
        chunk_size: Rows per chunk while computing quantiles, draws or bin
            masses, which bounds memory for large tables.

    Returns:
        ``(columns, meta)``: detached tensors with the rows first, and string
        metadata under the keys ``TRKIND``, ``TRVERS`` and ``TRMETA`` (JSON).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import from_table, to_table
        >>> d = Normal(torch.zeros(3), torch.ones(3))
        >>> columns, meta = to_table(d, "quantiles", levels=[0.16, 0.5, 0.84])
        >>> list(columns), meta["TRKIND"]
        (['q0.16', 'q0.5', 'q0.84'], 'quantiles')
        >>> type(from_table(columns, meta)).__name__
        'QuantileDistribution'
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    batch = dist.batch_shape
    info: dict[str, Any] = {"batch_shape": list(batch)}
    lead = len(batch)  # batch axes in front of each computed column
    if kind == "params":
        columns = _params(dist, info)
    elif kind == "mixture":
        columns = _mixture(dist)
    else:
        flat = _rows(dist)
        lead = len(flat.batch_shape)
        if kind == "quantiles":
            columns = _quantiles(flat, levels, chunk_size, info)
        elif kind == "samples":
            columns = _samples(flat, n_samples, chunk_size, info)
        else:
            columns = _histogram(flat, batch, edges, chunk_size, info)
    rows = math.prod(batch)
    shapes: dict[str, list[int]] = {}
    out: dict[str, Tensor] = {}
    for name, value in columns.items():
        cell = value.shape[lead:]
        shapes[name] = list(cell)
        flat_value = value.reshape((rows, -1)) if len(cell) > 1 else value.reshape((rows,) + cell)
        out[name] = flat_value.detach().contiguous()
    info["columns"] = shapes
    meta = {"TRKIND": kind, "TRVERS": _VERSION, "TRMETA": json.dumps(info, separators=(",", ":"))}
    return out, meta


def from_table(columns: Mapping[str, Any], meta: Mapping[Any, Any]) -> Distribution:
    """Rebuild the distribution that :func:`to_table` stored.

    The row count comes from the columns, so a table written in chunks under
    the metadata of its first chunk reads back whole.

    Args:
        columns: The columns, as tensors or arrays: for instance a dict read
            back from a FITS table, an astropy ``Table`` or a pandas
            ``DataFrame``.
        meta: The metadata, with at least ``TRKIND`` and ``TRMETA``: a dict, a
            FITS header or Parquet schema metadata (bytes keys and values).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import from_table, to_table
        >>> columns, meta = to_table(Normal(torch.zeros(2), torch.ones(2)))
        >>> list(columns)
        ['loc', 'scale']
        >>> from_table(columns, meta)
        Normal(loc: torch.Size([2]), scale: torch.Size([2]))
    """
    meta = {_text(k).upper(): _text(v) for k, v in meta.items()}
    kind = meta["TRKIND"]
    if meta.get("TRVERS", _VERSION) != _VERSION:
        raise ValueError(f"table layout version {meta['TRVERS']!r}, expected {_VERSION!r}")
    info = json.loads(meta["TRMETA"])
    cells = {name: torch.Size(shape) for name, shape in info["columns"].items()}
    batch = _batch_from_rows(info["batch_shape"], len(columns[next(iter(cells))]))

    def column(name: str) -> Tensor:
        return _as_tensor(columns[name]).reshape(batch + cells[name])

    if kind == "params":
        leaves = [column(name) for name in cells]
        spec = _pytree.treespec_loads(json.dumps(info["tree"]))
        return _pytree.tree_unflatten(leaves, spec)
    if kind == "quantiles":
        values = torch.stack([column(name) for name in cells], dim=-1)
        return QuantileDistribution(info["levels"], values)
    if kind == "samples":
        draws = column("samples")
        return Empirical(draws, sample_dim=len(batch), event_dims=len(info["event_shape"]))
    if kind == "histogram":
        probs = column("probs")
        edges = column("edges") if "edges" in cells else info["edges"]
        return Histogram(edges, probs)
    if kind == "mixture":
        weights, means, scales = column("weights"), column("means"), column("scales")
        mix = Categorical(probs=weights, validate_args=False)
        return MixtureSameFamily(
            mix, Normal(means, scales, validate_args=False), validate_args=False
        )
    raise ValueError(f"unknown table kind {kind!r}")


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _batch_from_rows(stored: list[int], rows: int) -> torch.Size:
    """The stored batch shape with its first axis set by the row count."""
    if not stored:
        if rows != 1:
            raise ValueError(f"the metadata stores one distribution, but the table has {rows} rows")
        return torch.Size()
    inner = math.prod(stored[1:])
    if rows % inner:
        raise ValueError(
            f"{rows} rows do not fill a batch of shape [*, {', '.join(map(str, stored[1:]))}]"
        )
    return torch.Size([rows // inner, *stored[1:]])


def _as_tensor(value: Any) -> Tensor:
    """A tensor from a column: a tensor, an array (any byte order) or a list column."""
    if isinstance(value, Tensor):
        return value
    array = np.asarray(value)
    if array.dtype == object:  # a list column, as pandas or pyarrow give a cell of several values
        array = np.stack([np.asarray(cell) for cell in array])
    if not array.dtype.isnative:  # FITS stores big-endian
        array = array.astype(array.dtype.newbyteorder("="))
    return torch.from_numpy(np.array(array))


def _params(dist: Distribution, info: dict[str, Any]) -> dict[str, Tensor]:
    if type(dist) not in _pytree.SUPPORTED_NODES:
        raise TypeError(
            f"{type(dist).__name__} is not a registered pytree node; store it with "
            "kind='quantiles', 'samples' or 'histogram'"
        )
    pairs, spec = _pytree.tree_flatten_with_path(dist)
    try:
        info["tree"] = json.loads(_pytree.treespec_dumps(spec))
    except TypeError as error:  # the law holds more than tensors and numbers, such as a network
        raise TypeError(
            f"kind='params' cannot store this {type(dist).__name__}: {error}; use kind='samples', "
            "'quantiles' or 'histogram'"
        ) from None
    return {_pytree.keystr(path).lstrip("."): leaf for path, leaf in pairs}


def _mixture(dist: Distribution) -> dict[str, Tensor]:
    if type(dist) is Normal:
        loc, scale = dist.loc.unsqueeze(-1), dist.scale.unsqueeze(-1)
        return {"weights": torch.ones_like(loc), "means": loc, "scales": scale}
    if type(dist) is MixtureSameFamily and type(dist.component_distribution) is Normal:
        comp = dist.component_distribution
        k = comp.batch_shape[-1:]
        weights = cast(Tensor, dist.mixture_distribution.probs).expand(dist.batch_shape + k)
        return {"weights": weights, "means": comp.loc, "scales": comp.scale}
    raise ValueError(
        f"kind='mixture' stores Gaussian mixtures, not {type(dist).__name__}; use 'params', "
        "'quantiles', 'histogram' or 'samples'"
    )


def _registered(dist: Distribution) -> bool:
    return type(dist) in _pytree.SUPPORTED_NODES


def _rows(dist: Distribution) -> Distribution:
    """``dist`` with its batch flattened to one row axis (unchanged if unregistered)."""
    nb = len(dist.batch_shape)
    if nb == 1 or not _registered(dist):
        return dist
    rows = math.prod(dist.batch_shape)
    return _map_params(lambda t: t.reshape((rows,) + t.shape[nb:]), dist)


def _chunks(dist: Distribution, chunk_size: Optional[int]) -> list[Distribution]:
    if chunk_size is None or not dist.batch_shape or dist.batch_shape[0] <= chunk_size:
        return [dist]
    if not _registered(dist):
        raise TypeError(
            "chunk_size needs a distribution registered as a pytree node, not "
            f"{type(dist).__name__}"
        )
    n = dist.batch_shape[0]
    return [
        _map_params(lambda t, i=i: t[i : i + chunk_size], dist) for i in range(0, n, chunk_size)
    ]


def _univariate(dist: Distribution, kind: str) -> None:
    if dist.event_shape:
        raise ValueError(f"kind={kind!r} needs a scalar event; use 'params' or 'samples'")


def _cdf_or_raise(dist: Distribution, x: Tensor, kind: str) -> Tensor:
    try:
        return _cdf(dist, x)
    except NotImplementedError:
        raise NotImplementedError(
            f"kind={kind!r} needs the cdf of {type(dist).__name__}, which has none; "
            "use 'samples' or 'params'"
        ) from None


def _quantiles(
    dist: Distribution, levels: Any, chunk_size: Optional[int], info: dict[str, Any]
) -> dict[str, Tensor]:
    _univariate(dist, "quantiles")
    if levels is None:
        raise ValueError("kind='quantiles' needs levels=")
    ref = _reference_tensor(dist)
    lv = to_f64(levels).reshape(-1)
    if len(lv) < 2:
        raise ValueError("kind='quantiles' needs at least two levels")
    if not bool(((lv > 0) & (lv < 1)).all()) or not bool((lv.diff() > 0).all()):
        raise ValueError("levels must be strictly increasing inside (0, 1)")
    info["levels"] = lv.tolist()
    names = [f"q{float(v):g}" for v in lv.tolist()]
    if len(set(names)) != len(names):
        raise ValueError("levels must differ in their first six significant digits")
    q = lv.to(device=ref.device, dtype=ref.dtype)
    parts = [
        torch.stack([_quantile(c, v.expand(c.batch_shape)) for v in q], dim=-1)
        for c in _chunks(dist, chunk_size)
    ]
    values = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    return {name: values[..., i] for i, name in enumerate(names)}


def _samples(
    dist: Distribution, n_samples: Optional[int], chunk_size: Optional[int], info: dict[str, Any]
) -> dict[str, Tensor]:
    info["event_shape"] = list(dist.event_shape)
    nb = len(dist.batch_shape)
    if isinstance(dist, Empirical) and n_samples is None:
        return {"samples": dist.samples.movedim(0, nb)}
    if n_samples is None:
        raise ValueError("kind='samples' needs n_samples= unless dist is Empirical")
    parts = []
    for c in _chunks(dist, chunk_size):
        with torch.no_grad():
            parts.append(c.sample(torch.Size([n_samples])).movedim(0, nb))
    return {"samples": torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]}


def _histogram(
    dist: Distribution,
    batch: torch.Size,
    edges: Any,
    chunk_size: Optional[int],
    info: dict[str, Any],
) -> dict[str, Tensor]:
    """Bin masses of ``dist`` (its rows flattened) between shared or per-row edges
    (per row: ``[*batch, K + 1]`` for the original ``batch``)."""
    _univariate(dist, "histogram")
    if edges is None:
        raise ValueError("kind='histogram' needs edges=")
    ref = _reference_tensor(dist)
    e = torch.as_tensor(edges, device=ref.device, dtype=ref.dtype)
    if e.dim() < 1 or e.shape[-1] < 2 or not bool((e.diff(dim=-1) > 0).all()):
        raise ValueError("edges must hold at least two strictly increasing values per row")
    shared = e.dim() == 1
    if shared:
        info["edges"] = e.tolist()
        at = e.reshape((-1,) + (1,) * len(dist.batch_shape))  # [K + 1, 1, ...]
    else:
        try:
            e = torch.broadcast_to(e, batch + e.shape[-1:])
        except RuntimeError:
            raise ValueError(
                f"per-row edges of shape {tuple(e.shape)} do not broadcast to the batch "
                f"{tuple(batch)} plus the edges axis"
            ) from None
        e = e.reshape(dist.batch_shape + e.shape[-1:])  # rows flattened like ``dist``
    parts = []
    start = 0
    for c in _chunks(dist, chunk_size):
        n = c.batch_shape[0] if c.batch_shape else 1
        where = at if shared else e[start : start + n].movedim(-1, 0)
        cdf = _cdf_or_raise(c, where, "histogram").movedim(0, -1)
        parts.append(cdf.diff(dim=-1).clamp_min(0.0))
        start += n
    probs = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    if not bool((probs.sum(-1) > 0).all()):
        raise ValueError("some rows have no mass inside the edges")
    columns = {"probs": probs}
    if not shared:
        columns["edges"] = e
    return columns
