"""Leave-one-source-out evaluation.

A model trained on several label sources is scored on a source it never saw.
This is the honest test of a latent-label model: a source-specific bias or
selection absorbed by the predictive shows up as a shift or a coverage gap on
the held-out source, which a random split of pooled labels hides.

The held-out source has its own measurement process, so scores compare the
predictive (convolved with that source's reported errors) to its labels;
report its bias separately rather than as model error when the source is not
an anchor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

__all__ = ["source_holdout_scores", "leave_one_source_out", "LeaveOneSourceOutResult"]

_NMAD = 1.4826


def source_holdout_scores(
    pred_mean: Tensor,
    pred_std: Tensor,
    observed: Tensor,
    noise_std: Tensor | None = None,
    *,
    outlier_z: float = 5.0,
) -> dict[str, float]:
    """Scores of a Gaussian predictive against one source's labels.

    Inputs are ``[N]`` or ``[N, D]``; ``nan`` labels are skipped. With
    ``s**2 = pred_std**2 + noise_std**2`` and ``z = (observed - pred_mean) / s``:

    * ``bias``: median of ``observed - pred_mean``;
    * ``nmad``: ``1.4826 * median |delta - median delta|``;
    * ``outlier_fraction``: fraction with ``|z| > outlier_z``;
    * ``nll``: mean Gaussian negative log-likelihood (outliers included);
    * ``coverage_68`` / ``coverage_95``: fraction with ``|z| < 1`` / ``< 1.96``;
    * ``z_std``: robust scale of ``z`` (``1`` when errors are calibrated);
    * ``n``: number of labels scored.
    """

    def _like(t: Tensor) -> Tensor:
        # [N] against [N, D] labels means one value per row, shared across D.
        t = t.double()
        if observed.dim() == 2 and t.dim() == 1 and t.shape[0] == observed.shape[0]:
            t = t.unsqueeze(-1)
        return t.expand_as(observed).reshape(-1)

    obs = observed.reshape(-1).double()
    mean = _like(pred_mean)
    var = _like(pred_std).square()
    if noise_std is not None:
        var = var + _like(noise_std).square()
    keep = torch.isfinite(obs)
    if not bool(keep.any()):
        return {
            k: math.nan
            for k in (
                "bias",
                "nmad",
                "outlier_fraction",
                "nll",
                "coverage_68",
                "coverage_95",
                "z_std",
            )
        } | {"n": 0.0}
    obs, mean, var = obs[keep], mean[keep], var[keep].clamp_min(1e-30)
    delta = obs - mean
    z = delta / var.sqrt()
    med = delta.median()
    zmed = z.median()
    return {
        "bias": float(med),
        "nmad": float(_NMAD * (delta - med).abs().median()),
        "outlier_fraction": float((z.abs() > outlier_z).double().mean()),
        "nll": float((0.5 * z.square() + 0.5 * var.log() + 0.5 * math.log(2 * math.pi)).mean()),
        "coverage_68": float((z.abs() < 1.0).double().mean()),
        "coverage_95": float((z.abs() < 1.959964).double().mean()),
        "z_std": float(_NMAD * (z - zmed).abs().median()),
        "n": float(keep.sum()),
    }


@dataclass(frozen=True)
class LeaveOneSourceOutResult:
    """Scores per held-out source, and their unweighted mean over sources."""

    per_source: dict[str, dict[str, float]]
    mean: dict[str, float] = field(default_factory=dict)

    def table(self) -> list[dict[str, Any]]:
        """Rows ``{"source": name, **scores}`` for printing or a DataFrame."""
        return [{"source": name, **scores} for name, scores in self.per_source.items()]


def leave_one_source_out(
    sources: Sequence[str],
    fit: Callable[[str], Any],
    score: Callable[[Any, str], Mapping[str, float]],
) -> LeaveOneSourceOutResult:
    """Refit once per source with that source held out, and score on it.

    Args:
        sources: Names of the sources to hold out in turn. An anchor source can
            be held out too, but then the remaining sources must still contain
            an anchor (otherwise the refit is not identified).
        fit: ``fit(held_out) -> model`` trains on every source except ``held_out``
            (drop its labels and, if it had a selection head, its selection term).
        score: ``score(model, held_out) -> {metric: value}``, typically via
            :func:`source_holdout_scores` on rows labelled by ``held_out``.
    """
    per_source: dict[str, dict[str, float]] = {}
    for name in sources:
        model = fit(name)
        per_source[name] = {k: float(v) for k, v in score(model, name).items()}
    keys = sorted({k for s in per_source.values() for k in s})
    mean = {}
    for k in keys:
        vals = [s[k] for s in per_source.values() if k in s and math.isfinite(s[k])]
        mean[k] = sum(vals) / len(vals) if vals else math.nan
    return LeaveOneSourceOutResult(per_source, mean)
