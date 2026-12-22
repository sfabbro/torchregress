r"""Marginal likelihood of a latent true label seen through noisy, selected sources.

For row ``i`` with predictive ``p(y | x_i)``, label sources ``s`` with
measurement heads ``p_s(y_obs | y)``, and selection heads ``pi_s(x, y)`` for
the sources whose parent sample contains the row,

.. math::

    \log L_i = \log \int p(y \mid x_i)
        \prod_{s \in \mathcal P_i} \pi_s^{r_{is}} (1 - \pi_s)^{1 - r_{is}}
        \prod_{s: r_{is} = 1} p_s(\tilde y_{is} \mid y)\, dy ,

with ``r_is = 1`` when source ``s`` labelled the row and ``P_i`` the sources
whose parent sample contains it. The integral is a weighted sum over
:class:`~torchregress.experimental.latent.LatentNodes`, so its gradient is exact for the
nodes given: the Fisher identity makes it the E-step-weighted gradient of
(stochastic) EM, with no separate E step.

Unlabelled rows of a parent sample are ordinary rows with every observation
missing. They enter through ``int p(y|x) (1 - pi_s) dy`` and are seen exactly
once per pass over the parent sample, independent of how many rows are
labelled.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn

from .measurement import MeasurementHead, OutlierMixtureMeasurement, _LocationScaleMeasurement
from .nodes import LatentNodes, concat_nodes, focused_nodes, gaussian_log_prob
from .reports import ReportedDistribution, ReportedMeasurement
from .selection import SelectionHead

__all__ = ["LatentLabelNLL", "LatentPosterior"]


@dataclass(frozen=True)
class LatentPosterior:
    """Posterior of the latent label given all sources of a row.

    ``log_responsibility`` is ``[B, Q]`` over the nodes; ``mean`` and ``std``
    are ``[B, D]``; ``outlier_probability`` maps each outlier-mixture source to
    ``[B]`` posterior failure probabilities (``nan`` where the source has no
    label for the row); ``nodes`` are the latent nodes reweighted to the
    posterior (for :func:`~torchregress.experimental.latent.node_moments`).
    """

    log_responsibility: Tensor
    mean: Tensor
    std: Tensor
    outlier_probability: dict[str, Tensor]
    nodes: LatentNodes


class _Part(NamedTuple):
    """Gaussian part of one source in latent units (see ``_gaussian_parts``)."""

    name: str
    dims: list[int]
    prec: Tensor
    value: Tensor
    pieces: list[tuple[int, Tensor, Tensor]]  # (piece id, precision, value) of a split report
    assignment: Tensor | None  # [B, K] piece of each report component


def _as_2d(t: Tensor) -> Tensor:
    return t.unsqueeze(-1) if t.dim() == 1 else t


class LatentLabelNLL(nn.Module):
    r"""Negative log marginal likelihood of a latent label under measurement and selection heads.

    Source :math:`s` reports the label :math:`y` of row :math:`i` as :math:`\tilde y_{is}` with
    density :math:`p_s(\tilde y_{is} \mid y)`, and labels a row with probability
    :math:`\pi_s(x_i, y)`. With :math:`r_{is} = 1` for the rows that it labelled,

    .. math::

        \ell_i = -\log \int p(y \mid x_i)
            \prod_s \pi_s(x_i, y)^{r_{is}} \{1 - \pi_s(x_i, y)\}^{1 - r_{is}}
            \prod_{s:\, r_{is} = 1} p_s(\tilde y_{is} \mid y)\, dy ,

    a sum over the nodes of :math:`p(y \mid x_i)`. If every source had a free offset, the
    likelihood could not tell :math:`y` from :math:`y + c`: one source must be the anchor,
    without a free bias or slope.

    Args:
        measurement: One :class:`MeasurementHead` per label source.
        selection: Optional :class:`SelectionHead` per source. A source with a
            selection head models *why* rows were labelled; one without is
            treated as ignorable selection.
        require_anchor: Refuse a configuration where every measurement head has
            a free bias or slope (the latent scale would be unidentified).
        reduction: ``"mean"`` (weighted mean over rows), ``"sum"`` or ``"none"``.

    Call with ``nodes`` (:class:`LatentNodes` of ``p(y | x)``) and
    ``observations`` mapping source names to ``[B]`` or ``[B, K]`` tensors with
    ``nan`` where the source gave no label.
    """

    def __init__(
        self,
        measurement: Mapping[str, MeasurementHead],
        selection: Mapping[str, SelectionHead] | None = None,
        *,
        require_anchor: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not measurement:
            raise ValueError("at least one measurement head is required")
        selection = dict(selection or {})
        unknown = set(selection) - set(measurement)
        if unknown:
            raise ValueError(f"selection heads without a measurement head: {sorted(unknown)}")
        if require_anchor and not any(h.is_anchored for h in measurement.values()):
            raise ValueError(
                "no anchored source: every measurement head has a free bias or slope, so the "
                "latent label is defined only up to a shift. Fix one source (learn_bias=False, "
                "learn_slope=False) or pass require_anchor=False."
            )
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.measurement = nn.ModuleDict(dict(measurement))
        self.selection = nn.ModuleDict(selection)
        self.reduction = reduction

    def _prepare(
        self,
        observations: Mapping[str, Tensor | ReportedDistribution],
        noise_std: Mapping[str, Tensor] | None,
        in_parent: Mapping[str, Tensor] | None,
        batch: int,
        like: Tensor,
    ) -> dict[str, tuple[Tensor | ReportedDistribution, Tensor, Tensor | None]]:
        """Validate inputs once; return ``{source: (observation, mask, noise | None)}``."""
        for label, keys in (
            ("observations", observations),
            ("noise_std", noise_std or {}),
            ("in_parent", in_parent or {}),
        ):
            unknown = set(keys) - set(self.measurement)
            if unknown:
                raise ValueError(f"{label} for unknown sources: {sorted(unknown)}")
        noise_std = noise_std or {}
        bad_noise: list[str] = []
        flags: list[Tensor] = []
        out: dict[str, tuple[Tensor | ReportedDistribution, Tensor, Tensor | None]] = {}
        for name, obs in observations.items():
            if isinstance(obs, ReportedDistribution):
                obs = obs.to(dtype=like.dtype, device=like.device)
                mask = obs.observed.unsqueeze(-1)
                if obs.weights.shape[0] != batch:
                    raise ValueError(
                        f"source {name!r}: batch size {obs.weights.shape[0]} != {batch}"
                    )
                if name in noise_std:
                    raise ValueError(
                        f"source {name!r} reports distributions; pass no noise_std for it"
                    )
                out[name] = (obs, mask, None)
                continue
            obs = _as_2d(obs).to(like)
            if obs.shape[0] != batch:
                raise ValueError(f"source {name!r}: batch size {obs.shape[0]} != {batch}")
            mask = torch.isfinite(obs)
            sigma = noise_std.get(name)
            if sigma is not None:
                sigma = _as_2d(sigma).to(like).expand_as(obs)
                flags.append((mask & ~(torch.isfinite(sigma) & (sigma > 0))).any())
                bad_noise.append(name)
                sigma = torch.where(mask, sigma, torch.ones_like(sigma))
            out[name] = (obs, mask, sigma)
        if flags:
            bad = torch.stack(flags).tolist()  # one host synchronisation per batch
            offenders = [n for n, f in zip(bad_noise, bad) if f]
            if offenders:
                raise ValueError(
                    f"noise_std must be finite and > 0 where labels are observed: {offenders}"
                )
        return out

    def _terms(
        self,
        nodes: LatentNodes,
        observations: Mapping[str, Tensor | ReportedDistribution],
        noise_std: Mapping[str, Tensor] | None,
        in_parent: Mapping[str, Tensor] | None,
        context: Tensor | None,
        selection_context: Tensor | None,
    ) -> tuple[Tensor, dict[str, tuple[Tensor, Tensor, Tensor]]]:
        latent = nodes.values
        b = nodes.batch_size
        prepared = self._prepare(observations, noise_std, in_parent, b, latent)
        in_parent = in_parent or {}
        total = nodes.log_weights
        labelled_by: dict[str, Tensor] = {}
        components: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        for name, (obs, mask, sigma) in prepared.items():
            labelled = mask.any(-1)
            labelled_by[name] = labelled
            head = cast(MeasurementHead, self.measurement[name])
            if isinstance(head, OutlierMixtureMeasurement):
                good, bad = head.components(
                    obs, latent, mask=mask, noise_std=sigma, context=context
                )
                if nodes.branches is not None and name in nodes.branch_sources:
                    failed = nodes.branches[..., nodes.branch_sources.index(name)]
                    lp = torch.where(failed, bad, good)
                    # a failure pattern of a source that gave no label would double count
                    total = total.masked_fill(failed & ~labelled.unsqueeze(1), -math.inf)
                else:
                    lp = torch.logaddexp(good, bad)
                components[name] = (good, bad, labelled)
            elif nodes.pieces is not None and name in nodes.pieces:
                node_piece, comp_piece = nodes.pieces[name]
                keep = comp_piece.unsqueeze(1) == node_piece.unsqueeze(-1)  # [B, Q, K]
                lp = cast(ReportedMeasurement, head).log_prob(
                    obs, latent, mask=mask, context=context, component_mask=keep
                )
                # pieces of a report that a row does not have would double count
                total = total.masked_fill((node_piece > 0) & ~labelled.unsqueeze(1), -math.inf)
            else:
                lp = head.log_prob(obs, latent, mask=mask, noise_std=sigma, context=context)
            total = total + torch.where(labelled.unsqueeze(1), lp, torch.zeros_like(lp))
        for name, sel_head in self.selection.items():
            assert isinstance(sel_head, SelectionHead)
            if name not in labelled_by:
                raise ValueError(f"source {name!r} has a selection head but no observation column")
            labelled = labelled_by[name]
            parent = in_parent.get(name)
            parent = torch.ones_like(labelled) if parent is None else parent.to(torch.bool)
            if bool((labelled & ~parent).any()):
                raise ValueError(f"source {name!r}: labelled rows must belong to its parent sample")
            log_pi, log_not = sel_head.log_probs(latent, selection_context)
            sel = torch.where(labelled.unsqueeze(1), log_pi, log_not)
            total = total + torch.where(parent.unsqueeze(1), sel, torch.zeros_like(sel))
        return total, components

    def log_marginal(
        self,
        nodes: LatentNodes,
        observations: Mapping[str, Tensor | ReportedDistribution],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        in_parent: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
        selection_context: Tensor | None = None,
    ) -> Tensor:
        """Per-row ``log L_i`` of shape ``[B]``."""
        total, _ = self._terms(
            nodes, observations, noise_std, in_parent, context, selection_context
        )
        return torch.logsumexp(total, dim=1)

    def forward(
        self,
        nodes: LatentNodes,
        observations: Mapping[str, Tensor | ReportedDistribution],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        in_parent: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
        selection_context: Tensor | None = None,
        weight: Tensor | None = None,
    ) -> Tensor:
        nll = -self.log_marginal(
            nodes,
            observations,
            noise_std=noise_std,
            in_parent=in_parent,
            context=context,
            selection_context=selection_context,
        )
        if weight is not None:
            nll = nll * weight
        if self.reduction == "none":
            return nll
        if self.reduction == "sum":
            return nll.sum()
        return nll.sum() / (weight.sum() if weight is not None else nll.numel())

    @torch.no_grad()
    def _gaussian_parts(
        self,
        observations: Mapping[str, Tensor | ReportedDistribution],
        noise_std: Mapping[str, Tensor] | None,
        context: Tensor | None,
        like: Tensor,
        report_components: int,
    ) -> list[_Part]:
        """Gaussian part of each location-scale source, in latent units.

        A :class:`ReportedMeasurement` source (not wrapped in an outlier
        mixture) is also split into unimodal pieces (``report_components``
        heaviest modes and the rest), each with its own Gaussian part.
        """
        prepared = self._prepare(observations, noise_std, None, like.shape[0], like)
        parts = []
        for name, (obs, mask, sigma) in prepared.items():
            head = self.measurement[name]
            wrapped = isinstance(head, OutlierMixtureMeasurement)
            if wrapped:
                head = head.base
            if not isinstance(head, _LocationScaleMeasurement):
                continue
            loc = head.bias.to(like)
            if head.bias_net is not None:
                if context is None:
                    continue
                loc = loc + head.bias_net(context)
            slope = head.log_slope.exp().to(like)

            def latent_part(value, var, mask=mask, loc=loc, slope=slope):
                prec = torch.where(
                    mask, slope.square() / var.clamp_min(1e-30), torch.zeros_like(var)
                )
                return prec, (value - loc) / slope

            pieces: list[tuple[int, Tensor, Tensor]] = []
            assignment = None
            if isinstance(head, ReportedMeasurement):
                assert isinstance(obs, ReportedDistribution)
                value, var = head.gaussian_summary(obs)
                if not wrapped and report_components > 0:
                    assignment, moments = head.pieces(obs, report_components)
                    if len(moments) > 1:
                        pieces = [(j, *latent_part(m_j, v_j)) for j, (m_j, v_j) in moments]
                    else:
                        assignment = None
            else:
                assert isinstance(obs, Tensor)
                value = torch.nan_to_num(obs)
                var = head.scatter.square().to(like).expand_as(value)
                if sigma is not None:
                    var = var + sigma.square()
            prec, val = latent_part(value, var)
            parts.append(_Part(name, head.observed_dims, prec, val, pieces, assignment))
        return parts

    @staticmethod
    def _combine(mean: Tensor, std: Tensor, parts) -> tuple[Tensor, Tensor]:
        prec = std.square().reciprocal()
        num = prec * mean
        for dims, p, v in parts:
            idx = torch.as_tensor(dims, device=mean.device)
            prec = prec.index_add(1, idx, p)
            num = num.index_add(1, idx, p * torch.where(p > 0, v, torch.zeros_like(v)))
        return num / prec, prec.rsqrt()

    @torch.no_grad()
    def posterior_guess(
        self,
        mean: Tensor,
        std: Tensor,
        observations: Mapping[str, Tensor | ReportedDistribution],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Gaussian guess ``(centre, scale)`` ``[B, D]`` of the latent posterior.

        Combines a Gaussian predictive with the Gaussian part of every
        location-scale head (outlier mixtures use their base head; reported
        distributions are moment-matched; other heads and selection are
        ignored) by precision weighting.
        """
        mean, std = _as_2d(mean), _as_2d(std).expand_as(_as_2d(mean))
        parts = self._gaussian_parts(observations, noise_std, context, mean, 0)
        return self._combine(mean, std, [(p.dims, p.prec, p.value) for p in parts])

    @torch.no_grad()
    def foci(
        self,
        mean: Tensor,
        std: Tensor,
        observations: Mapping[str, Tensor | ReportedDistribution],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
        failed: tuple[str, ...] = (),
        report_components: int = 2,
    ) -> list[tuple[Tensor, Tensor]]:
        """Gaussian guesses of the posterior when the sources in ``failed`` are outliers.

        One guess per combination of report pieces (see
        :meth:`ReportedMeasurement.pieces`); a single guess, the precision-weighted
        combination of every other source with the predictive
        (:meth:`posterior_guess`), when no report is split.
        """
        mean, std = _as_2d(mean), _as_2d(std).expand_as(_as_2d(mean))
        parts = self._gaussian_parts(observations, noise_std, context, mean, report_components)
        return [focus for _, focus in self._foci_from_parts(mean, std, parts, failed)]

    @classmethod
    def _foci_from_parts(
        cls, mean: Tensor, std: Tensor, parts: list[_Part], failed: tuple[str, ...]
    ) -> list[tuple[dict[str, int], tuple[Tensor, Tensor]]]:
        """``(pieces, focus)`` for every combination of report pieces."""
        parts = [p for p in parts if p.name not in failed]
        split = [p for p in parts if p.pieces]
        out = []
        for combo in itertools.product(*[p.pieces for p in split]):
            chosen = {p.name: piece for p, piece in zip(split, combo)}
            terms = []
            for p in parts:
                if p.name in chosen:
                    _, prec, value = chosen[p.name]
                    terms.append((p.dims, prec, value))
                else:
                    terms.append((p.dims, p.prec, p.value))
            ids = {name: piece[0] for name, piece in chosen.items()}
            out.append((ids, cls._combine(mean, std, terms)))
        return out

    def adaptive_nodes(
        self,
        mean: Tensor,
        std: Tensor,
        observations: Mapping[str, Tensor | ReportedDistribution],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
        order: int = 16,
        report_components: int = 2,
        max_branch_sources: int = 4,
    ) -> LatentNodes:
        """Nodes for a Gaussian predictive that stay accurate when labels are very precise.

        The integral is split by failure pattern of the outlier-mixture
        sources (up to ``max_branch_sources`` of them, ``2**S`` patterns), so
        each piece contains only sharp measurement factors and smooth
        selection terms. Each piece gets a broad rule on ``N(mean, std)`` and
        narrow rules on :meth:`foci`, glued by a partition of unity (see
        :func:`~torchregress.experimental.latent.focused_nodes`). For other predictives,
        call :func:`focused_nodes` with their log-density and a moment match.
        """
        outlier_sources = tuple(
            name
            for name in observations
            if isinstance(self.measurement[name], OutlierMixtureMeasurement)
        )
        if len(outlier_sources) > max_branch_sources:
            outlier_sources = ()
        log_prob = gaussian_log_prob(mean, std)
        m2, s2 = _as_2d(mean), _as_2d(std).expand_as(_as_2d(mean))
        gauss = self._gaussian_parts(observations, noise_std, context, m2, report_components)
        assignments = {p.name: p.assignment for p in gauss if p.assignment is not None}
        parts, patterns, pieces = [], [], []
        for pattern in itertools.product((False, True), repeat=len(outlier_sources)):
            failed = tuple(n for n, f in zip(outlier_sources, pattern) if f)
            for ids, focus in self._foci_from_parts(m2, s2, gauss, failed):
                parts.append(focused_nodes(log_prob, (mean, std), focus, order))
                patterns.append(torch.tensor(pattern, dtype=torch.bool))
                pieces.append(ids)
        if len(parts) == 1:
            return parts[0]
        return concat_nodes(
            parts,
            patterns if outlier_sources else None,
            outlier_sources,
            pieces if assignments else None,
            assignments,
        )

    @torch.no_grad()
    def posterior(
        self,
        nodes: LatentNodes,
        observations: Mapping[str, Tensor | ReportedDistribution],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        in_parent: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
        selection_context: Tensor | None = None,
    ) -> LatentPosterior:
        """Posterior over the latent label: denoised labels, E-step weights, outlier flags."""
        total, components = self._terms(
            nodes, observations, noise_std, in_parent, context, selection_context
        )
        log_r = torch.log_softmax(total, dim=1)
        r = log_r.exp().unsqueeze(-1)
        mean = (r * nodes.values).sum(1)
        var = (r * (nodes.values - mean.unsqueeze(1)).square()).sum(1)
        outliers: dict[str, Tensor] = {}
        for name, (good, bad, labelled) in components.items():
            if nodes.branches is not None and name in nodes.branch_sources:
                p_bad = nodes.branches[..., nodes.branch_sources.index(name)].to(log_r.dtype)
            else:
                p_bad = torch.sigmoid(bad - good)  # [B, Q], P(outlier | y_q, data)
            prob = (log_r.exp() * p_bad).sum(1)
            outliers[name] = torch.where(labelled, prob, torch.full_like(prob, float("nan")))
        return LatentPosterior(log_r, mean, var.sqrt(), outliers, LatentNodes(nodes.values, log_r))
