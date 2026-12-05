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
:class:`~torchregress.latent.LatentNodes`, so its gradient is exact for the
nodes given: the Fisher identity makes it the E-step-weighted gradient of
(stochastic) EM, with no separate E step.

Unlabelled rows of a parent sample are ordinary rows with every observation
missing. They enter through ``int p(y|x) (1 - pi_s) dy`` and are seen exactly
once per pass over the parent sample, independent of how many rows are
labelled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from .measurement import MeasurementHead, OutlierMixtureMeasurement, _LocationScaleMeasurement
from .nodes import LatentNodes, focused_nodes, gaussian_log_prob
from .selection import SelectionHead

__all__ = ["LatentLabelNLL", "LatentPosterior"]


@dataclass(frozen=True)
class LatentPosterior:
    """Posterior of the latent label given all sources of a row.

    ``log_responsibility`` is ``[B, Q]`` over the nodes; ``mean`` and ``std``
    are ``[B, D]``; ``outlier_probability`` maps each outlier-mixture source to
    ``[B]`` posterior failure probabilities (``nan`` where the source has no
    label for the row).
    """

    log_responsibility: Tensor
    mean: Tensor
    std: Tensor
    outlier_probability: dict[str, Tensor]


def _as_2d(t: Tensor) -> Tensor:
    return t.unsqueeze(-1) if t.dim() == 1 else t


class LatentLabelNLL(nn.Module):
    """Negative log marginal likelihood of a latent label under measurement and selection heads.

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

    def _terms(
        self,
        nodes: LatentNodes,
        observations: Mapping[str, Tensor],
        noise_std: Mapping[str, Tensor] | None,
        in_parent: Mapping[str, Tensor] | None,
        context: Tensor | None,
        selection_context: Tensor | None,
    ) -> tuple[Tensor, dict[str, tuple[Tensor, Tensor, Tensor]]]:
        unknown = set(observations) - set(self.measurement)
        if unknown:
            raise ValueError(f"observations for unknown sources: {sorted(unknown)}")
        noise_std = noise_std or {}
        in_parent = in_parent or {}
        latent = nodes.values
        b = nodes.batch_size
        total = nodes.log_weights
        labelled_by: dict[str, Tensor] = {}
        components: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        for name, obs in observations.items():
            obs = _as_2d(obs).to(latent)
            if obs.shape[0] != b:
                raise ValueError(f"source {name!r}: batch size {obs.shape[0]} != {b}")
            mask = torch.isfinite(obs)
            labelled = mask.any(-1)
            labelled_by[name] = labelled
            head = cast(MeasurementHead, self.measurement[name])
            sigma = noise_std.get(name)
            sigma = None if sigma is None else _as_2d(sigma).to(latent)
            if isinstance(head, OutlierMixtureMeasurement):
                good, bad = head.components(
                    obs, latent, mask=mask, noise_std=sigma, context=context
                )
                lp = torch.logaddexp(good, bad)
                components[name] = (good, bad, labelled)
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
        observations: Mapping[str, Tensor],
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
        observations: Mapping[str, Tensor],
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
    def posterior_guess(
        self,
        mean: Tensor,
        std: Tensor,
        observations: Mapping[str, Tensor],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Gaussian guess ``(centre, scale)`` ``[B, D]`` of the latent posterior.

        Combines a Gaussian predictive with the Gaussian part of every
        location-scale head (outlier mixtures use their base head; other heads
        and selection are ignored) by precision weighting.
        """
        mean, std = _as_2d(mean), _as_2d(std).expand_as(_as_2d(mean))
        prec = std.square().reciprocal()
        num = prec * mean
        noise_std = noise_std or {}
        for name, obs in observations.items():
            head = self.measurement[name]
            if isinstance(head, OutlierMixtureMeasurement):
                head = head.base
            if not isinstance(head, _LocationScaleMeasurement):
                continue
            obs = _as_2d(obs).to(mean)
            mask = torch.isfinite(obs)
            loc = head.bias.expand_as(obs)
            if head.bias_net is not None:
                if context is None:
                    continue
                loc = loc + head.bias_net(context)
            slope = head.log_slope.exp()
            var = head.scatter.square().expand_as(obs)
            sigma = noise_std.get(name)
            if sigma is not None:
                var = var + _as_2d(sigma).to(mean).square()
            y_obs = (torch.nan_to_num(obs) - loc) / slope
            p_obs = torch.where(mask, slope.square() / var.clamp_min(1e-30), torch.zeros_like(var))
            idx = torch.as_tensor(head.observed_dims, device=mean.device)
            prec = prec.index_add(1, idx, p_obs)
            num = num.index_add(1, idx, p_obs * y_obs)
        return num / prec, prec.rsqrt()

    def adaptive_nodes(
        self,
        mean: Tensor,
        std: Tensor,
        observations: Mapping[str, Tensor],
        *,
        noise_std: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
        order: int = 16,
    ) -> LatentNodes:
        """Nodes for a Gaussian predictive that stay accurate when labels are very precise.

        A broad rule on ``N(mean, std)`` and a narrow rule on
        :meth:`posterior_guess`, glued by a partition of unity (see
        :func:`~torchregress.latent.focused_nodes`). For other predictives, call
        :func:`focused_nodes` with their log-density and a moment match.
        """
        centre, scale = self.posterior_guess(
            mean, std, observations, noise_std=noise_std, context=context
        )
        return focused_nodes(gaussian_log_prob(mean, std), (mean, std), (centre, scale), order)

    @torch.no_grad()
    def posterior(
        self,
        nodes: LatentNodes,
        observations: Mapping[str, Tensor],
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
            p_bad = torch.sigmoid(bad - good)  # [B, Q], P(outlier | y_q, data)
            prob = (log_r.exp() * p_bad).sum(1)
            outliers[name] = torch.where(labelled, prob, torch.full_like(prob, float("nan")))
        return LatentPosterior(log_r, mean, var.sqrt(), outliers)
