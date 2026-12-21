"""Shift-factored predictive transport: label-shift adaptation of predictive distributions.

The transport follows the protocol of the test-time adapters: ``fit`` on labelled source
rows, ``update`` on unlabelled target rows, then call it on any target rows::

    transport = ShiftFactoredPredictiveTransport().fit(model.distribution(x_s), y_s, x=x_s)
    transport.update(model.distribution(x_t), x=x_t)
    adapted = transport(model.distribution(x_t), x=x_t)

``fit`` lays a grid over the source label range and takes the source label prior as the
mean source predictive on it, the marginal that calibrated predictive posteriors
integrate to (Saerens, Latinne and Decaestecker 2002). ``update`` estimates the target
label prior by EM on the confident target rows and shrinks it toward the source prior.
A call reweights each row's predictive by the ratio of the two priors: a ``Normal``
predictive stays ``Normal`` (its mean and scale move by the change of its grid
moments), and any other predictive with a CDF or a density comes back as a
:class:`~torchregress.distributions.Histogram` on the grid. Optional steps align the
target inputs to the source (weighted subspace moment matching) and widen the
predictive with the representation shift.

The same map transports every row, so a conformal predictor fitted on transported
labelled target rows gives sets for transported test rows:
``cp = CQR(alpha=0.1).fit(transport(pred_cal, x=x_cal), y_cal)``, then
``interval(cp(transport(pred_test, x=x_test)))``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence, cast

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal

from torchregress._rows import _FIT, RowLog, mark, records_fit, row_keys
from torchregress.calibration.shift import RepresentationShiftInflator
from torchregress.distributions import Histogram, tree_map
from torchregress.distributions.intervals import _quantile
from torchregress.distributions.pytree import _reference_tensor
from torchregress.inference import PPIConfig, ppi_mean_ci, ppi_ols_ci, ppi_quantile_ci
from torchregress.test_time.label_shift import (
    LabelShiftEMConfig,
    apply_label_shift_correction,
    estimate_target_prior_em,
)
from torchregress.test_time.selection import (
    LocalConsistencyConfig,
    local_consistency_weights,
    select_high_confidence,
)
from torchregress.test_time.subspace import WeightedSubspaceMomentAligner

ArrayLike = np.ndarray | Tensor | Sequence[float]

# EM on the support grid stops once the mean target log-likelihood gains less
# than this per iteration (nats per row). The prior on hundreds of overlapping
# bins is an ill-posed deconvolution: the per-bin ``tol`` criterion is never
# met in ``max_iter`` steps (the convergence gate then skipped transport), and
# iterating further only fits sampling noise.
_PRIOR_EM_LOGLIK_TOL = 1.0e-4

# Warn when the raw EM target prior puts more than this mass on the support
# bins outside the source label range (the ``support_margin`` bins).
_PRIOR_OUTSIDE_SOURCE_RANGE_WARN = 0.2


def _floating(t: Tensor) -> Tensor:
    """Keep a floating dtype (float64 stays float64); cast integers to the default dtype."""
    return t if t.is_floating_point() else t.to(torch.get_default_dtype())


def _to_tensor(x: ArrayLike) -> Tensor:
    if torch.is_tensor(x):
        return x
    return torch.as_tensor(x)


def _to_numpy(x: ArrayLike) -> "np.ndarray":
    import numpy as np

    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _as_1d(x: ArrayLike) -> Tensor:
    return _to_tensor(x).reshape(-1)


def _as_2d(x: ArrayLike) -> Tensor:
    arr = _to_tensor(x)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def _support_grid_from_targets(
    targets: Tensor,
    *,
    n_support: int,
    support_margin: float,
) -> Tensor:
    values = _to_tensor(targets).double().reshape(-1)
    lo = values.min()
    hi = values.max()
    if not torch.isfinite(lo) or not torch.isfinite(hi):
        raise ValueError("source_targets must be finite")
    if hi <= lo:
        hi = lo + 1.0
    width = max(float(hi - lo), 1.0e-6)
    return torch.linspace(
        float(lo) - support_margin * width,
        float(hi) + support_margin * width,
        max(16, int(n_support)),
        dtype=torch.float64,
    )


def _support_edges(support: Tensor) -> Tensor:
    supp = _to_tensor(support).double().reshape(-1)
    if supp.numel() < 2:
        raise ValueError("support must contain at least two points")
    mids = 0.5 * (supp[:-1] + supp[1:])
    left = supp[0] - 0.5 * (supp[1] - supp[0])
    right = supp[-1] + 0.5 * (supp[-1] - supp[-2])
    return torch.cat([left.unsqueeze(0), mids, right.unsqueeze(0)])


def _uniform_dx(support: Tensor) -> float:
    supp = _to_tensor(support).double().reshape(-1)
    return float(max(float(supp.diff().mean()), 1.0e-8))


def _probability_moments(
    support: Tensor,
    probabilities: ArrayLike,
    eps: float,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Mean and std of discrete distributions; float64 unless ``dtype`` is given."""
    supp = _to_tensor(support).double().reshape(-1)
    probs = _to_tensor(probabilities).double()
    mean = probs @ supp
    second = probs @ (supp**2)
    var = (second - mean**2).clamp(eps, None)
    std = var.sqrt()
    if dtype is not None:
        return mean.to(dtype), std.to(dtype)
    return mean, std


def _scalar_base(dist: Any, who: str) -> tuple[Distribution, int]:
    """``dist`` without its ``Independent`` wrappers, and its number of rows.

    The transport takes one scalar target per row: batch shape ``[n]`` or ``[n, 1]``,
    or ``Independent`` over ``[n, 1]``.
    """
    if not isinstance(dist, Distribution):
        raise TypeError(
            f"{who} takes a predictive distribution, got {type(dist).__name__}; for point "
            "predictions pass one with their spread, e.g. Normal(point, residual_std)"
        )
    shape = tuple(dist.batch_shape) + tuple(dist.event_shape)
    if not shape or math.prod(shape[1:]) != 1:
        raise ValueError(
            f"{who} takes one scalar target per row (batch shape [n] or [n, 1]), got batch "
            f"shape {tuple(dist.batch_shape)} and event shape {tuple(dist.event_shape)}"
        )
    base = dist
    while isinstance(base, Independent):
        base = base.base_dist
    return base, shape[0]


def _rewrap(out: Distribution, like: Distribution) -> Distribution:
    """``out`` inside the ``Independent`` wrappers of ``like``."""
    if isinstance(like, Independent):
        return Independent(_rewrap(out, like.base_dist), like.reinterpreted_batch_ndims)
    return out


def _float_dtype(dist: Distribution) -> torch.dtype:
    """The floating dtype of a distribution's parameters (the default dtype if none)."""
    try:
        ref = _reference_tensor(dist)
    except Exception:  # a distribution that exposes no tensor
        return torch.get_default_dtype()
    return ref.dtype if ref.is_floating_point() else torch.get_default_dtype()


def _float64(dist: Distribution) -> Distribution:
    """``dist`` with float64 parameters, or ``dist`` itself when they cannot be cast."""
    try:
        return tree_map(lambda t: t.double() if t.is_floating_point() else t, dist)
    except Exception:  # a family that is not a pytree node (e.g. holds modules)
        return dist


def _grid_probabilities(dist: Distribution, support: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Mass of each row in the cells around ``support``, renormalised to the grid
    ``[n, K]``, and the mass that falls inside the grid ``[n]``, both float64.

    The cell masses are differences of the CDF at the cell edges. A family without a
    CDF (``StudentT``, flows) uses its density at the grid points instead.
    """
    base, n = _scalar_base(dist, "ShiftFactoredPredictiveTransport")
    base = _float64(base)
    dtype = _float_dtype(base)
    edges = _support_edges(support)
    batch = tuple(base.batch_shape)

    def on(points: Tensor) -> Tensor:
        values = points.to(dtype).reshape((-1,) + (1,) * len(batch))
        return values.expand((-1,) + batch)

    try:
        with torch.no_grad():
            cdf = base.cdf(on(edges)).reshape(edges.numel(), n).T.double()
        masses = cdf.diff(dim=-1).clamp_min(0.0)
        inside = (cdf[:, -1] - cdf[:, 0]).clamp(0.0, 1.0)
    except NotImplementedError:
        try:
            with torch.no_grad():
                log_p = base.log_prob(on(support)).reshape(support.numel(), n).T.double()
        except NotImplementedError as err:
            raise TypeError(
                f"ShiftFactoredPredictiveTransport needs the CDF or the density of "
                f"{type(base).__name__}, which has neither; for draws pass a Histogram of them"
            ) from err
        masses = log_p.exp().nan_to_num(0.0) * _uniform_dx(support)
        inside = masses.sum(dim=-1).clamp(0.0, 1.0)
    total = masses.sum(dim=-1, keepdim=True)
    degenerate = total.reshape(-1) < eps
    probs = masses / total.clamp_min(eps)
    if degenerate.any():
        probs[degenerate] = 1.0 / probs.shape[-1]
    return probs, inside


def _discrete_tv(p: ArrayLike, q: ArrayLike) -> float:
    return 0.5 * float(torch.abs(_to_tensor(p).double() - _to_tensor(q).double()).sum().item())


def _stabilize_target_prior(
    *,
    source_prior: ArrayLike,
    target_prior: ArrayLike,
    selected_probabilities: Tensor,
    converged: bool,
    config: "ShiftFactoredTransportConfig",
    evidence_scale: float = 1.0,
) -> tuple[Tensor, dict[str, float]]:
    src = _to_tensor(source_prior).double()
    tgt = _to_tensor(target_prior).double()
    probs = _to_tensor(selected_probabilities).double()
    n_classes = max(src.shape[0], 1)
    confidence_floor = 1.0 / float(n_classes)
    if probs.numel() == 0:
        mean_confidence = confidence_floor
    else:
        mean_confidence = float(probs.max(dim=1).values.mean().item())
    confidence_scale = (mean_confidence - confidence_floor) / max(
        1.0 - confidence_floor,
        config.eps,
    )
    confidence_scale = float(torch.clamp(torch.tensor(confidence_scale), 0.0, 1.0))
    converged_scale = 1.0
    if config.prior_transport_requires_convergence and not converged:
        converged_scale = 0.0
    elif not converged:
        converged_scale = 0.5
    ev = float(torch.clamp(torch.tensor(evidence_scale), 0.0, 1.0))
    shrink_weight = float(
        torch.clamp(
            torch.tensor(config.prior_transport_strength * confidence_scale * converged_scale * ev),
            0.0,
            1.0,
        )
    )
    shrunk = (1.0 - shrink_weight) * src + shrink_weight * tgt
    ratio = shrunk / src.clamp(config.eps, None)
    clip = max(float(config.prior_ratio_clip), 1.0)
    ratio = ratio.clamp(1.0 / clip, clip)
    stabilized = src * ratio
    stabilized = stabilized / stabilized.sum().clamp(config.eps, None)
    metadata: dict[str, float] = {
        "prior_mean_confidence": mean_confidence,
        "prior_confidence_scale": confidence_scale,
        "prior_shrink_weight": shrink_weight,
        "prior_transport_skipped": float(converged_scale == 0.0),
        "prior_evidence_scale": ev,
    }
    return stabilized, metadata


@dataclass(frozen=True)
class ShiftFactoredTransportConfig:
    n_support: int = 256
    support_margin: float = 0.05
    top_fraction: float = 0.5
    min_selection_count: int = 16
    local_consistency_k: int = 5
    prior_estimation_rows: int | None = None
    prior_transport_strength: float = 0.5
    prior_ratio_clip: float = 2.0
    prior_transport_requires_convergence: bool = True
    prior_transport_min_selected_fraction: float | None = None
    prior_transport_max_prior_tv: float | None = None
    random_state: int | None = 0
    enable_alignment: bool = True
    allow_input_alignment_rerun: bool = False
    enable_uncertainty_inflation: bool = True
    uncertainty_base_temperature: float = 1.0
    uncertainty_slope: float = 0.2
    uncertainty_max_temperature: float = 2.0
    uncertainty_clip_quantile: float | None = 0.05
    eps: float = 1.0e-8

    def __post_init__(self) -> None:
        if self.n_support < 16:
            raise ValueError("n_support must be at least 16")
        if self.support_margin < 0.0:
            raise ValueError("support_margin must be non-negative")
        if not 0.0 < self.top_fraction <= 1.0:
            raise ValueError("top_fraction must lie in (0, 1]")
        if self.min_selection_count < 1:
            raise ValueError("min_selection_count must be positive")
        if self.local_consistency_k < 1:
            raise ValueError("local_consistency_k must be positive")
        if self.prior_estimation_rows is not None and self.prior_estimation_rows < 1:
            raise ValueError("prior_estimation_rows must be positive when set")
        if not 0.0 <= self.prior_transport_strength <= 1.0:
            raise ValueError("prior_transport_strength must lie in [0, 1]")
        if self.prior_ratio_clip < 1.0:
            raise ValueError("prior_ratio_clip must be at least 1")
        if (
            self.prior_transport_min_selected_fraction is not None
            and self.prior_transport_min_selected_fraction < 0.0
        ):
            raise ValueError("prior_transport_min_selected_fraction must be non-negative")
        if (
            self.prior_transport_max_prior_tv is not None
            and not 0.0 <= self.prior_transport_max_prior_tv <= 1.0
        ):
            raise ValueError("prior_transport_max_prior_tv must lie in [0, 1]")
        if self.uncertainty_base_temperature <= 0.0:
            raise ValueError("uncertainty_base_temperature must be positive")
        if self.uncertainty_slope < 0.0:
            raise ValueError("uncertainty_slope must be non-negative")
        if self.uncertainty_max_temperature < self.uncertainty_base_temperature:
            raise ValueError(
                "uncertainty_max_temperature must be at least uncertainty_base_temperature"
            )
        if (
            self.uncertainty_clip_quantile is not None
            and not 0.0 <= self.uncertainty_clip_quantile < 0.5
        ):
            raise ValueError("uncertainty_clip_quantile must lie in [0, 0.5)")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")


@dataclass(frozen=True)
class ShiftFactoredTransportState:
    source_support: Tensor
    source_prior: np.ndarray
    source_targets: Tensor
    source_inputs: Tensor | None = None
    source_representations: Tensor | None = None
    last_target_prior: Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ShiftFactoredPredictiveTransport:
    r"""Label-shift transport of predictive distributions, with optional input alignment
    and shift-aware widening.

    Under label shift the law of the inputs given the label is shared and only the label
    marginal moves, from the source prior :math:`\pi` to a target prior :math:`q`, so
    the target predictive is :math:`p_t(y \mid x) \propto p_s(y \mid x)\,q(y)/\pi(y)`.
    The transport works on a grid over the source label range (see the module
    docstring for the workflow):

    * :meth:`fit` takes labelled source rows ``(dist, y)``: the grid, the source prior
      (the mean source predictive on the grid), and, given ``x=`` or
      ``representations=``, the subspace aligner and the shift widening.
    * :meth:`update` takes a batch of unlabelled target rows and estimates :math:`q`
      by EM on its most confident rows (Saerens et al. 2002), weighted by local
      consistency in feature space, then shrinks it toward :math:`\pi` by the EM
      confidence and convergence and clips the ratio :math:`q/\pi`. Each update
      replaces the previous estimate.
    * Calling the transport reweights each row by :math:`q/\pi`. A ``Normal``
      predictive stays ``Normal``: its mean and scale move by the change of its grid
      mean and standard deviation, scaled by its mass on the grid (rows off the grid
      pass through). Any other predictive with a CDF or a density becomes a
      :class:`~torchregress.distributions.Histogram` on the grid cells. Until an
      update :math:`q = \pi`: a ``Normal`` passes through (widened, if set up) and
      other families are only put on the grid.

    Predictions take one scalar target per row: batch shape ``[n]`` or ``[n, 1]``, or
    ``Independent`` over ``[n, 1]``. The labelled rows of :meth:`fit` are recorded for
    the calibration-row guard, so that a conformal step downstream refuses to reuse
    them; ``cv=`` on that step cannot refit a transport that has been updated.

    Args:
        config: Grid, selection, EM stabilisation, alignment and widening settings.

    Attributes:
        state_: The source grid and priors from :meth:`fit`, and the last target prior.
        diagnostics_: What the last :meth:`update` found: ``source_prior``,
            ``target_prior_raw`` (EM), ``target_prior`` (stabilised),
            ``transport_applied``, ``selected_rows``, ``estimate_converged``,
            ``estimate_iterations``, ``alignment_applied`` and the ``prior_*`` terms of
            the stabiliser.

    References
    ----------
    .. [1] Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs
       of a classifier to new a priori probabilities: a simple procedure. *Neural
       Computation*, 14(1), 21-41.

    Examples
    --------
    >>> import torch
    >>> from torch.distributions import Normal
    >>> from torchregress.experimental.transport import (
    ...     ShiftFactoredPredictiveTransport,
    ...     ShiftFactoredTransportConfig,
    ... )
    >>> _ = torch.manual_seed(0)
    >>> y_s, y_t = torch.randn(600), torch.randn(400) + 0.8  # the target labels move up
    >>> x_s = y_s + 0.5 * torch.randn(600)
    >>> x_t = y_t + 0.5 * torch.randn(400)
    >>> def model(x):  # E[y | x] and its spread under the source prior
    ...     return Normal(0.8 * x, torch.full_like(x, 0.45))
    >>> config = ShiftFactoredTransportConfig(enable_uncertainty_inflation=False)
    >>> transport = ShiftFactoredPredictiveTransport(config).fit(model(x_s), y_s)
    >>> adapted = transport.update(model(x_t))(model(x_t))
    >>> bool(adapted.mean.mean() > model(x_t).mean.mean())
    True
    """

    def __init__(self, config: ShiftFactoredTransportConfig | None = None) -> None:
        self.config = config or ShiftFactoredTransportConfig()
        self.state_: ShiftFactoredTransportState | None = None
        self.diagnostics_: dict[str, Any] = {}
        self._subspace_aligner: WeightedSubspaceMomentAligner | None = None
        self._shift_calibrator: RepresentationShiftInflator | None = None
        self._transport_applied = False
        self._log = RowLog()

    @property
    def _rows(self) -> tuple[Optional[Tensor], Optional[Tensor]]:
        return self._log.rows

    @records_fit
    def fit(
        self,
        dist: Distribution,
        y: Tensor | Sequence[float],
        *,
        x: Tensor | None = None,
        representations: Tensor | None = None,
        rows: Tensor | None = None,
    ) -> ShiftFactoredPredictiveTransport:
        """Fit on labelled source rows: predictive distributions ``dist`` and labels
        ``y`` (one per row). ``x`` (inputs) or ``representations`` (features, used
        instead of ``x`` when both are given) set up the subspace aligner and the
        shift widening. ``rows`` are optional integer row ids for the calibration-row
        guard."""
        cfg = self.config
        targets = _as_1d(y)
        support = _support_grid_from_targets(
            targets,
            n_support=cfg.n_support,
            support_margin=cfg.support_margin,
        )
        # Source prior on the support grid = mean source predictive probability,
        # the marginal the (calibrated) predictive posteriors integrate to. EM
        # reweights posteriors by q / pi, which is consistent only for this pi
        # (Saerens et al. 2002). The eps-clamped label histogram used before is
        # noisy on a fine grid and empty on the margins, where the predictive
        # still has mass: q / pi blew up there and EM collapsed onto empty bins
        # (prior TV ~1 with no shift).
        probabilities, _ = _grid_probabilities(dist, support, cfg.eps)
        if probabilities.shape[0] != targets.numel():
            raise ValueError(
                f"ShiftFactoredPredictiveTransport.fit: {probabilities.shape[0]} predictions "
                f"for {targets.numel()} labels (one label per row)"
            )
        source_prior = probabilities.mean(dim=0).clamp(cfg.eps, None)
        source_prior = source_prior / source_prior.sum()

        source_inputs_t = None if x is None else _as_2d(x)
        source_repr_t = None if representations is None else _as_2d(representations)
        source_features = source_repr_t if source_repr_t is not None else source_inputs_t

        self._subspace_aligner = None
        self._shift_calibrator = None
        if cfg.enable_alignment and source_features is not None:
            self._subspace_aligner = WeightedSubspaceMomentAligner(
                random_state=cfg.random_state,
            ).fit(cast(np.ndarray, source_features), cast(np.ndarray, targets))
        if cfg.enable_uncertainty_inflation and source_features is not None:
            self._shift_calibrator = RepresentationShiftInflator(
                base_temperature=cfg.uncertainty_base_temperature,
                slope=cfg.uncertainty_slope,
                max_temperature=cfg.uncertainty_max_temperature,
                random_state=cfg.random_state,
                clip_quantile=cfg.uncertainty_clip_quantile,
            ).fit(source_features)

        self.state_ = ShiftFactoredTransportState(
            source_support=support,
            source_prior=source_prior.numpy(),
            source_targets=targets,
            source_inputs=source_inputs_t,
            source_representations=source_repr_t,
            metadata={"n_support": int(support.numel())},
        )
        self.diagnostics_ = {}
        self._transport_applied = False
        self._log = RowLog()
        self._log.add(*row_keys(dist, targets, rows))
        return self

    def _fitted(self, who: str) -> ShiftFactoredTransportState:
        if self.state_ is None:
            raise RuntimeError(
                f"{who} needs a fitted transport: call fit(dist, y) on labelled source rows"
            )
        return self.state_

    def _predictions(
        self,
        dist: Distribution | None,
        x: Tensor | None,
        predictor: Callable[[Any], Distribution] | None,
        who: str,
    ) -> tuple[Distribution, bool]:
        """The target predictions: ``dist``, or ``predictor`` on the inputs (aligned to
        the source first when ``allow_input_alignment_rerun`` is set)."""
        state, cfg = self._fitted(who), self.config
        if (
            predictor is not None
            and self._subspace_aligner is not None
            and state.source_inputs is not None
            and x is not None
            and cfg.enable_alignment
            and cfg.allow_input_alignment_rerun
        ):
            aligned = self._subspace_aligner.transform(cast(np.ndarray, x))
            return predictor(aligned), True
        if dist is None and predictor is not None and x is not None:
            return predictor(x), False
        if dist is None:
            raise ValueError(f"{who} needs predictions, or a predictor and x to make them")
        return dist, False

    def update(
        self,
        dist: Distribution | None = None,
        *,
        x: Tensor | None = None,
        representations: Tensor | None = None,
        predictor: Callable[[Any], Distribution] | None = None,
    ) -> ShiftFactoredPredictiveTransport:
        """Estimate the target label prior from a batch of unlabelled target rows.

        ``dist`` holds their predictive distributions; or pass ``predictor`` (e.g.
        ``model.distribution``) and ``x``, and the transport makes them, on inputs
        aligned to the source when ``allow_input_alignment_rerun`` is set. ``x`` or
        ``representations`` also weight the EM rows by local consistency.
        """
        who = "ShiftFactoredPredictiveTransport.update"
        state, cfg = self._fitted(who), self.config
        target_inputs_t = None if x is None else _as_2d(x)
        target_repr_t = None if representations is None else _as_2d(representations)
        effective, alignment_applied = self._predictions(dist, target_inputs_t, predictor, who)
        probabilities, in_grid_mass = _grid_probabilities(effective, state.source_support, cfg.eps)

        target_features = target_repr_t if target_repr_t is not None else target_inputs_t
        sample_weights = None
        if target_features is not None and target_features.shape[0] == probabilities.shape[0]:
            sample_weights = local_consistency_weights(
                cast(np.ndarray, target_features),
                cast(np.ndarray, probabilities),
                config=LocalConsistencyConfig(
                    k=min(cfg.local_consistency_k, max(1, probabilities.shape[0] - 1)),
                    random_state=cfg.random_state,
                    eps=cfg.eps,
                ),
            )

        min_count = min(
            max(cfg.min_selection_count, probabilities.shape[1] * 2),
            probabilities.shape[0],
        )
        # Rank on the *unrenormalised* in-grid maximum bin probability.  After
        # renormalisation a predictive that is cut by the grid edge has an inflated
        # peak, so ranking on ``probabilities.max()`` favours truncated rows and
        # biases the EM prior estimate toward the edges on fine grids.
        confidence = np.asarray(_to_numpy(probabilities), dtype=float).max(axis=1)
        confidence = confidence * _to_numpy(in_grid_mass).astype(float)
        mask = torch.as_tensor(
            select_high_confidence(
                cast(np.ndarray, probabilities),
                top_fraction=cfg.top_fraction,
                min_count=min_count,
                scores=confidence,
            )
        )

        estimate = estimate_target_prior_em(
            cast(np.ndarray, probabilities[mask]),
            source_prior=state.source_prior,
            sample_weights=sample_weights[mask] if sample_weights is not None else None,
            sample_size=cfg.prior_estimation_rows,
            random_state=cfg.random_state,
            config=LabelShiftEMConfig(eps=cfg.eps, loglik_tol=_PRIOR_EM_LOGLIK_TOL),
        )
        selected_fraction = float(mask.float().mean().item()) if mask.numel() else 0.0
        prior_tv = _discrete_tv(estimate.source_prior, estimate.target_prior)
        evidence_scale = 1.0
        skip_reason: str | None = None
        if cfg.prior_transport_min_selected_fraction is not None:
            if selected_fraction + cfg.eps < float(cfg.prior_transport_min_selected_fraction):
                evidence_scale = 0.0
                skip_reason = "low_selection_fraction"
        if cfg.prior_transport_max_prior_tv is not None:
            if prior_tv > float(cfg.prior_transport_max_prior_tv):
                evidence_scale = 0.0
                skip_reason = "high_prior_tv"
        stabilized_prior, prior_meta = _stabilize_target_prior(
            source_prior=estimate.source_prior,
            target_prior=estimate.target_prior,
            selected_probabilities=probabilities[mask],
            converged=bool(estimate.converged),
            config=cfg,
            evidence_scale=evidence_scale,
        )
        # Label shift assumes supp p_t(y) <= supp p_s(y). Raw EM mass on the
        # ``support_margin`` bins past the source label range means the target
        # predictives sit beyond the source labels: the prior ratio there is
        # extrapolated from the source predictive tails, not estimated.
        support_values = state.source_support.double()
        src_targets = state.source_targets.double()
        outside_range = (support_values < src_targets.min()) | (support_values > src_targets.max())
        raw_prior = _to_tensor(estimate.target_prior).double().reshape(-1)
        outside_mass = float(raw_prior[outside_range].sum().item())
        if outside_mass > _PRIOR_OUTSIDE_SOURCE_RANGE_WARN:
            warnings.warn(
                f"ShiftFactoredPredictiveTransport: the EM target prior puts {outside_mass:.2f} "
                "of its mass on support bins outside the source label range, which hold no "
                "source labels. Either the target labels extend past the source label range "
                "(label shift assumes they do not) or the EM estimate is unreliable; the prior "
                "correction is extrapolated there, so check the transported predictive "
                "(diagnostics_ 'prior_mass_outside_source_range', 'target_prior_raw').",
                UserWarning,
                stacklevel=2,
            )
        prior_meta = {
            **prior_meta,
            "prior_selection_fraction": selected_fraction,
            "prior_source_target_tv": prior_tv,
            "prior_mass_outside_source_range": outside_mass,
        }
        if skip_reason is not None:
            prior_meta["prior_transport_skip_reason"] = skip_reason
        self._transport_applied = not torch.allclose(
            stabilized_prior.double(),
            _to_tensor(estimate.source_prior).double(),
            atol=max(cfg.eps * 10.0, 1.0e-6),
            rtol=0.0,
        )
        self.diagnostics_ = {
            "alignment_applied": alignment_applied,
            "transport_applied": self._transport_applied,
            "selected_rows": int(mask.sum().item()),
            "target_prior": stabilized_prior.tolist(),
            "target_prior_raw": _to_tensor(estimate.target_prior).tolist(),
            "source_prior": _to_tensor(estimate.source_prior).tolist(),
            "estimate_converged": bool(estimate.converged),
            "estimate_iterations": int(estimate.iterations),
            **prior_meta,
        }
        self.state_ = replace(
            state,
            last_target_prior=stabilized_prior,
            metadata={**state.metadata, "last_alignment_applied": alignment_applied},
        )
        try:  # its state no longer follows from its fit alone
            setattr(self, _FIT, None)
        except AttributeError:
            pass
        return self

    def __call__(
        self,
        dist: Distribution | None = None,
        *,
        x: Tensor | None = None,
        representations: Tensor | None = None,
        predictor: Callable[[Any], Distribution] | None = None,
    ) -> Distribution:
        """The transported predictive of target rows: ``dist``, or ``predictor`` on
        ``x`` as in :meth:`update`. ``x`` or ``representations`` drive the shift
        widening when it is set up. Returns a ``Normal`` for a ``Normal`` input, else a
        :class:`~torchregress.distributions.Histogram` on the grid, inside the same
        ``Independent`` wrappers as the input."""
        who = "ShiftFactoredPredictiveTransport"
        state, cfg = self._fitted(who), self.config
        target_inputs_t = None if x is None else _as_2d(x)
        target_repr_t = None if representations is None else _as_2d(representations)
        effective, _ = self._predictions(dist, target_inputs_t, predictor, who)
        base, _ = _scalar_base(effective, who)
        out_dtype = _float_dtype(base)
        support = state.source_support
        probabilities, in_grid = _grid_probabilities(effective, support, cfg.eps)
        target_prior = state.last_target_prior
        transported = _to_tensor(
            apply_label_shift_correction(
                cast(np.ndarray, probabilities),
                source_prior=state.source_prior,
                target_prior=cast(
                    np.ndarray, state.source_prior if target_prior is None else target_prior
                ),
                eps=cfg.eps,
            )
        ).double()
        target_features = target_repr_t if target_repr_t is not None else target_inputs_t
        widen = (
            self._shift_calibrator is not None
            and target_features is not None
            and cfg.enable_uncertainty_inflation
        )

        out: Distribution
        if isinstance(base, Normal):
            native_mean = base.mean.reshape(-1).double()
            native_std = base.stddev.reshape(-1).double().clamp(cfg.eps, None)
            if self._transport_applied:
                # Gaussian predictive: apply the prior correction as a moment change
                # (transported minus untransported grid moments) to the native
                # mean / std. Reading the moments of the transported grid directly
                # also applied the discretisation and the truncation at the grid
                # edge, so a near-identity prior change moved the predictive and a
                # target predictive past the source label range collapsed onto the
                # edge bin (std ~ grid step, NLL in the thousands). The prior ratio
                # is defined on the source support only: the change is weighted by
                # each row's in-grid predictive mass (rows off the grid pass through).
                m0, s0 = _probability_moments(support, probabilities, cfg.eps)
                m1, s1 = _probability_moments(support, transported, cfg.eps)
                in_grid = in_grid.clamp(0.0, 1.0)
                mean = native_mean + in_grid * (m1 - m0)
                std_ratio = 1.0 + in_grid * (s1 / s0.clamp(cfg.eps, None) - 1.0)
                std = (native_std * std_ratio).clamp(cfg.eps, None)
            else:
                mean, std = native_mean, native_std
            mean, std = mean.to(out_dtype), std.to(out_dtype)
            if widen:
                assert self._shift_calibrator is not None and target_features is not None
                std = _to_tensor(self._shift_calibrator.calibrate_std(std, target_features))
                std = std.to(out_dtype)
            shape = base.batch_shape
            out = Normal(mean.reshape(shape), std.reshape(shape), validate_args=False)
        else:
            if widen:
                assert self._shift_calibrator is not None and target_features is not None
                transported = _to_tensor(
                    self._shift_calibrator.calibrate_probabilities(transported, target_features)
                ).double()
            probs = transported.to(out_dtype).reshape(tuple(base.batch_shape) + (-1,))
            out = Histogram(_support_edges(support).to(out_dtype), probs, validate_args=False)
        return mark(_rewrap(out, effective), effective, self, x=x, representations=representations)

    def ppi_target_ci(
        self,
        estimand: str,
        labeled_targets: Tensor | Sequence[float],
        labeled_predictions: Distribution | Tensor | Sequence[float],
        unlabeled_predictions: Distribution | Tensor | Sequence[float],
        *,
        x_labeled: Tensor | None = None,
        x_unlabeled: Tensor | None = None,
        q: float | None = None,
        alpha: float = 0.1,
        n_boot: int = 2000,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Prediction-powered confidence interval for a target-domain estimand.

        ``estimand`` is ``"mean"``, ``"quantile"`` (level ``q``) or ``"ols"`` (with
        ``x_labeled`` and ``x_unlabeled``). Predictions are point predictions, or
        distributions summarised by their mean (their ``q`` quantile for
        ``"quantile"``), e.g. transported predictives.
        """
        y_l = _floating(_as_1d(labeled_targets))
        pred_l = _floating(_as_1d(self._ppi_vector(labeled_predictions, q=q)))
        pred_u = _floating(_as_1d(self._ppi_vector(unlabeled_predictions, q=q)))
        config = PPIConfig(alpha=alpha, n_boot=n_boot, seed=seed)
        if estimand == "mean":
            return ppi_mean_ci(y_l, pred_l, pred_u, config=config)
        if estimand == "quantile":
            if q is None:
                raise ValueError("q is required for quantile PPI")
            return ppi_quantile_ci(
                y_l,
                pred_l,
                pred_u,
                q=q,
                config=config,
            )
        if estimand == "ols":
            if x_labeled is None or x_unlabeled is None:
                raise ValueError("x_labeled and x_unlabeled are required for OLS PPI")
            return ppi_ols_ci(
                _floating(_as_2d(x_labeled)),
                y_l,
                _floating(_as_2d(x_unlabeled)),
                pred_l,
                pred_u,
                config=PPIConfig(alpha=alpha, n_boot=max(1000, n_boot // 2), seed=seed),
            )
        raise ValueError(f"Unsupported estimand: {estimand}")

    @staticmethod
    def _ppi_vector(
        predictions: Distribution | Tensor | Sequence[float],
        *,
        q: float | None,
    ) -> Tensor:
        """One summary per row: a distribution's mean (its ``q`` quantile when ``q`` is
        given), or point predictions as they are."""
        if isinstance(predictions, Distribution):
            base, _ = _scalar_base(predictions, "ppi_target_ci")
            with torch.no_grad():
                if q is None:
                    return base.mean.reshape(-1)
                return _quantile(base, float(q)).reshape(-1)
        return _as_1d(predictions)


__all__ = [
    "ShiftFactoredPredictiveTransport",
    "ShiftFactoredTransportConfig",
    "ShiftFactoredTransportState",
]
