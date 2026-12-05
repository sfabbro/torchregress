"""Latent-label regression: noisy, biased and selected label sources around one true label.

The true label ``y`` is latent. A predictive ``p(y | x)`` (any torchregress
distributional head, handed over as :class:`LatentNodes`) is trained through
the marginal likelihood of what each source reported and of which rows each
source chose to label:

* :class:`LatentLabelNLL` -- the marginal likelihood, its posterior (denoised
  labels, E-step weights, outlier flags);
* measurement heads -- :class:`GaussianMeasurement`, :class:`StudentTMeasurement`,
  :class:`OutlierMixtureMeasurement`, :class:`ForwardModelMeasurement`;
* selection heads -- :class:`ConstantSelection`, :class:`LogisticSelection`,
  :class:`KnownSelection`;
* :class:`OrthogonalResidualForward` -- a cheap differentiable forward model with
  a learned residual orthogonal to its Jacobian;
* :func:`leave_one_source_out` and :func:`source_holdout_scores`.

This is a research-track API (added for 0.4); see the docs page for what is
and is not identified.
"""

from .evaluation import LeaveOneSourceOutResult, leave_one_source_out, source_holdout_scores
from .likelihood import LatentLabelNLL, LatentPosterior
from .measurement import (
    ForwardModelMeasurement,
    GaussianMeasurement,
    MeasurementHead,
    OutlierMixtureMeasurement,
    StudentTMeasurement,
)
from .nodes import (
    LatentNodes,
    focused_nodes,
    gaussian_log_prob,
    gaussian_nodes,
    grid_nodes,
    mixture_nodes,
    sample_nodes,
)
from .physics import ForwardComponents, OrthogonalResidualForward, jacobian_rows
from .selection import ConstantSelection, KnownSelection, LogisticSelection, SelectionHead

__all__ = [
    "LatentLabelNLL",
    "LatentPosterior",
    "LatentNodes",
    "gaussian_nodes",
    "mixture_nodes",
    "grid_nodes",
    "sample_nodes",
    "focused_nodes",
    "gaussian_log_prob",
    "MeasurementHead",
    "GaussianMeasurement",
    "StudentTMeasurement",
    "OutlierMixtureMeasurement",
    "ForwardModelMeasurement",
    "SelectionHead",
    "ConstantSelection",
    "LogisticSelection",
    "KnownSelection",
    "OrthogonalResidualForward",
    "ForwardComponents",
    "jacobian_rows",
    "source_holdout_scores",
    "leave_one_source_out",
    "LeaveOneSourceOutResult",
]
