"""Latent-label regression: noisy, biased and selected label sources around one true label.

The true label ``y`` is latent. A predictive ``p(y | x)`` (any torchregress
distributional head, handed over as :class:`LatentNodes`) is trained through
the marginal likelihood of what each source reported and of which rows each
source chose to label:

* :class:`LatentLabelNLL` -- the marginal likelihood, its posterior (denoised
  labels, E-step weights, outlier flags);
* measurement heads -- :class:`GaussianMeasurement`, :class:`StudentTMeasurement`,
  :class:`OutlierMixtureMeasurement`, :class:`ForwardModelMeasurement`, and
  :class:`ReportedMeasurement` for sources that report a distribution
  (:class:`ReportedDistribution` from a PDF grid, samples, quantiles or a mixture);
* selection heads -- :class:`ConstantSelection`, :class:`LogisticSelection`,
  :class:`KnownSelection`;
* :class:`OrthogonalResidualForward` -- a cheap differentiable forward model with
  a learned residual orthogonal to its Jacobian;
* :func:`leave_one_source_out` and :func:`source_holdout_scores`;
* distribution measurements -- :func:`label_scores` (log score, PIT, CRPS of a
  source's labels), :func:`node_moments`, :func:`stacked_moments`,
  :func:`distribution_distances`.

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
from .metrics import (
    distribution_distances,
    gaussian_mixture_crps,
    label_scores,
    mixture_moments,
    node_moments,
    stacked_moments,
)
from .nodes import (
    LatentNodes,
    concat_nodes,
    focused_nodes,
    gaussian_log_prob,
    gaussian_nodes,
    grid_nodes,
    mixture_nodes,
    sample_nodes,
)
from .physics import ForwardComponents, OrthogonalResidualForward, jacobian_rows
from .reports import (
    ReportedDistribution,
    ReportedMeasurement,
    divide_gaussian_prior,
    report_from_gaussian,
    report_from_grid,
    report_from_mixture,
    report_from_quantiles,
    report_from_samples,
)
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
    "concat_nodes",
    "gaussian_log_prob",
    "MeasurementHead",
    "GaussianMeasurement",
    "StudentTMeasurement",
    "OutlierMixtureMeasurement",
    "ForwardModelMeasurement",
    "ReportedMeasurement",
    "ReportedDistribution",
    "report_from_gaussian",
    "report_from_mixture",
    "report_from_samples",
    "report_from_grid",
    "report_from_quantiles",
    "divide_gaussian_prior",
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
    "label_scores",
    "node_moments",
    "mixture_moments",
    "stacked_moments",
    "gaussian_mixture_crps",
    "distribution_distances",
]
