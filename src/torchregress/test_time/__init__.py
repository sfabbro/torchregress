"""Reusable test-time adaptation utilities without owning model architectures."""

from .base import flatten_adaptation_parameters
from .bayes import BayesianLinearHead, RecursiveBayesianHead
from .benchmark import CausalTTAHarness
from .cosa import DelayedLabelResidualAdapter
from .dynamic import ParameterEMA
from .label_shift import (
    GaussianLabelShiftConfig,
    LabelShiftEMConfig,
    LabelShiftEstimate,
    PosteriorLabelShiftAdapter,
    apply_label_shift_correction,
    correct_gaussian_predictions_for_label_shift,
    estimate_target_prior_bbse,
    estimate_target_prior_em,
    gaussian_bin_edges_from_targets,
    gaussian_bin_probabilities,
    gaussian_moments_from_binned_probabilities,
)
from .ot_conformal import (
    OptimalTransportCoverageGap,
    ScoreCDFReweighter,
    WeightedSplitConformalAdapter,
)
from .selection import (
    LocalConsistencyConfig,
    confidence_scores,
    entropy_scores,
    local_consistency_weights,
    pseudo_label_targets,
    select_high_confidence,
)
from .shift_weights import (
    DomainClassifierRatioEstimator as DomainClassifierRatioEstimator,
)
from .shift_weights import (
    OTScoreWeightEstimator as OTScoreWeightEstimator,
)
from .shift_weights import (
    estimate_label_shift_weights as estimate_label_shift_weights,
)
from .subspace import FeatureStatNormalizer, SubspaceAlignmentState, WeightedSubspaceMomentAligner

__all__ = [
    "BayesianLinearHead",
    "DomainClassifierRatioEstimator",
    "estimate_label_shift_weights",
    "CausalTTAHarness",
    "DelayedLabelResidualAdapter",
    "estimate_target_prior_bbse",
    "FeatureStatNormalizer",
    "GaussianLabelShiftConfig",
    "LabelShiftEMConfig",
    "LabelShiftEstimate",
    "OptimalTransportCoverageGap",
    "ScoreCDFReweighter",
    "ParameterEMA",
    "PosteriorLabelShiftAdapter",
    "RecursiveBayesianHead",
    "WeightedSubspaceMomentAligner",
    "SubspaceAlignmentState",
    "WeightedSplitConformalAdapter",
    "apply_label_shift_correction",
    "confidence_scores",
    "correct_gaussian_predictions_for_label_shift",
    "entropy_scores",
    "estimate_target_prior_em",
    "flatten_adaptation_parameters",
    "gaussian_bin_edges_from_targets",
    "gaussian_bin_probabilities",
    "gaussian_moments_from_binned_probabilities",
    "LocalConsistencyConfig",
    "local_consistency_weights",
    "pseudo_label_targets",
    "select_high_confidence",
]
