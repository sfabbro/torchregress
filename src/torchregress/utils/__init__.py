"""
Utility functions for torch regression.

This module contains various utility functions used throughout the library.
"""

from .augment import Adversarial, Augmentation, EnsemblePerturbationAugmenter
from .bases import CDFBasis, HistogramBasis, LinearSplineBasis
from .bspline import BSplineDensityBasis
from .ordinal import CORALHead, cumulative_logits_to_pmf, cumulative_probs_to_pmf, ordinal_predict
from .propensity import ipw_weights
from .pytorch_compat import set_all_seeds
from .semisupervised import generate_pseudo_labels, update_ema_teacher_
from .transform import (
    BoxCoxTransform,
    IdentityTransform,
    LogTransform,
    SqrtTransform,
    TargetTransform,
    YeoJohnsonTransform,
    make_target_transform,
)

__all__ = [
    # bases
    "CDFBasis",
    "HistogramBasis",
    "LinearSplineBasis",
    # bspline
    "BSplineDensityBasis",
    # augment
    "Augmentation",
    "Adversarial",
    "EnsemblePerturbationAugmenter",
    # ordinal
    "cumulative_probs_to_pmf",
    "cumulative_logits_to_pmf",
    "ordinal_predict",
    "CORALHead",
    # propensity
    "ipw_weights",
    # pytorch_compat
    "set_all_seeds",
    # semi-supervised
    "generate_pseudo_labels",
    "update_ema_teacher_",
    # transform
    "TargetTransform",
    "IdentityTransform",
    "LogTransform",
    "BoxCoxTransform",
    "SqrtTransform",
    "YeoJohnsonTransform",
    "make_target_transform",
]
