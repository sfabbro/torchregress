"""
Utility functions for torch regression.

This module contains various utility functions used throughout the library.
"""

from .bases import HistogramBasis
from .bspline import BSplineDensityBasis
from .ordinal import CORALHead, cumulative_logits_to_pmf, cumulative_probs_to_pmf, ordinal_predict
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
    "HistogramBasis",
    # bspline
    "BSplineDensityBasis",
    # ordinal
    "cumulative_probs_to_pmf",
    "cumulative_logits_to_pmf",
    "ordinal_predict",
    "CORALHead",
    # transform
    "TargetTransform",
    "IdentityTransform",
    "LogTransform",
    "BoxCoxTransform",
    "SqrtTransform",
    "YeoJohnsonTransform",
    "make_target_transform",
]
