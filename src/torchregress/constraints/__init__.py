"""Constraint-aware model components.

Positivity, bounds and the simplex need no class: ``torch.distributions.transform_to``
maps a raw output onto ``constraints.positive``, ``constraints.interval(a, b)`` or
``constraints.simplex``, and ``torch.nn.utils.parametrizations.spectral_norm`` bounds a
layer's Lipschitz constant. What is left here has no torch equivalent: sorting
(not a bijection) and Euclidean projections.
"""

from .heads import NonCrossingSort
from .projections import (
    active_set_qp,
    project_monotone_cdf,
    project_simplex,
    project_simplex_euclidean,
)

__all__ = [
    "NonCrossingSort",
    "active_set_qp",
    "project_monotone_cdf",
    "project_simplex",
    "project_simplex_euclidean",
]
