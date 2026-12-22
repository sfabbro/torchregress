"""Predictions that pool many networks: posteriors over the weights, layers that hold
several networks in one, and weights for a mixture.

A deep ensemble needs none of them: it is the mixture of the members' predictions,
``mixture([loss_fn.distribution(net(x)) for net in nets])``.
"""

from .ivon import IVON
from .layers import BatchEnsembleLinear, VariationalLinear
from .posterior import SWAG, laplace, posterior_predictive
from .stacking import stacking_weights

__all__ = [
    "IVON",
    "SWAG",
    "BatchEnsembleLinear",
    "VariationalLinear",
    "laplace",
    "posterior_predictive",
    "stacking_weights",
]
