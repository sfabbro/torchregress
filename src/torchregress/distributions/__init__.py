"""Predictive distributions accepted by torchregress losses and metrics.

Every distributional loss and probabilistic metric takes a
:class:`torch.distributions.Distribution` as its prediction. This package adds
what :mod:`torch.distributions` lacks:

- :class:`Empirical`, :class:`QuantileDistribution` and :class:`Histogram` wrap
  predictive draws, quantile sets and binned densities, so they are scored like any
  other distribution;
- flexible-shape families (:class:`SkewNormal`, :class:`SkewT`,
  :class:`JohnsonSU`, :class:`SinhArcsinh`, :class:`GEV`,
  :class:`AsymmetricLaplace`, :class:`ZeroInflatedPoisson`) and
  :class:`StudentTMixture`;
- the closed-form CRPS registry (:func:`register_crps`, :func:`crps_closed_form`).
"""

from .crps import crps_closed_form, crps_from_draws, register_crps
from .empirical import Empirical, Histogram, QuantileDistribution
from .families import (
    GEV,
    AsymmetricLaplace,
    JohnsonSU,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    ZeroInflatedPoisson,
)
from .student_t_mixture import StudentTMixture

__all__ = [
    "GEV",
    "AsymmetricLaplace",
    "Empirical",
    "Histogram",
    "JohnsonSU",
    "QuantileDistribution",
    "SinhArcsinh",
    "SkewNormal",
    "SkewT",
    "StudentTMixture",
    "ZeroInflatedPoisson",
    "crps_closed_form",
    "crps_from_draws",
    "register_crps",
]
