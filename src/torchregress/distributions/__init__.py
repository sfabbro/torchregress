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
- the closed-form CRPS registry (:func:`register_crps`, :func:`crps_closed_form`);
- pytree registration of every torch and torchregress distribution, so ``vmap``,
  ``torch.export`` and :func:`tree_map` treat a distribution as a tree of tensors;
- five operators that take and return distributions: :func:`mixture`,
  :func:`convolve`, :func:`censor`, :func:`truncate` and :func:`marginal`;
- :func:`to_table` and :func:`from_table`, which store predictions as tensor
  columns plus string metadata (a FITS or Parquet table as it is);
- :func:`interval`, the central prediction interval of any of them, and
  :func:`contains`, membership in it (or in a calibrated conformal set).
"""

# _affine and _recalibrated register the classes calibrators return as pytree nodes, so
# that tables of calibrated predictions read back.
from . import _affine, _recalibrated  # noqa: F401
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
from .intervals import contains, interval
from .operators import censor, convolve, marginal, mixture, truncate
from .pytree import tree_map
from .student_t_mixture import StudentTMixture
from .table import from_table, to_table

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
    "censor",
    "contains",
    "convolve",
    "crps_closed_form",
    "crps_from_draws",
    "from_table",
    "interval",
    "marginal",
    "mixture",
    "register_crps",
    "to_table",
    "tree_map",
    "truncate",
]
