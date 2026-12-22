"""Bases for densities and features on an interval."""

from .bases import HistogramBasis
from .bspline import BSplineDensityBasis

__all__ = ["BSplineDensityBasis", "HistogramBasis"]
