"""Plots of predictive distributions (needs matplotlib: ``torchregress[viz]``).

The one-panel plots take ``(prediction, y_true)`` like the metrics, draw on ``ax`` (a new
figure without it) and return the axes.  ``plot_corner`` and ``plot_joint_diagnostics`` lay out
several panels and return ``(figure, axes)``.  Saving, styling and showing stay with matplotlib.
"""

from .corner import plot_corner
from .joint import plot_joint_diagnostics
from .panels import plot_calibration, plot_intervals, plot_pit, plot_uncertainty

__all__ = [
    "plot_calibration",
    "plot_corner",
    "plot_intervals",
    "plot_joint_diagnostics",
    "plot_pit",
    "plot_uncertainty",
]
