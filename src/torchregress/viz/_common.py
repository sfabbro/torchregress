"""Palette and conversions shared by the plots."""

from __future__ import annotations

from typing import Any

try:
    import matplotlib.pyplot as plt
except ImportError as exc:  # pragma: no cover - hit only without the viz extra
    raise ImportError(
        "torchregress.viz requires matplotlib; pip install 'torchregress[viz]'"
    ) from exc

import numpy as np
import torch
from matplotlib.axes import Axes

# Paul Tol's "bright" qualitative palette (colour-blind safe), low-contrast hues last.
PALETTE = ("#4477AA", "#EE6677", "#228833", "#AA3377", "#CCBB44", "#66CCEE")
MAIN, ALERT = PALETTE[0], PALETTE[1]
GREY = "#8a8a8a"  # reference lines
BAND = "#dddddd"  # bands expected under calibration


def as_numpy(x: Any) -> np.ndarray:
    """Tensor (any device or dtype) or array-like to a float64 array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def panel(ax: Axes | None) -> Axes:
    """``ax`` or the axes of a new figure, without the top and right spines."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    return ax
