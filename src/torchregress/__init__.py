"""torchregress: regression with uncertainty in PyTorch.

The top level holds the subpackages and a short list of the names most
workflows start with::

    import torchregress as tr

    loss = tr.GaussianNLLLoss()  # use in your own training loop
    cp = tr.SplitConformal(alpha=0.1)

Everything else lives in its subpackage (``tr.losses``, ``tr.metrics``,
``tr.conformal``, ``tr.distributions``, ...). Every name is imported on first
use, so ``import torchregress`` stays fast.
"""

# ruff: noqa: F401 — the names under TYPE_CHECKING are re-exports

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("torchregress")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

# Imported on first use: name of a subpackage, or of the subpackage that defines the name.
_SUBPACKAGES = (
    "algorithms",
    "calibration",
    "causal",
    "conformal",
    "constraints",
    "distributions",
    "ensemble",
    "estimators",
    "experimental",
    "inference",
    "joint",
    "losses",
    "metrics",
    "models",
    "test_time",
    "utils",
    "viz",
)
_TOP_LEVEL = {
    "GaussianNLLLoss": "losses",
    "MultiQuantileLoss": "losses",
    "WeightedHuberLoss": "losses",
    "crps": "metrics",
    "coverage": "metrics",
    "interval_score": "metrics",
    "rmse": "metrics",
    "SplitConformal": "conformal",
    "CQR": "conformal",
    "ConformalRegressor": "estimators",
    "CalibratedRegressor": "estimators",
}

__all__ = [*_SUBPACKAGES, *_TOP_LEVEL, "__version__"]

if TYPE_CHECKING:
    from .conformal import CQR, SplitConformal
    from .estimators import CalibratedRegressor, ConformalRegressor
    from .losses import GaussianNLLLoss, MultiQuantileLoss, WeightedHuberLoss
    from .metrics import coverage, crps, interval_score, rmse


def __getattr__(name: str) -> Any:
    if name in _SUBPACKAGES:
        value = import_module(f".{name}", __name__)
    elif name in _TOP_LEVEL:
        value = getattr(import_module(f".{_TOP_LEVEL[name]}", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
