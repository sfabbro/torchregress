"""torchregress: regression with uncertainty in PyTorch.

The top level holds the subpackages and a short list of the names most
workflows start with::

    import torchregress as tr

    fit = tr.fit_tabular(tr.TabularMLP(10, 2), tr.GaussianNLLLoss(), X, y)
    cp = tr.SplitConformal(alpha=0.1)

Everything else lives in its subpackage (``tr.losses``, ``tr.metrics``,
``tr.conformal``, ``tr.distributions``, ...). Every name is imported on first
use, so ``import torchregress`` stays fast.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("torchregress")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

# Eager import only the small, high-value top-level symbols.
# Keep top-level import light; large subpackages are resolved lazily to reduce
# import overhead and avoid pulling optional/heavy plotting dependencies unless used.
_LAZY_SUBMODULES = {
    "distributions",
    "losses",
    "conformal",
    "experimental",
    "metrics",
    "algorithms",
    "ensemble",
    "test_time",
    "inference",
    "constraints",
    "calibration",
    "causal",
    "prediction",
    "viz",
    "comparison",
    "utils",
    "models",
    "estimators",
    "joint",
}


if TYPE_CHECKING:
    from .conformal import CQR, SplitConformal
    from .estimators import CalibratedRegressor, ConformalRegressor
    from .losses import GaussianNLLLoss, MultiQuantileLoss, WeightedHuberLoss
    from .metrics import coverage, crps, interval_score, rmse
    from .models import TabularMLP, fit_tabular, fit_tabular_ensemble

# The curated top level: name -> subpackage that defines it.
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
    "TabularMLP": "models",
    "fit_tabular": "models",
    "fit_tabular_ensemble": "models",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _TOP_LEVEL:
        value = getattr(import_module(f".{_TOP_LEVEL[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    # Main modules
    "distributions",
    "losses",
    "conformal",
    "experimental",
    "metrics",
    "algorithms",
    "ensemble",
    "test_time",
    "inference",
    "constraints",
    "calibration",
    "causal",
    "prediction",
    "viz",
    "comparison",
    "utils",
    "models",
    "estimators",
    "joint",
    # The curated top level (keep in step with _TOP_LEVEL)
    "GaussianNLLLoss",
    "MultiQuantileLoss",
    "WeightedHuberLoss",
    "crps",
    "coverage",
    "interval_score",
    "rmse",
    "SplitConformal",
    "CQR",
    "ConformalRegressor",
    "CalibratedRegressor",
    "TabularMLP",
    "fit_tabular",
    "fit_tabular_ensemble",
    "__version__",
]
