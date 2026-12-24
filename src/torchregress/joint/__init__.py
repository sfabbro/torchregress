"""Joint predictions of several targets: dependence, recalibration and conformal regions."""

from .calibration import LatentRecalibrator, ScaleRecalibrator
from .dependence import (
    ConditionalGaussianCopula,
    Dependence,
    FlowDependence,
    GaussianCopula,
    IndependenceDependence,
    MixtureDependence,
    SchaakeShuffle,
    SklarJoint,
)
from .engines import MarginalEngine, MixtureNetworkEngine, QuantileNetworkEngine
from .estimator import JointRegressor
from .predictive import JointPredictive, as_joint
from .regions import (
    ConformalScore,
    CrossConformalRegion,
    DensityScore,
    HPDScore,
    JointConformal,
    JointRegion,
    LatentScore,
    MahalanobisScore,
    MaxResidualScore,
)

__all__ = [
    "ConditionalGaussianCopula",
    "ConformalScore",
    "CrossConformalRegion",
    "DensityScore",
    "Dependence",
    "FlowDependence",
    "GaussianCopula",
    "HPDScore",
    "IndependenceDependence",
    "JointConformal",
    "JointPredictive",
    "JointRegion",
    "JointRegressor",
    "LatentRecalibrator",
    "LatentScore",
    "MahalanobisScore",
    "MarginalEngine",
    "MaxResidualScore",
    "MixtureDependence",
    "MixtureNetworkEngine",
    "QuantileNetworkEngine",
    "ScaleRecalibrator",
    "SchaakeShuffle",
    "SklarJoint",
    "as_joint",
]
