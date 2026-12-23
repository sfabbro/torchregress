"""Losses to predict a value, quantiles, a distribution, a region or a likelihood ratio.

Every loss is a module called as ``loss(y_pred, target, mask=None, weights=None)``; see
:class:`BaseLoss` for the shapes. A loss that fits a distribution also has
``loss.distribution(y_pred)``, the prediction that metrics, plots, operators and conformal
methods take, and ``loss.n_outputs``, the width of the last layer it needs.

- **A value**: :class:`WeightedMSELoss`, :class:`WeightedL1Loss`, :class:`WeightedHuberLoss`,
  :class:`RobustLoss`, :class:`TukeyBiweightLoss`, :class:`TweedieLoss`;
  :class:`BalancedMSELoss` and :class:`DensityWeights` for imbalanced targets,
  :class:`CVaRLoss` and :class:`GroupDROLoss` for the worst rows and groups.
- **Quantiles**: :class:`MultiQuantileLoss`, :class:`AdaptiveQuantileLoss`,
  :class:`MultiExpectileLoss`.
- **A distribution**: :class:`DistributionNLLLoss` for any family, the Gaussian losses
  (:class:`GaussianNLLLoss`, :class:`GaussianCRPSLoss`, :class:`BetaNLLLoss`,
  :class:`FaithfulGaussianLoss`, :class:`MultivariateGaussianLoss`,
  :class:`LowRankGaussianLoss`), :class:`MixtureDensityLoss`,
  :class:`EvidentialRegressionLoss`, :class:`PoissonGaussianLoss`; over bins or classes,
  :class:`BinnedDensityLoss`, :class:`JointBinnedDensityLoss`, :class:`CumulativeLinkLoss`
  and :class:`DiscreteWasserstein1Loss`; without a fixed shape,
  :class:`GaussianCopulaSplineLoss`, :class:`NormalizingFlowLoss` and
  :class:`FlowMatchingLoss`.
- **A region**: :class:`SLSLoss`.
- **A likelihood ratio**: :class:`NeuralRatioLoss`.
- **Known errors**: :class:`OrthogonalDistanceRegressionLoss` for noisy inputs,
  :class:`MarginalizedNuisanceGaussianNLLLoss` for a linear nuisance,
  :class:`GaussianWassersteinBoundLoss` for targets that are distributions. Label noise,
  limits, input noise to first order and several sources need no loss of their own: apply
  :mod:`torchregress.distributions` operators to the prediction and score it with
  :func:`torchregress.metrics.nll`.
- **Representations and sequences**: :class:`RankNContrastLoss`, :class:`RankSimLoss`,
  :class:`StructuralSimilarity1dLoss`.
"""

from .base import (
    BaseLoss,
    DistributionLoss,
    DistributionNLLLoss,
    WeightedHuberLoss,
    WeightedL1Loss,
    WeightedMSELoss,
)
from .binned_density import BinnedDensityLoss, JointBinnedDensityLoss
from .contrastive import RankNContrastLoss, RankSimLoss
from .copula_spline import GaussianCopulaSplineLoss
from .eiv import OrthogonalDistanceRegressionLoss
from .evidential import EvidentialRegressionLoss
from .flow import NormalizingFlowLoss
from .flow_matching import FlowMatchingLoss
from .gaussian import (
    BetaNLLLoss,
    FaithfulGaussianLoss,
    GaussianCRPSLoss,
    GaussianNLLLoss,
    LowRankGaussianLoss,
    MultivariateGaussianLoss,
)
from .gaussian_wasserstein import GaussianWassersteinBoundLoss
from .imbalanced import BalancedMSELoss, DensityWeights
from .linear_nuisance import (
    LinearNuisanceMarginal,
    MarginalizedNuisanceGaussianNLLLoss,
    marginalize_linear_nuisance,
)
from .mdn import MixtureDensityLoss
from .nre import NeuralRatioLoss, in_batch_negative_index
from .ordinal import CumulativeLinkLoss
from .poisson_gaussian import PoissonGaussianLoss
from .quantile import AdaptiveQuantileLoss, MultiExpectileLoss, MultiQuantileLoss
from .robust import CVaRLoss, GroupDROLoss, RobustLoss, TukeyBiweightLoss
from .sls import SLSLoss
from .ssim import StructuralSimilarity1dLoss, structural_similarity_1d
from .student_t import effective_precision, student_t_efficiency, student_t_nll
from .tweedie import TweedieLoss
from .wasserstein1d import DiscreteWasserstein1Loss

__all__ = [
    "AdaptiveQuantileLoss",
    "BalancedMSELoss",
    "BaseLoss",
    "BetaNLLLoss",
    "BinnedDensityLoss",
    "CVaRLoss",
    "CumulativeLinkLoss",
    "DensityWeights",
    "DiscreteWasserstein1Loss",
    "DistributionLoss",
    "DistributionNLLLoss",
    "EvidentialRegressionLoss",
    "FaithfulGaussianLoss",
    "FlowMatchingLoss",
    "GaussianCRPSLoss",
    "GaussianCopulaSplineLoss",
    "GaussianNLLLoss",
    "GaussianWassersteinBoundLoss",
    "GroupDROLoss",
    "JointBinnedDensityLoss",
    "LinearNuisanceMarginal",
    "LowRankGaussianLoss",
    "MarginalizedNuisanceGaussianNLLLoss",
    "MixtureDensityLoss",
    "MultiExpectileLoss",
    "MultiQuantileLoss",
    "MultivariateGaussianLoss",
    "NeuralRatioLoss",
    "NormalizingFlowLoss",
    "OrthogonalDistanceRegressionLoss",
    "PoissonGaussianLoss",
    "RankNContrastLoss",
    "RankSimLoss",
    "RobustLoss",
    "SLSLoss",
    "StructuralSimilarity1dLoss",
    "TukeyBiweightLoss",
    "TweedieLoss",
    "WeightedHuberLoss",
    "WeightedL1Loss",
    "WeightedMSELoss",
    "effective_precision",
    "in_batch_negative_index",
    "marginalize_linear_nuisance",
    "structural_similarity_1d",
    "student_t_efficiency",
    "student_t_nll",
]
