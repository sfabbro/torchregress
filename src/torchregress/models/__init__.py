"""Regression networks and density heads.

Plain ``nn.Module`` building blocks that plug into any training loop: the
FT-Transformer backbone, conditional normalizing-flow and flow-matching heads, the
Gaussian-copula spline head and the marginal contrastive density. torchregress
ships no training loop; the strong-default tabular MLP and its ``fit_tabular``
loop moved to torchregress-harness (``trtabular``) in 0.6.
"""

from .copula_spline import GaussianCopulaSplineHead
from .flow_matching import FlowMatchingMLP, cfm_loss, sample_cfm
from .ft_transformer import FeatureTokenizer, FTTransformer
from .mcd import MarginalContrastiveDensity
from .normalizing_flow_map import NormalizingFlowMap

__all__ = [
    "FTTransformer",
    "FeatureTokenizer",
    "FlowMatchingMLP",
    "GaussianCopulaSplineHead",
    "MarginalContrastiveDensity",
    "NormalizingFlowMap",
    "cfm_loss",
    "sample_cfm",
]
