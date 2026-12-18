"""Every loss and score class says whether it is a proper scoring rule."""

from __future__ import annotations

import inspect

import pytest
import torch

import torchregress.losses as L
import torchregress.metrics as M
from torchregress.algorithms.vir import VIRLoss
from torchregress.losses.base import BaseLoss, DistributionLoss, RegressionLoss
from torchregress.metrics.distribution import _ScoreMetric

# Bases that only set the default; every concrete class decides for itself.
_ABSTRACT = (BaseLoss, RegressionLoss, DistributionLoss, _ScoreMetric)
# Exported from torchregress.losses but not losses (heads, flows, frontiers).
_NOT_LOSSES = {
    "FeatureDistributionSmoother",
    "MahalanobisFrontier",
    "NoisyInputPredictor",
    "UnionFrontier",
    "VolumePreservingFlow",
}


def _loss_classes() -> list[type]:
    classes = [VIRLoss]
    for name in L.__all__:
        obj = getattr(L, name)
        if not inspect.isclass(obj) or not issubclass(obj, torch.nn.Module):
            continue
        if name in _NOT_LOSSES or obj in _ABSTRACT:
            continue
        classes.append(obj)
    return classes


def _score_classes() -> list[type]:
    return [
        getattr(M, name)
        for name in M.__all__
        if inspect.isclass(getattr(M, name)) and issubclass(getattr(M, name), _ScoreMetric)
    ]


def _declared_by(cls: type) -> type | None:
    for klass in cls.__mro__:
        if "proper" in vars(klass):
            return klass
    return None


@pytest.mark.parametrize("cls", _loss_classes() + _score_classes(), ids=lambda c: c.__name__)
def test_every_class_decides(cls: type) -> None:
    owner = _declared_by(cls)
    assert owner is not None and owner not in _ABSTRACT, (
        f"{cls.__name__} inherits proper from {owner}; declare proper = True, False or None"
    )
    assert cls.proper in (True, False, None)


def test_the_bases_default_to_unknown() -> None:
    assert BaseLoss.proper is None
    assert _ScoreMetric.proper is None
    assert len(_loss_classes()) > 90


def test_values_of_well_known_scores() -> None:
    assert L.GaussianNLLLoss().proper is True
    assert L.GaussianCRPSLoss().proper is True
    assert L.QuantileLoss().proper is True
    assert L.WeightedMSELoss().proper is True
    assert L.CauchyLoss().proper is None
    assert L.BalancedMSELoss.proper is False
    assert M.ContinuousRankedProbabilityScore().proper is True
    assert M.IntervalScore().proper is True
    assert M.Coverage().proper is None


def test_instances_report_their_own_arguments() -> None:
    assert L.BetaNLLLoss(beta=0.5).proper is True  # detached weight, NLL's stationary points
    assert L.EvidentialRegressionLoss().proper is False
    assert L.EvidentialRegressionLoss(coeff_nig=0.0).proper is True
    assert L.FaithfulGaussianLoss().proper is True
    assert L.FaithfulGaussianLoss(mean_loss="huber").proper is False
    edges = torch.linspace(0.0, 1.0, 5)
    assert L.BinnedDensityLoss(edges).proper is True
    assert L.BinnedDensityLoss(edges, sigma=0.1).proper is False
    assert L.BinnedDensityLoss(edges, label_smoothing=0.1).proper is False
    assert L.JointBinnedDensityLoss([edges, edges]).proper is True
    assert L.JointBinnedDensityLoss([edges, edges], label_smoothing=0.1).proper is False
    assert L.TransformedTargetLoss("log").proper is True
    assert L.TransformedTargetLoss("log", base_loss="huber").proper is None
    assert L.PropensityWeightedLoss().proper is True
    assert L.PropensityWeightedLoss(base_loss="huber").proper is None
