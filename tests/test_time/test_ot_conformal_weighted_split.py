"""Weighted split conformal adapter diagnostics."""

from __future__ import annotations

import pytest
import torch

import torchregress as tr


def test_weighted_split_uniform_weights_near_nominal_coverage_diag() -> None:
    torch.manual_seed(0)
    n = 200
    scores = torch.abs(torch.randn(n)) + 0.1
    w = torch.ones(n)
    alpha = 0.1
    ad = tr.test_time.WeightedSplitConformalAdapter(alpha=alpha).fit(scores, w)
    diag = ad.coverage_diagnostics(scores, w)
    assert diag["n_calibration"] == n
    assert abs(diag["weighted_empirical_coverage"] - diag["nominal_coverage"]) < 0.08


def test_coverage_diagnostics_requires_fit() -> None:
    ad = tr.test_time.WeightedSplitConformalAdapter(alpha=0.1)
    with pytest.raises(RuntimeError, match="fit"):
        ad.coverage_diagnostics(torch.randn(5), torch.ones(5))


def test_weighted_split_label_sets_from_candidate_scores() -> None:
    n = 40
    scores = torch.linspace(0.1, 2.0, n)
    w = torch.ones(n)
    ad = tr.test_time.WeightedSplitConformalAdapter(alpha=0.1).fit(scores, w)
    cand = torch.tensor([[0.5, 1.5], [0.2, 2.5]])
    sets = ad.predict_from_test_scores(cand)
    assert sets.dtype == torch.bool and sets.shape == cand.shape
    torch.testing.assert_close(sets, cand <= ad.threshold_)
    assert sets.sum(-1).tolist() == [2, 1]
