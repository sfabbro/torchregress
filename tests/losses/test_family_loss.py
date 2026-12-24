"""``DistributionNLLLoss``: how the raw outputs of a network become parameters."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch.distributions import StudentT

from torchregress.distributions import GEV, SkewT
from torchregress.losses import DistributionNLLLoss
from torchregress.metrics import crps

RAW = torch.tensor([-1e3, -50.0, -5.0, 0.0, 5.0, 50.0])


@pytest.mark.parametrize("family", [StudentT, SkewT, GEV])
def test_every_output_of_a_network_gives_a_mean_and_a_variance(family: type) -> None:
    loss = DistributionNLLLoss(family)
    raw = torch.zeros(len(RAW), loss.n_outputs)
    raw[:, list(family.arg_constraints).index("shape" if family is GEV else "df")] = RAW
    pred = loss.distribution(raw)
    assert pred.mean.isfinite().all() and pred.variance.isfinite().all()
    assert crps(pred, torch.full_like(RAW, 3.0), reduction="none").isfinite().all()


def test_a_network_starts_with_moderate_tails_and_a_fixed_tail_is_free() -> None:
    assert float(DistributionNLLLoss(StudentT).distribution(torch.zeros(1, 3)).df) == pytest.approx(
        7.0, abs=0.01
    )
    fixed = DistributionNLLLoss(partial(StudentT, df=1.5))
    assert fixed.n_outputs == 2
    assert float(fixed.distribution(torch.zeros(1, 2)).df) == 1.5
