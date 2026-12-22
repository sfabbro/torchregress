"""Neural ratio estimation: a classifier that learns log p(x | theta) - log p(x)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from torchregress.losses import NeuralRatioLoss, in_batch_negative_index
from torchregress.models import RatioClassifier

F64 = torch.float64


def _score(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (1.5 * theta - 2.0 * x + 0.25)[:, 0]


def _formula(positive: torch.Tensor, negative: torch.Tensor, criterion: str, gamma: float):
    k = negative.shape[1]
    if criterion == "bce":  # Hermans et al. (2020)
        return F.softplus(-positive) + F.softplus(negative).mean(1)
    if criterion == "multiclass":  # Durkan et al. (2020)
        return -torch.cat([positive[:, None], negative], 1).log_softmax(1)[:, 0]
    # The K + 1 class posterior of Miller, Weniger & Forre (2022).
    among = torch.cat([positive[:, None], negative[:, : k - 1]], 1)
    true = gamma / k * positive.exp() / (1 + gamma / k * among.exp().sum(1))
    null = 1 / (1 + gamma / k * negative.exp().sum(1))
    return -(gamma * true.log() + null.log()) / (1 + gamma)


@pytest.mark.parametrize(
    "criterion, gamma", [("bce", 1.0), ("multiclass", 1.0), ("cnre", 1.0), ("cnre", 4.0)]
)
def test_loss_is_the_published_formula(criterion, gamma) -> None:
    torch.manual_seed(0)
    theta, x = torch.randn(5, 1, dtype=F64), torch.randn(5, 1, dtype=F64)
    negatives = torch.randn(5, 3, 1, dtype=F64)
    negative = torch.stack([_score(negatives[:, k], x) for k in range(3)], 1)
    want = _formula(_score(theta, x), negative, criterion, gamma)
    loss = NeuralRatioLoss(_score, criterion, gamma=gamma, reduction="none")
    torch.testing.assert_close(loss(theta, x, negatives=negatives), want)
    torch.testing.assert_close(loss(theta[:, 0], x[:, 0], negatives=negatives), want)
    shared = loss(theta, x, negatives=negatives[:1])  # one bank for every row
    torch.testing.assert_close(shared, loss(theta, x, negatives=negatives[:1].expand(5, -1, -1)))


def test_loss_is_finite_for_extreme_logits() -> None:
    theta = torch.tensor([[400.0], [-400.0]], requires_grad=True)
    for criterion in ("bce", "multiclass", "cnre"):
        loss = NeuralRatioLoss(_score, criterion)
        value = loss(theta, torch.zeros(2, 1), negatives=torch.tensor([[[500.0], [-500.0]]]))
        value.backward()
        assert value.isfinite() and theta.grad.isfinite().all()


@pytest.mark.parametrize("criterion", ["bce", "cnre", "multiclass"])
def test_classifier_recovers_the_likelihood_ratio(criterion) -> None:
    """theta ~ N(0, 1), x | theta ~ N(theta, 0.5^2): the exact ratio is known.

    The multiclass criterion leaves a function of x undetermined, the other two do not.
    """
    torch.manual_seed(0)
    net = RatioClassifier(1, 1, hidden_dims=(32, 32))
    loss = NeuralRatioLoss(net, criterion)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(500):
        theta = torch.randn(1024, 1)
        x = theta + 0.5 * torch.randn(1024, 1)
        optimizer.zero_grad()
        loss(theta, x, negatives=theta[in_batch_negative_index(1024, 8)]).backward()
        optimizer.step()
    theta = torch.linspace(-1.5, 1.5, 13).repeat(7, 1)
    x = torch.linspace(-1.2, 1.2, 7)[:, None].expand(7, 13)
    exact = Normal(theta, 0.5).log_prob(x) - Normal(0.0, math.sqrt(1.25)).log_prob(x)
    got = net(theta.reshape(-1, 1), x.reshape(-1, 1)).detach().reshape(7, 13)
    near = exact > exact.max(1, keepdim=True).values - 4
    error = torch.where(near, got - exact, 0.0)
    if criterion == "multiclass":
        error = torch.where(near, error - error.sum(1, True) / near.sum(1, True), 0.0)
    assert error.abs().sum() / near.sum() < 0.15


def test_in_batch_negatives_never_repeat_the_row() -> None:
    torch.manual_seed(0)
    for n, k in ((2, 1), (7, 6), (50, 5)):
        index = in_batch_negative_index(n, k)
        assert index.shape == (n, k)
        assert (index != torch.arange(n)[:, None]).all()
        assert all(len(set(row)) == k for row in index.tolist())
        # Every row serves as a negative equally often.
        assert (torch.bincount(index.flatten(), minlength=n) == k).all()
    with pytest.raises(ValueError, match="at least two rows"):
        in_batch_negative_index(1, 1)
    with pytest.raises(ValueError, match=r"n_negatives must lie in \[1, 4\]"):
        in_batch_negative_index(5, 5)


def test_shapes_and_criterion_are_checked() -> None:
    with pytest.raises(ValueError, match="criterion must be one of"):
        NeuralRatioLoss(_score, "nce")
    with pytest.raises(ValueError, match="need theta"):
        NeuralRatioLoss(_score)(torch.zeros(3, 1), torch.zeros(3, 1), negatives=torch.zeros(3, 1))
