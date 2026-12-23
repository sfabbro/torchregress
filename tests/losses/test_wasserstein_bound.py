"""The bound on the squared Wasserstein-2 distance between two Gaussians."""

from __future__ import annotations

import pytest
import torch
from scipy.linalg import sqrtm
from torch.distributions import Independent, Laplace, MultivariateNormal, Normal

from torchregress.losses import GaussianWassersteinBoundLoss

F64 = torch.float64


def _spd(n: int, d: int) -> torch.Tensor:
    half = torch.randn(n, d, d, dtype=F64)
    return half @ half.mT + 0.1 * torch.eye(d, dtype=F64)


def test_it_is_the_distance_of_means_and_covariance_roots() -> None:
    torch.manual_seed(0)
    a, b = _spd(5, 3), _spd(5, 3)
    m, n = torch.randn(5, 3, dtype=F64), torch.randn(5, 3, dtype=F64)
    root = [
        torch.tensor(sqrtm(x.numpy()).real) - torch.tensor(sqrtm(y.numpy()).real)
        for x, y in zip(a, b, strict=True)
    ]
    spread = torch.stack([r.square().sum() for r in root])
    mean = (m - n).square().sum(-1)
    p, q = MultivariateNormal(m, a), MultivariateNormal(n, b)
    each = GaussianWassersteinBoundLoss(reduction="none")(p, q)
    torch.testing.assert_close(each, mean + spread)
    weighted = GaussianWassersteinBoundLoss(mean_weight=2.0, covariance_weight=0.5)(p, q)
    torch.testing.assert_close(weighted, (2 * mean + 0.5 * spread).mean())
    # An upper bound on W2^2 = |m - n|^2 + tr(A + B - 2 (A^1/2 B A^1/2)^1/2).
    for i in range(5):
        half = sqrtm(a[i].numpy()).real
        cross = sqrtm(half @ b[i].numpy() @ half).real.trace()
        exact = mean[i] + a[i].trace() + b[i].trace() - 2 * cross
        assert each[i] >= exact - 1e-9


def test_diagonal_gaussians_have_the_exact_distance() -> None:
    p = Normal(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 2.0]))
    q = Normal(torch.tensor([3.0, 1.0]), torch.tensor([1.0, 0.5]))
    loss = GaussianWassersteinBoundLoss(reduction="none")
    torch.testing.assert_close(loss(p, q), torch.tensor([9.0, 2.25]))
    assert loss(Independent(p, 1), Independent(q, 1)) == 11.25
    dense = MultivariateNormal(p.mean, torch.diag(p.variance))
    assert loss(dense, Independent(q, 1)).item() == pytest.approx(11.25)


def test_gradient_through_the_matrix_root() -> None:
    torch.manual_seed(0)
    half = torch.randn(2, 3, 3, dtype=F64, requires_grad=True)
    q = MultivariateNormal(torch.zeros(2, 3, dtype=F64), _spd(2, 3))

    def value(h: torch.Tensor) -> torch.Tensor:
        cov = h @ h.mT + 0.1 * torch.eye(3, dtype=F64)
        return GaussianWassersteinBoundLoss()(MultivariateNormal(q.mean, cov), q)

    assert torch.autograd.gradcheck(value, half)
    # Equal eigenvalues, where the gradient of eigh is not finite.
    scale = torch.ones((), dtype=F64, requires_grad=True)
    cov = scale * torch.eye(3, dtype=F64)
    GaussianWassersteinBoundLoss()(MultivariateNormal(q.mean[0], cov), q).backward()
    assert scale.grad.isfinite()


def test_masks_and_wrong_inputs() -> None:
    p, q = Normal(torch.zeros(3), 1.0), Normal(torch.tensor([1.0, 2.0, 3.0]), 1.0)
    keep = torch.tensor([True, False, True])
    assert GaussianWassersteinBoundLoss()(p, q, mask=keep) == 5.0
    with pytest.raises(TypeError, match="expected Gaussian"):
        GaussianWassersteinBoundLoss()(p, Laplace(torch.zeros(3), 1.0))
    with pytest.raises(ValueError, match="event shapes differ"):
        GaussianWassersteinBoundLoss()(p, Independent(q, 1))
