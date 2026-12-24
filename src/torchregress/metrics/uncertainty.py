"""What predictive uncertainty is made of, and how well it ranks errors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Distribution

from ..distributions._support import log_density
from ..distributions.operators import _alike, _per_row, mixture
from ._common import as_float

__all__ = ["mahalanobis_distance", "risk_coverage_curve", "uncertainty_decomposition"]


def uncertainty_decomposition(
    components: Union[Distribution, Sequence[Distribution]],
    logits: Optional[Tensor] = None,
    *,
    dim: Optional[int] = None,
    measure: str = "variance",
    n_samples: int = 256,
) -> dict[str, Tensor]:
    r"""Split the uncertainty of an ensemble into aleatoric and epistemic parts.

    ``measure="variance"`` is the law of total variance of the mixture of the members, with
    weights :math:`w_k`:

    .. math::
        \operatorname{Var}(y) = \underbrace{\sum_k w_k \sigma_k^2}_{\text{aleatoric}}
        + \underbrace{\sum_k w_k (\mu_k - \bar\mu)^2}_{\text{epistemic}}

    ``measure="entropy"`` compares whole densities, for members with several modes or several
    targets (Depeweg et al. 2018):

    .. math::
        H[p] = \underbrace{\sum_k w_k H[p_k]}_{\text{aleatoric}}
        + \underbrace{\sum_k w_k \operatorname{KL}(p_k \,\|\, p)}_{\text{epistemic}},
        \qquad p = \sum_k w_k p_k

    The epistemic part is the disagreement between the members: zero for one model, and at
    most the entropy of the weights (:math:`\log K` for ``K`` equal ones) for the second
    measure. The arguments are those of :func:`torchregress.distributions.mixture`.

    Args:
        components: Predictions of the members: a list, or one distribution whose batch
            axis ``dim`` indexes them.
        logits: Member weights as logits, ``[K]`` or ``[*batch, K]``. Default: equal.
        dim: The member axis when ``components`` is one distribution.
        measure: ``"variance"``, or ``"entropy"``, which is estimated from draws and needs
            members with a density.
        n_samples: Draws per member and row for the entropies.

    Returns:
        ``aleatoric``, ``epistemic`` and ``total``: variances per row and target, with the
        ``mean`` of the mixture, or entropies (in nats) per row.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import uncertainty_decomposition
        >>> members = Normal(torch.tensor([[0.0], [2.0]]), torch.ones(2, 1))  # 2 members, 1 row
        >>> out = uncertainty_decomposition(members, dim=0)
        >>> out["aleatoric"], out["epistemic"]
        (tensor([1.]), tensor([1.]))

    References:
        Depeweg, Hernandez-Lobato, Doshi-Velez & Udluft (2018). Decomposition of Uncertainty
        in Bayesian Deep Learning for Efficient and Risk-sensitive Learning. *ICML*.
        https://arxiv.org/abs/1710.07283
    """
    if measure not in ("variance", "entropy"):
        raise ValueError(f"measure must be 'variance' or 'entropy', got {measure!r}")
    axis = 0
    if not isinstance(components, Distribution):
        components = _alike(components)
    elif dim is None:
        raise ValueError("pass dim= to say which batch axis indexes the members")
    else:
        batch = len(components.batch_shape)
        if not -batch <= dim < batch:
            raise ValueError(f"dim={dim} is not a batch axis of {tuple(components.batch_shape)}")
        axis = dim % batch
    if measure == "entropy":
        return _entropies(components, logits, dim, axis, n_samples)
    if isinstance(components, Distribution):
        means, variances = (t.movedim(axis, 0) for t in (components.mean, components.variance))
    else:
        means = torch.stack([m.mean for m in components])
        variances = torch.stack([m.variance for m in components])
    weight = _member_weights(logits, means)
    mean = (weight * means).sum(0)
    aleatoric = (weight * variances).sum(0)
    epistemic = (weight * (means - mean).square()).sum(0)
    return {
        "mean": mean,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
        "total": aleatoric + epistemic,
    }


def _member_weights(logits: Optional[Tensor], values: Tensor) -> Tensor:
    """Weights of the members, broadcastable to ``values [K, *batch, ...]``."""
    if logits is None:
        return torch.full_like(values, 1.0 / values.shape[0])
    logits = _per_row(logits.to(values), values.shape[1:], after=1)
    weight = torch.softmax(logits, dim=-1).movedim(-1, 0)  # [K] or [K, *batch]
    return weight.reshape(weight.shape + (1,) * (values.dim() - weight.dim()))


def _entropies(
    components: Union[Distribution, Sequence[Distribution]],
    logits: Optional[Tensor],
    dim: Optional[int],
    axis: int,
    n_samples: int,
) -> dict[str, Tensor]:
    """Entropies from draws of every member, scored under itself and under the mixture."""
    pool = mixture(components, logits, dim=dim)
    shape = torch.Size([n_samples])
    with torch.no_grad():
        if isinstance(components, Distribution):
            draws = components.sample(shape)  # [S, *batch, *event], with the members in the batch
            own = log_density(components, draws).mean(0).movedim(axis, 0)
            pooled = log_density(pool, draws.movedim(1 + axis, 0)).mean(1)
        else:
            members = [m.expand(pool.batch_shape) for m in components]
            samples = [m.sample(shape) for m in members]
            own = torch.stack([log_density(m, y).mean(0) for m, y in zip(members, samples)])
            pooled = torch.stack([log_density(pool, y).mean(0) for y in samples])
        weight = _member_weights(logits, own)
        aleatoric, total = -(weight * own).sum(0), -(weight * pooled).sum(0)
    return {"aleatoric": aleatoric, "epistemic": total - aleatoric, "total": total}


def risk_coverage_curve(risk: Any, uncertainty: Any, *, n_points: int = 100) -> dict[str, Tensor]:
    r"""Mean risk of the rows a model keeps when it rejects its most uncertain ones.

    With the rows sorted from the most certain to the least, the risk at coverage :math:`k / n`
    is

    .. math::
        R\!\left(\tfrac{k}{n}\right) = \frac1k \sum_{i=1}^{k} \ell_{(i)} .

    An uncertainty that ranks the errors well gives a curve that falls as the coverage
    falls, and a small area. Rows with the same uncertainty count with their mean risk, the
    expected one when they come in a random order.

    Args:
        risk: One loss per row, ``[N]``, such as ``mse(pred, y, reduction="none")``.
        uncertainty: One score per row, ``[N]``; larger is less certain.
        n_points: Number of points on the curve.

    Returns:
        ``coverage`` (the share of rows kept, from ``1 / N`` to 1), ``risk`` (their mean
        risk) and ``aurc`` (the area under the curve).

    Example:
        >>> import torch
        >>> from torchregress.metrics import mse, risk_coverage_curve
        >>> _ = torch.manual_seed(0)
        >>> sigma = torch.rand(1000)
        >>> risk = mse(sigma * torch.randn(1000), torch.zeros(1000), reduction="none")
        >>> useful = risk_coverage_curve(risk, sigma)
        >>> useless = risk_coverage_curve(risk, torch.rand(1000))
        >>> bool(useful["aurc"] < useless["aurc"])
        True
    """
    r, u = as_float(risk), as_float(uncertainty)
    if r.dim() == 2 and r.shape[1] == 1:
        r = r.squeeze(1)
    u = u.to(r.device).reshape(-1)
    if r.dim() != 1 or r.shape != u.shape or r.numel() == 0:
        raise ValueError(
            f"risk and uncertainty need one value per row, got shapes {tuple(r.shape)} and "
            f"{tuple(u.shape)}; average the risk over targets first"
        )
    n = r.numel()
    u, order = u.sort()
    total = F.pad(r[order].cumsum(0), (1, 0))  # of the k most certain rows
    share = torch.linspace(1.0 / n, 1.0, n_points, device=r.device, dtype=r.dtype)
    kept = (share * n).round().long().clamp(1, n)
    first, end = (torch.searchsorted(u, u[kept - 1], right=side) for side in (False, True))
    tied = (total[end] - total[first]) / (end - first)  # the last row kept and its equals
    mean_risk = (total[first] + (kept - first) * tied) / kept
    return {"coverage": share, "risk": mean_risk, "aurc": torch.trapezoid(mean_risk, share)}


def mahalanobis_distance(x: Any, mean: Any, cov: Any, *, jitter: float = 1e-6) -> Tensor:
    r"""Distance :math:`\sqrt{(x - \mu)^\top \Sigma^{-1} (x - \mu)}` of each row from a Gaussian.

    A simple out-of-distribution score for features: fit ``mean`` and ``cov`` on the
    training rows, and large distances mark rows unlike them. ``jitter`` times the mean
    variance is added to the diagonal, so the distance does not depend on the units; a
    covariance that is still not positive definite has its eigenvalues floored there.

    Args:
        x: Rows ``[N, D]``.
        mean: Reference mean ``[D]``.
        cov: Reference covariance ``[D, D]``.
        jitter: Ridge relative to the mean variance.

    Returns:
        One distance per row, ``[N]``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mahalanobis_distance
        >>> cov = torch.tensor([[4.0, 0.0], [0.0, 1.0]])
        >>> mahalanobis_distance(torch.tensor([[2.0, 0.0], [0.0, 2.0]]), torch.zeros(2), cov)
        tensor([1.0000, 2.0000])
    """
    rows = as_float(x)
    sigma = as_float(cov).to(rows)
    residual = (rows - as_float(mean).to(rows)).mT
    floor = (jitter * sigma.diagonal().mean().abs()).clamp_min(torch.finfo(rows.dtype).tiny)
    chol, info = torch.linalg.cholesky_ex(sigma + torch.diag(floor.expand(sigma.shape[0])))
    if int(info):
        values, vectors = torch.linalg.eigh(sigma)
        white = (vectors.mT @ residual) / values.clamp_min(floor).sqrt().unsqueeze(-1)
    else:
        white = torch.linalg.solve_triangular(chol, residual, upper=False)
    return torch.linalg.vector_norm(white, dim=0)
