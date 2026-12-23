"""The networks that :class:`~torchregress.joint.JointRegressor` trains (private)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Optional

import torch
from torch import Tensor, nn
from torch.distributions import Distribution, MultivariateNormal
from torch.types import _size

from ..distributions.empirical import Empirical
from ..distributions.flow import FlowDistribution
from ..distributions.pytree import _register
from ..losses.mdn import MixtureDensityLoss
from ..metrics.distribution import energy_score
from ..models.flows import create_flow_model
from ..utils.numerics import inverse_softplus, safe_cholesky
from ._common import mlp
from .predictive import JointPredictive, as_joint

VALIDATION_DRAWS = 16  # fixed draws per validation row for the energy head


class Head(nn.Module):
    """A network that turns standardised features into a distribution over the targets."""

    supports_missing = False

    def distribution(self, x: Tensor) -> Distribution:
        raise NotImplementedError

    def predictive(self, x: Tensor) -> JointPredictive:
        return as_joint(self.distribution(x))

    def loss(self, x: Tensor, y: Tensor, mask: Optional[Tensor]) -> Tensor:
        """Mean negative log density of the observed targets."""
        return -self.predictive(x).log_prob(y, mask).mean()

    def validation(
        self, x: Tensor, y: Tensor, mask: Optional[Tensor], seed: int
    ) -> Callable[[], Tensor]:
        """The loss on the validation rows, as a function of the current weights."""
        return lambda: self.loss(x, y, mask)


class GaussianHead(Head):
    r"""Mean and Cholesky factor of :math:`\mathcal N(\mu(x), L(x)L(x)^\top)`.

    The output layer starts at zero, so training starts from the unit-variance
    independent Gaussian of the standardised targets.  With ``rank`` set the
    covariance is :math:`VV^\top + \mathrm{diag}(D)` with ``rank`` columns; the
    rows of the output layer that produce :math:`V` start small but not at zero
    (the gradient of :math:`VV^\top` is linear in :math:`V`, so a zero factor
    would never move), and the factorisation adds diagonal jitter to rows that
    are not numerically positive definite.
    """

    supports_missing = True

    def __init__(self, in_dim: int, d: int, hidden: Sequence[int], rank: Optional[int]) -> None:
        super().__init__()
        self.d, self.rank = d, rank
        self._widths = [d, d, d * (d - 1) // 2 if rank is None else d * rank]
        self.net = mlp(in_dim, hidden, sum(self._widths), zero_last=True)
        if rank is not None:
            last = self.net[-1]
            assert isinstance(last, nn.Linear)
            with torch.no_grad():
                last.weight[2 * d :].normal_(0.0, 1e-2 / math.sqrt(last.weight.shape[1]))
                last.bias[2 * d :].normal_(0.0, 1e-2)
        self._diag_shift = float(inverse_softplus(torch.tensor(1.0, dtype=torch.float64)))

    def distribution(self, x: Tensor) -> MultivariateNormal:
        d = self.d
        mean, raw, rest = self.net(x).split(self._widths, dim=-1)
        diag = nn.functional.softplus(raw + self._diag_shift) + 1e-4
        if self.rank is None:
            rows, cols = torch.tril_indices(d, d, offset=-1, device=x.device)
            index = (torch.arange(len(x), device=x.device).unsqueeze(1), rows, cols)
            tril = torch.diag_embed(diag).index_put(index, rest)
        else:
            factor = rest.reshape(-1, d, self.rank)
            tril = safe_cholesky(factor @ factor.mT + torch.diag_embed(diag.square()))
        return MultivariateNormal(mean, scale_tril=tril, validate_args=False)


def bounded_means(
    mdn: MixtureDensityLoss, output: Tensor, low: Tensor | float, high: Tensor | float
) -> Tensor:
    """``output`` for ``mdn`` with the component means clamped to ``[low, high]``."""
    k = mdn.n_components
    end = k + k * mdn.n_targets
    means = output[..., k:end].clamp(min=low).clamp(max=high)
    return torch.cat([output[..., :k], means, output[..., end:]], dim=-1)


class MixtureHead(Head):
    """Mixture density network (Gaussian components; exact missing-target densities).

    No component is centred outside the range of the (standardised) training targets, and
    none has an average variance beyond that range squared: ``max_std`` bounds both. A
    component of small weight with a huge spread or a far-away mean costs the likelihood
    nothing and ruins the draws.
    """

    supports_missing = True

    def __init__(
        self, in_dim: int, d: int, hidden: Sequence[int], n_components: int, max_std: float
    ) -> None:
        super().__init__()
        self.bound = float(max_std)
        self.mdn = MixtureDensityLoss(
            n_components, d, "full" if d <= 8 else "diagonal", max_std=max_std
        )
        self.net = mlp(in_dim, hidden, self.mdn.n_outputs)

    def distribution(self, x: Tensor) -> Distribution:
        return self.mdn.distribution(bounded_means(self.mdn, self.net(x), -self.bound, self.bound))


class FlowHead(Head):
    """Conditional neural spline flow on the standardised targets."""

    def __init__(
        self, in_dim: int, d: int, hidden: Sequence[int], bound: float, n_transforms: int
    ) -> None:
        super().__init__()
        context = int(hidden[-1]) if hidden else in_dim
        self.net = mlp(in_dim, hidden[:-1], context) if hidden else nn.Identity()
        self.flow = create_flow_model(d, context, n_transforms=n_transforms, bound=bound)

    def distribution(self, x: Tensor) -> FlowDistribution:
        return FlowDistribution(self.flow, self.net(x))


def masked_energy_score(draws: Tensor, y: Tensor, mask: Optional[Tensor]) -> Tensor:
    r"""Energy score of each row, ``draws [n, m, d]``, ``y [n, d]`` -> ``[n]``.

    .. math::
        \mathrm{ES}_i = \frac1m \sum_j \lVert y_i - g_{ij} \rVert
        - \frac{1}{2m(m-1)} \sum_{j \ne k} \lVert g_{ij} - g_{ik} \rVert,

    unbiased for :math:`\mathbb E\lVert Y' - y\rVert - \tfrac12 \mathbb E\lVert Y' - Y''\rVert`.
    With ``mask`` (``True`` = observed) the unobserved coordinates are set to zero in the
    draws and in ``y``, so the norms run over the observed coordinates of the row only: the
    energy score of the predictive marginal of the observed sub-vector, a proper score for
    that marginal.  A row with nothing observed scores zero.
    """
    if mask is not None:
        m = mask.to(draws.dtype)
        draws, y = draws * m.unsqueeze(1), y * m
    return energy_score(Empirical(draws, sample_dim=1, event_dims=1), y, reduction="none")


class EnergyHead(Head):
    r"""Engression generator :math:`\hat y = g(x, \varepsilon)`, trained by the energy score.

    Gaussian noise :math:`\varepsilon \sim \mathcal N(0, I_k)`, ``k = noise_dim``,
    is concatenated to the standardised features at the input layer (Shen and
    Meinshausen 2024).  The loss is :func:`masked_energy_score` of ``n_draws``
    draws per row, averaged over the rows with at least one observed target.
    There is no density: the predictive has draws only.
    """

    supports_missing = True
    _CHUNK_ELEMS = 1 << 24  # elements of one forward block in ``draw``

    def __init__(
        self, in_dim: int, d: int, hidden: Sequence[int], noise_dim: int, n_draws: int
    ) -> None:
        super().__init__()
        self.d, self.noise_dim, self.n_draws = d, int(noise_dim), int(n_draws)
        self.net = mlp(in_dim + self.noise_dim, hidden, d)
        # Widest activation of one draw (input, hidden layers, output): sets the chunk.
        self._width = in_dim + self.noise_dim + max([d, *(int(h) for h in hidden)])

    def generate(self, x: Tensor, eps: Tensor) -> Tensor:
        """Draws ``[n, s, d]`` for features ``x [n, p]`` and noise ``eps [n, s, k]``."""
        inputs = torch.cat([x.unsqueeze(1).expand(-1, eps.shape[1], -1), eps.to(x)], dim=-1)
        return self.net(inputs)  # type: ignore[no-any-return]

    def _noise(self, x: Tensor, n_draws: int, seed: Optional[int] = None) -> Tensor:
        shape = (x.shape[0], n_draws, self.noise_dim)
        if seed is None:
            return torch.randn(shape, device=x.device, dtype=x.dtype)
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(shape, generator=generator, dtype=x.dtype).to(x.device)

    def draw(self, x: Tensor, n_draws: int) -> Tensor:
        """Draws ``[n, S, d]`` without gradients, in blocks of bounded memory."""
        chunk = max(1, self._CHUNK_ELEMS // max(1, len(x) * self._width))
        with torch.no_grad():
            parts = [
                self.generate(x, self._noise(x, min(chunk, n_draws - start)))
                for start in range(0, n_draws, chunk)
            ]
        return torch.cat(parts, dim=1)

    def predictive(self, x: Tensor) -> JointPredictive:
        return _GeneratedJoint(self, x)

    def _mean_score(self, x: Tensor, y: Tensor, mask: Optional[Tensor], eps: Tensor) -> Tensor:
        """Mean energy score over the rows with an observed target, for given noise."""
        es = masked_energy_score(self.generate(x, eps), y, mask)
        return es.mean() if mask is None else es.sum() / mask.any(-1).sum().clamp_min(1)

    def loss(self, x: Tensor, y: Tensor, mask: Optional[Tensor]) -> Tensor:
        """Mean energy score of the observed targets, ``n_draws`` fresh draws per row."""
        return self._mean_score(x, y, mask, self._noise(x, self.n_draws))

    def validation(
        self, x: Tensor, y: Tensor, mask: Optional[Tensor], seed: int
    ) -> Callable[[], Tensor]:
        eps = self._noise(x, VALIDATION_DRAWS, seed)  # epochs are compared on the same draws
        return lambda: self._mean_score(x, y, mask, eps)

    def row_scores(self, x: Tensor, y: Tensor, mask: Tensor, scale: Tensor, seed: int) -> Tensor:
        """Energy score of each row ``[n]`` in units of ``scale [d]`` (the shift of a
        standardisation cancels), from the noise of ``validation``; ``NaN`` for a row with
        no observed target."""
        with torch.no_grad():
            draws = self.generate(x, self._noise(x, VALIDATION_DRAWS, seed)) * scale
            scores = masked_energy_score(draws, y * scale, mask)
        return torch.where(mask.any(-1), scores, math.nan)


class _GeneratedJoint(JointPredictive):
    """Draws of an energy head, whose network runs on fresh noise at every ``sample``."""

    def __init__(self, head: EnergyHead, x: Tensor) -> None:
        self.x, self.head = x, head
        super().__init__(x.shape[:1], torch.Size((head.d,)))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        return self.head.draw(self.x, shape[:-2].numel()).movedim(1, 0).reshape(shape)


_register(
    _GeneratedJoint,
    lambda d: (("x",), [d.x], d.head),
    lambda c, head: _GeneratedJoint(head, c[0]),
)
