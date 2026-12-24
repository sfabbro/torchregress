"""Regression with rare target values: density weights and the balanced MSE."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils.validation import validate_positive
from .base import BaseLoss

__all__ = ["BalancedMSELoss", "DensityWeights"]


class DensityWeights(nn.Module):
    r"""Sample weights that rise where the training targets are rare.

    With :math:`\hat p` a Gaussian kernel density estimate of the training targets,

    .. math::

        w(y) = c\, \hat p(y)^{-s}, \qquad c \text{ such that } w \text{ averages 1 over the
        training targets.}

    Pass the result as the ``weights`` of any loss. The weights change what the loss is
    minimised by: a likelihood then fits :math:`p_w(y \mid x) \propto w(y)\, p(y \mid x)`
    instead of :math:`p(y \mid x)`, which helps the tails and breaks calibration, so
    recalibrate on unweighted data afterwards.

    Args:
        strength: Exponent :math:`s \ge 0`: 0 gives equal weights, 1 inverse density,
            0.5 the milder inverse square root.
        bandwidth: Kernel width in target units; ``None`` takes Silverman's rule.

    Shapes:
        Targets are ``[N]`` or ``[N, 1]``, and the weights have the same shape. Entries that
        are not finite are ignored by :meth:`fit` and get weight 1. Targets outside the
        training range get the weight of the nearest end of the range.

    Example:
        >>> import torch
        >>> from torchregress.losses import DensityWeights, WeightedMSELoss
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(2000).exp()  # long upper tail
        >>> balance = DensityWeights(strength=0.5).fit(y)
        >>> balance(torch.tensor([1.0, 10.0])).round(decimals=1)
        tensor([0.6000, 4.4000])
        >>> round(balance(y).mean().item(), 3)
        1.0
        >>> WeightedMSELoss()(torch.ones(2000), y, weights=balance(y)).shape
        torch.Size([])

    Reference:
        Yang et al. (2021), "Delving into Deep Imbalanced Regression", ICML,
        arXiv:2102.09554 (label distribution smoothing). Steininger et al. (2021),
        "Density-based weighting for imbalanced regression", Machine Learning 110,
        2187-2211.
    """

    grid: Tensor
    log_weights: Tensor

    def __init__(self, strength: float = 1.0, bandwidth: Optional[float] = None) -> None:
        super().__init__()
        self.strength = float(validate_positive(strength, "strength", allow_zero=True))
        self.bandwidth = (
            None if bandwidth is None else float(validate_positive(bandwidth, "bandwidth"))
        )
        self.register_buffer("grid", torch.linspace(0.0, 1.0, 512))
        self.register_buffer("log_weights", torch.zeros(0))

    @staticmethod
    def _scalar(y: Tensor) -> Tensor:
        if y.dim() == 2 and y.shape[1] == 1:
            return y[:, 0]
        if y.dim() != 1:
            raise ValueError(
                f"density weights need scalar targets [N] or [N, 1], got {tuple(y.shape)}"
            )
        return y

    def fit(self, y: Tensor) -> DensityWeights:
        """Estimate the density of the training targets ``y`` and return ``self``."""
        y, device = self._scalar(y.detach()), self.grid.device
        double = y.dtype == torch.float64 and device.type != "mps"  # the digits of a date
        y = y[y.isfinite()].to(device, torch.float64 if double else torch.float32)
        if y.numel() < 2 or y.min() == y.max():
            raise ValueError("fit needs at least two different finite targets")
        width = self.bandwidth
        if width is None:
            quartiles = torch.quantile(
                y[torch.linspace(0, y.numel() - 1, min(y.numel(), 100_000)).long()],
                y.new_tensor([0.25, 0.75]),
            )
            spread = min(y.std().item(), (quartiles[1] - quartiles[0]).item() / 1.349)
            width = 0.9 * (spread or y.std().item()) * y.numel() ** -0.2
        # Linear binning on a grid, then one 512 x 512 smoothing: the cost does not grow
        # with N^2 as it does for the exact estimate.
        ends = y.min().item(), y.max().item()
        self.grid = torch.linspace(*ends, 512, dtype=y.dtype, device=y.device)
        low, fraction = self._cell(y)
        mass = torch.zeros_like(self.grid)
        mass.index_add_(0, low, 1.0 - fraction).index_add_(0, low + 1, fraction)
        z = (self.grid[:, None] - self.grid[None, :]) / width
        log_density = torch.logsumexp(-0.5 * z.square() + mass.log(), dim=1)
        self.log_weights = -self.strength * log_density
        self.log_weights = self.log_weights - self(y).mean().log()
        return self

    def _cell(self, y: Tensor) -> tuple[Tensor, Tensor]:
        """Index of the grid point below each value, and the fraction of the way to the next."""
        step = (self.grid[-1] - self.grid[0]) / (self.grid.numel() - 1)
        position = ((y - self.grid[0]) / step).clamp(0.0, self.grid.numel() - 1.0)
        low = position.floor().clamp(max=self.grid.numel() - 2.0)
        return low.long(), position - low

    def forward(self, y: Tensor) -> Tensor:
        """Weight of each target."""
        if not self.log_weights.numel():
            raise RuntimeError("call fit(y) with the training targets first")
        values = self._scalar(y).to(self.grid)
        finite = values.isfinite()
        low, fraction = self._cell(torch.where(finite, values, self.grid[0]))
        log_w = torch.lerp(self.log_weights[low], self.log_weights[low + 1], fraction)
        return torch.where(finite, log_w.exp(), 1.0).to(y.device, y.dtype).reshape(y.shape)

    def extra_repr(self) -> str:
        return f"strength={self.strength}, bandwidth={self.bandwidth}"


class BalancedMSELoss(BaseLoss):
    r"""Balanced MSE: regression trained as if every target value were equally common.

    Squared error is the Gaussian likelihood of :math:`p(y \mid x)`, which inherits the
    training density of the targets. Balanced MSE divides that density out, estimated from
    the targets of the batch :math:`\mathcal B`:

    .. math::

        \ell_i = -2\sigma^2 \log \frac{\exp\left(-\|\hat y_i - y_i\|^2 / 2\sigma^2\right)}
            {\sum_{j \in \mathcal B} \exp\left(-\|\hat y_i - y_j\|^2 / 2\sigma^2\right)} .

    The prediction is then the mean of :math:`p(y \mid x)` as if every target value from
    :math:`-\infty` to :math:`\infty` were equally common. For targets that stop at known ends
    :math:`a` and :math:`b`, take the mean of the law cut there,
    ``truncate(Normal(y_pred, loss_fn.sigma), a, b).mean``: it matters where :math:`\sigma` is
    not small against :math:`b - a`.

    Use it when the test targets are balanced; for test data distributed like the training
    data, plain MSE is the right loss. Batches need enough rows to represent the target
    density.

    Args:
        sigma: Noise scale :math:`\sigma` in target units, the standard deviation of
            :math:`y` around the prediction.
        learn_sigma: Train :math:`\sigma` with the model, starting from ``sigma``. Give the
            optimiser ``loss_fn.parameters()`` as well.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` and ``target`` are ``[N]``, or ``[N, D]`` for a joint target; the loss has
        one value per row. ``mask`` drops whole rows, also from the sum over the batch.

    Example:
        >>> import torch
        >>> from torchregress.losses import BalancedMSELoss
        >>> y = torch.tensor([0.0, 0.1, 0.2, 1.0])  # the last target is rare
        >>> BalancedMSELoss(sigma=0.5, reduction="none")(y, y)
        tensor([0.5557, 0.5750, 0.5787, 0.2385])

    Reference:
        Ren et al. (2022), "Balanced MSE for Imbalanced Visual Regression", CVPR,
        arXiv:2203.16427 (batch-based Monte Carlo form).
    """

    def __init__(
        self, sigma: float = 1.0, learn_sigma: bool = False, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        log_sigma = torch.tensor(math.log(validate_positive(sigma, "sigma")))
        self.log_sigma = nn.Parameter(log_sigma, requires_grad=learn_sigma)

    @property
    def sigma(self) -> Tensor:
        """The noise scale, trained or fixed."""
        return self.log_sigma.exp()

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        y_pred = self._outputs(y_pred)
        target = self._observed_target(y_pred, target, mask)
        rows = torch.ones(len(target), dtype=torch.bool, device=target.device)
        if mask is not None:
            rows = mask.to(rows).reshape(len(target), -1).all(-1)
        two_var = 2.0 * (2.0 * self.log_sigma).exp().to(y_pred)
        pred, y = y_pred.reshape(len(target), -1), target.reshape(len(target), -1)
        logits = -(pred[:, None] - y[None, :]).square().sum(-1) / two_var
        # A dropped row leaves every sum over the batch, but keeps its own term finite.
        itself = torch.eye(len(target), dtype=torch.bool, device=target.device)
        logits = logits.masked_fill(~rows & ~itself, -math.inf)
        labels = torch.arange(len(target), device=target.device)
        loss = F.cross_entropy(logits, labels, reduction="none") * two_var.detach()
        return self._reduce(loss, rows if mask is not None else None, weights)

    def extra_repr(self) -> str:
        return f"sigma={self.sigma.item():.4g}, {super().extra_repr()}"
