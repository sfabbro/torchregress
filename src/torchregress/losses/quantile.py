"""Quantile and expectile losses: ``[..., Q]`` outputs, one level per entry of the last axis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor

from ..distributions.empirical import QuantileDistribution
from ..utils.numerics import pinball
from ..utils.validation import validate_positive
from .base import BaseLoss

__all__ = ["AdaptiveQuantileLoss", "MultiExpectileLoss", "MultiQuantileLoss"]

Levels = Union[int, Sequence[float], Tensor]


def _checked_levels(levels: Levels, name: str) -> Tensor:
    if isinstance(levels, int):
        levels = torch.arange(1, levels + 1) / (levels + 1)
    out = torch.as_tensor(levels, dtype=torch.get_default_dtype()).reshape(-1)
    if out.numel() == 0 or not bool(((out > 0) & (out < 1)).all() & (out.diff() > 0).all()):
        raise ValueError(f"{name} must be strictly increasing inside (0, 1), got {out.tolist()}")
    return out


class _LevelLoss(BaseLoss):
    """Mean loss over levels, plus a penalty on outputs that decrease from level to level."""

    proper = True
    _parameter_axes = 1

    def __init__(self, crossing_penalty: float, reduction: str) -> None:
        super().__init__(reduction)
        self.crossing_penalty = float(
            validate_positive(crossing_penalty, "crossing_penalty", allow_zero=True)
        )

    def _with_penalty(self, loss: Tensor, y_pred: Tensor) -> Tensor:
        if not self.crossing_penalty:
            return loss
        return loss + self.crossing_penalty * F.relu(-y_pred.diff(dim=-1)).sum(-1)


class MultiQuantileLoss(_LevelLoss):
    r"""Pinball loss of one or several quantiles.

    For predicted quantiles :math:`q_1, \dots, q_Q` at levels :math:`\tau_k`,

    .. math::

        \ell = \frac{1}{Q} \sum_{k=1}^{Q} \max\{\tau_k (y - q_k),\, (\tau_k - 1)(y - q_k)\}
            + \lambda \sum_{k=1}^{Q-1} (q_k - q_{k+1})_+ .

    The first term is minimised by the conditional quantiles; with many equally spaced
    levels, twice its value approaches the CRPS. The second penalises crossed quantiles.

    Args:
        quantiles: Strictly increasing levels :math:`\tau_k \in (0, 1)`, or their number
            :math:`Q` for :math:`\tau_k = k / (Q + 1)`. Default: 0.05, 0.10, ..., 0.95.
        crossing_penalty: :math:`\lambda \ge 0`. :meth:`distribution` sorts the quantiles,
            so crossings never reach a prediction; the penalty discourages them in training.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., Q]`` and ``target`` ``[...]``: ``[N, Q]`` for one target,
        ``[N, D, Q]`` for ``D`` targets.

    Example:
        >>> import torch
        >>> from torchregress.losses import MultiQuantileLoss
        >>> loss_fn = MultiQuantileLoss([0.1, 0.5, 0.9])
        >>> y_pred = torch.tensor([[-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
        >>> loss_fn(y_pred, torch.tensor([0.0, 3.0]))
        tensor(0.4000)
        >>> loss_fn.distribution(y_pred).icdf(torch.tensor(0.5))
        tensor([0., 1.])

    Reference:
        Koenker & Bassett (1978), "Regression Quantiles", Econometrica 46, 33-50.
    """

    quantiles: Tensor

    def __init__(
        self, quantiles: Levels = 19, crossing_penalty: float = 0.0, reduction: str = "mean"
    ) -> None:
        super().__init__(crossing_penalty, reduction)
        self.register_buffer("quantiles", _checked_levels(quantiles, "quantiles"))
        self.n_outputs = self.quantiles.numel()

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        loss = pinball(y_pred, target.unsqueeze(-1), self.quantiles).mean(-1)
        return self._with_penalty(loss, y_pred)

    def distribution(self, y_pred: Tensor) -> QuantileDistribution:
        """The predictive distribution through the predicted quantiles (two or more)."""
        y_pred = self._outputs(y_pred)
        return QuantileDistribution(self.quantiles, y_pred, validate_args=False)


class MultiExpectileLoss(_LevelLoss):
    r"""Asymmetric squared error of one or several expectiles.

    For predicted expectiles :math:`e_1, \dots, e_K` at levels :math:`\tau_k`,

    .. math::

        \ell = \frac{1}{K} \sum_{k=1}^{K} \bigl|\tau_k - \mathbb 1\{y < e_k\}\bigr| (y - e_k)^2
            + \lambda \sum_{k=1}^{K-1} (e_k - e_{k+1})_+ .

    The 0.5 expectile is the mean. Expectiles react to the size of the tail errors, where
    quantiles only count them, and they are the one coherent and elicitable risk measure.

    Args:
        expectiles: Strictly increasing levels :math:`\tau_k \in (0, 1)`, or their number, as in
            :class:`MultiQuantileLoss`. Default: 0.05, 0.10, ..., 0.95.
        crossing_penalty: :math:`\lambda \ge 0`, the weight of the crossing penalty.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., K]`` and ``target`` ``[...]``, as in :class:`MultiQuantileLoss`.

    Example:
        >>> import torch
        >>> from torchregress.losses import MultiExpectileLoss
        >>> loss_fn = MultiExpectileLoss([0.1, 0.5, 0.9])
        >>> loss_fn(torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([2.0]))
        tensor(0.0667)

    Reference:
        Newey & Powell (1987), "Asymmetric Least Squares Estimation and Testing",
        Econometrica 55, 819-847.
    """

    expectiles: Tensor

    def __init__(
        self, expectiles: Levels = 19, crossing_penalty: float = 0.0, reduction: str = "mean"
    ) -> None:
        super().__init__(crossing_penalty, reduction)
        self.register_buffer("expectiles", _checked_levels(expectiles, "expectiles"))
        self.n_outputs = self.expectiles.numel()

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        residual = target.unsqueeze(-1) - y_pred
        tau = self.expectiles.to(y_pred)
        weight = torch.where(residual < 0, 1.0 - tau, tau)
        return self._with_penalty((weight * residual.square()).mean(-1), y_pred)


class AdaptiveQuantileLoss(BaseLoss):
    r"""Adaptive quantile regression (AdaQR): pinball loss with learned target smoothing.

    The model predicts ``Q`` quantiles :math:`q_1 \le \dots \le q_Q` at levels
    :math:`\tau_i` plus one extra output that sets a per-input smoothing scale
    :math:`\sigma_\ell(x)`. The observed target is replaced by the Gaussian
    :math:`\mathcal N(y, \sigma_\ell^2)` and the loss is half the squared energy
    distance between the predicted quantile distribution :math:`F` and that Gaussian,
    plus a penalty on the scale (Rudenko et al. 2026, eq. 1):

    .. math::

        \ell = \frac{1}{Q}\sum_{i=1}^{Q}\Big[(q_i - y)\big(2\Phi(z_i) - 1\big)
            + 2\sigma_\ell\,\varphi(z_i) + (2\tau_i - 1)(y - q_i)\Big]
            - \frac{\sigma_\ell}{\sqrt{\pi}} + \lambda\,\sigma_\ell,
        \qquad z_i = \frac{q_i - y}{\sigma_\ell}.

    As :math:`\sigma_\ell \to 0` the loss is twice :class:`MultiQuantileLoss`. Larger
    :math:`\sigma_\ell` makes the quantile updates less sensitive to single labels,
    and under Gaussian noise the optimal :math:`\sigma_\ell^2` is proportional to
    :math:`\operatorname{Var}[y \mid x]` (the paper's Proposition 1). The aim is to
    slow overfitting in noisy regions while quiet regions keep learning, so that one
    early-stopping epoch suits both. The scale is only used in training; the paper's point
    prediction is the mean of the predicted quantiles, ``y_pred[..., :-1].mean(-1)``.

    Args:
        quantiles: Ascending quantile levels, or an integer ``Q`` for the ``Q``
            equally spaced levels ``(i - 1/2) / Q``. The paper uses 999 levels from
            0.001 to 0.999.
        scale_penalty: :math:`\lambda \ge 0`. The authors' code tunes
            ``regularizer = 1 - lambda * sqrt(pi)`` instead; their tuned values span
            about 0.01 to 0.7, i.e. :math:`\lambda` from about 0.17 to 0.56.
        scale_offset: Added to the raw scale output before
            :math:`\sigma_\ell = |a(x) + b_0| + \epsilon`, so that a head
            initialised near zero starts at :math:`\sigma_\ell \approx b_0` (the
            paper starts at 0.5, in standardised target units).
        min_scale: :math:`\epsilon`, the floor of :math:`\sigma_\ell`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., Q + 1]``: the quantiles, then the raw scale. ``target`` is
        ``[...]``, as in :class:`MultiQuantileLoss`.

    Example:
        >>> import torch
        >>> from torchregress.losses import AdaptiveQuantileLoss
        >>> loss_fn = AdaptiveQuantileLoss(quantiles=3, scale_penalty=0.4)
        >>> y_pred = torch.tensor([[-1.0, 0.0, 1.0, 0.0]])  # 3 quantiles + raw scale
        >>> loss_fn(y_pred, torch.tensor([0.2]))
        tensor(0.2923)
        >>> loss_fn.distribution(y_pred).icdf(torch.tensor(0.5))
        tensor([0.])

    Reference:
        Rudenko et al. (2026), arXiv:2610.13909.
    """

    proper = False  # fits the quantiles of a smoothed target
    _parameter_axes = 1
    quantiles: Tensor

    def __init__(
        self,
        quantiles: Union[int, Levels] = 99,
        scale_penalty: float = 0.4,
        scale_offset: float = 0.5,
        min_scale: float = 1e-5,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if isinstance(quantiles, int):
            quantiles = (torch.arange(quantiles) + 0.5) / max(quantiles, 1)
        self.register_buffer("quantiles", _checked_levels(quantiles, "quantiles"))
        self.n_outputs = self.quantiles.numel() + 1
        self.scale_penalty = float(validate_positive(scale_penalty, "scale_penalty", True))
        self.scale_offset = float(scale_offset)
        self.min_scale = float(validate_positive(min_scale, "min_scale"))

    def _split(self, y_pred: Tensor) -> tuple[Tensor, Tensor]:
        """Quantiles ``[..., Q]`` and smoothing scale ``[...]`` of a network output."""
        y_pred = self._outputs(y_pred)
        return y_pred[..., :-1], (y_pred[..., -1] + self.scale_offset).abs() + self.min_scale

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        q, sigma = self._split(y_pred)
        err = q - target.unsqueeze(-1)
        z = err / sigma.unsqueeze(-1)
        smoothed_abs = err * torch.erf(z / math.sqrt(2.0)) + sigma.unsqueeze(-1) * math.sqrt(
            2.0 / math.pi
        ) * torch.exp(-0.5 * z.square())
        per_level = smoothed_abs - (2.0 * self.quantiles.to(q) - 1.0) * err
        return per_level.mean(-1) + (self.scale_penalty - 1.0 / math.sqrt(math.pi)) * sigma

    def distribution(self, y_pred: Tensor) -> QuantileDistribution:
        """The predictive distribution through the predicted quantiles."""
        return QuantileDistribution(self.quantiles, self._split(y_pred)[0], validate_args=False)
