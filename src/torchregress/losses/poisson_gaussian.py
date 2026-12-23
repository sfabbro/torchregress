"""Counts read out with Gaussian noise: the photon-counting detector likelihood."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

from ..utils.reduction import effective_weights
from ..utils.validation import validate_positive
from ._poisson_gaussian_kernel import poisson_gaussian_nll
from .base import BaseLoss

__all__ = ["PoissonGaussianLoss"]


class PoissonGaussianLoss(BaseLoss):
    r"""Negative log likelihood of a Poisson count read out with Gaussian noise.

    The expected count :math:`\lambda` is the prediction; the detector returns

    .. math::

        y = g K + b + \varepsilon, \qquad K \sim \mathrm{Poisson}(\lambda), \quad
        \varepsilon \sim \mathcal N(0, \sigma^2),

    so the loss is minus the log of the convolution

    .. math::

        p(y) = \sum_{k=0}^{\infty} \mathrm{Poisson}(k; \lambda)\;
               \mathcal N(y;\, g k + b,\, \sigma^2) .

    Use it for shot noise plus read noise: CCD and CMOS images, photon counting,
    microscopy. ``y`` is in output units, so it may be fractional or negative. At high counts
    the law tends to :math:`\mathcal N(g\lambda + b,\, g^2\lambda + \sigma^2)`.

    The sum runs over the counts within ``tail_sigma`` standard deviations of both the
    Poisson law and the posterior of the count given ``y``, in blocks of bounded memory.
    First derivatives are exact posterior moments.

    Args:
        gain: Output units per count :math:`g > 0`.
        offset: Bias level :math:`b`, in output units.
        read_noise_variance: :math:`\sigma^2 > 0`, in output units squared.
        learn_gain: Train the gain, starting from ``gain``.
        learn_offset: Train the offset, starting from ``offset``.
        learn_read_noise: Train the read-noise variance.
        log_input: ``y_pred`` is :math:`\log \lambda` instead of :math:`\lambda`.
        tail_sigma: Radius of the summed counts, in standard deviations.
        max_terms: Largest number of counts summed for one entry. Wider windows raise an
            error: use the Gaussian limit there.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` and ``target`` have the same shape. ``gain``, ``offset`` and
        ``read_noise_variance`` can also be given per call, as tensors that broadcast to
        ``target`` (calibration maps); they replace the values of the module.

    Example:
        >>> import torch
        >>> from torchregress.losses import PoissonGaussianLoss
        >>> loss_fn = PoissonGaussianLoss(gain=2.0, offset=100.0, read_noise_variance=9.0)
        >>> expected_count = torch.tensor([3.0, 40.0])
        >>> loss_fn(expected_count, torch.tensor([104.5, 181.0]))
        tensor(2.9738)

    Reference:
        Snyder, Hammoud & White (1993), "Image recovery from data acquired with a
        charge-coupled-device camera", JOSA A 10, 1014-1023.
    """

    proper = True

    def __init__(
        self,
        gain: float = 1.0,
        offset: float = 0.0,
        read_noise_variance: float = 1.0,
        *,
        learn_gain: bool = False,
        learn_offset: bool = False,
        learn_read_noise: bool = False,
        log_input: bool = False,
        tail_sigma: float = 12.0,
        max_terms: int = 4096,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        log_gain = math.log(validate_positive(float(gain), "gain"))
        log_var = math.log(validate_positive(float(read_noise_variance), "read_noise_variance"))
        # Fixed values stay Python floats: exact in float64 and free of any device.
        self.log_gain: Union[Tensor, float] = log_gain
        self.offset: Union[Tensor, float] = float(offset)
        self.log_read_noise_variance: Union[Tensor, float] = log_var
        if learn_gain:
            self.log_gain = nn.Parameter(torch.tensor(log_gain))
        if learn_offset:
            self.offset = nn.Parameter(torch.tensor(float(offset)))
        if learn_read_noise:
            self.log_read_noise_variance = nn.Parameter(torch.tensor(log_var))
        self.log_input = log_input
        self.tail_sigma = float(tail_sigma)
        self.max_terms = int(max_terms)

    @staticmethod
    def _exp(value: Union[Tensor, float], like: Tensor) -> Tensor:
        return torch.as_tensor(value, dtype=like.dtype, device=like.device).exp()

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        *,
        gain: Optional[Tensor] = None,
        offset: Optional[Tensor] = None,
        read_noise_variance: Optional[Tensor] = None,
    ) -> Tensor:
        y_pred = self._outputs(y_pred)
        target = self._observed_target(y_pred, target, mask)
        if mask is not None:
            y_pred = torch.where(effective_weights(y_pred, mask) > 0, y_pred, 1.0)
        nll = poisson_gaussian_nll(
            target,
            y_pred.exp() if self.log_input else y_pred,
            self._exp(self.log_read_noise_variance, target)
            if read_noise_variance is None
            else read_noise_variance,
            self._exp(self.log_gain, target) if gain is None else gain,
            self.offset if offset is None else offset,
            tail_sigma=self.tail_sigma,
            max_terms=self.max_terms,
        )
        return self._reduce(nll, mask, weights)
