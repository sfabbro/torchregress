"""A new predictive variance, from the errors on held-out rows."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal, StudentT

from .._predictions import continuous, mean_and_variance, target_like
from .._rows import mark, not_fitted, records_fit, row_keys
from ..distributions._affine import scale_about
from ..utils.numerics import median, to_f64

__all__ = ["VarianceTemperatureScaler"]


class VarianceTemperatureScaler:
    r"""Rescales the predictive variance to the errors of held-out rows.

    A prediction with mean :math:`\mu` and variance :math:`v` gets the variance :math:`T v`, and
    keeps its mean and its shape: a ``Normal`` stays a ``Normal``, and any other distribution is
    stretched about its mean. The temperature maximizes the Gaussian likelihood of the
    calibration targets, which gives

    .. math::
        T = \frac{1}{n} \sum_{i=1}^n \frac{(y_i - \mu_i)^2}{v_i} .

    One number cannot repair every error model. The options add parameters to the variance,

    .. math::
        v' = T\, v_0 \Bigl(\frac{v}{v_0}\Bigr)^{1 + c} + f ,

    with :math:`v_0` the median variance of the calibration rows, and are fitted together with
    :math:`T` by maximum likelihood.

    Args:
        floor: Fit :math:`f \ge 0`, an error that the prediction leaves out for every row, such
            as a systematic one. Without it the sharpest predictions stay too narrow.
        power: Fit :math:`c`, for a miscalibration that changes steadily with the width:
            :math:`c < 0` widens the sharpest predictions relative to the broadest.
        student_t: Predict a Student t with squared scale :math:`v'` and fitted degrees of
            freedom, for errors with heavier tails than a Gaussian.

    Attributes:
        temperature_, floor_, power_, df_: The fitted :math:`T`, :math:`f` (in squared units of
            the target), :math:`c` and degrees of freedom (``inf`` without ``student_t``).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import VarianceTemperatureScaler
        >>> _ = torch.manual_seed(0)
        >>> mean = torch.randn(5000)
        >>> y = mean + 2.0 * torch.randn(5000)  # the true variance is 4, the model says 1
        >>> cal = VarianceTemperatureScaler().fit(Normal(mean, 1.0), y)
        >>> cal(Normal(torch.zeros(1), 1.0)).variance
        tensor([4.0769])

    References:
        Guo, Pleiss, Sun & Weinberger (2017). On Calibration of Modern Neural Networks. *ICML*.
        https://arxiv.org/abs/1706.04599

        Kuleshov, Fenner & Ermon (2018). Accurate Uncertainties for Deep Learning Using
        Calibrated Regression. *ICML*. https://arxiv.org/abs/1807.00263
    """

    def __init__(
        self, *, floor: bool = False, power: bool = False, student_t: bool = False
    ) -> None:
        self.floor = floor
        self.power = power
        self.student_t = student_t
        self.temperature_: Optional[float] = None
        self.floor_ = 0.0
        self.power_ = 0.0
        self.df_ = math.inf
        self._unit = 1.0  # v0
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: Tensor,
        mask: Optional[Tensor] = None,
        *,
        target_var: Optional[Tensor] = None,
        inlier_prob: Union[float, Tensor, None] = None,
        rows: Optional[Tensor] = None,
    ) -> VarianceTemperatureScaler:
        """Fit on the predictions and targets of held-out rows.

        Args:
            pred: Any distribution with a mean and a variance.
            y: Targets in the shape of ``pred.mean``.
            mask: ``True`` for observed targets.
            target_var: Noise variance of each label. It is added to :math:`v'` in the
                likelihood, so the noise is not attributed to the prediction, which describes
                the noise-free target.
            inlier_prob: Probability that a label is right, a number or one per target. The
                others are uniform over the range of the residuals, so that wrong labels and
                catastrophic failures do not widen every prediction.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        who = "VarianceTemperatureScaler.fit"
        mean, var = mean_and_variance(pred, who)
        shape, device = mean.shape, mean.device
        y = target_like(y, shape, device, who)
        seen = torch.ones(shape, dtype=torch.bool, device=device)
        if mask is not None:
            seen = target_like(mask, shape, device, who).to(torch.bool)
        residual = to_f64((y - mean).detach()[seen])
        v = to_f64(var.detach().expand(shape)[seen])
        if len(residual) < 2 or not bool(torch.isfinite(residual).all()):
            raise ValueError(f"{who} needs at least two targets, all finite; mask missing ones")
        if not bool((torch.isfinite(v) & (v > 0)).all()):
            raise ValueError(f"{who}: every predictive variance must be positive and finite")

        def per_target(value: Union[float, Tensor], name: str) -> Tensor:
            t = torch.as_tensor(value, device=device)
            t = t.expand(shape) if t.dim() == 0 else target_like(t, shape, device, f"{who} {name}")
            t = to_f64(t[seen])
            if not bool((t >= 0).all()) or (name == "inlier_prob" and not bool((t <= 1).all())):
                raise ValueError(f"{name} out of range")
            return t

        unit = float(median(v))  # numbers of order one for the optimizer, whatever the units
        r, log_v = residual / math.sqrt(unit), (v / unit).log()
        noise = (
            v.new_zeros(()) if target_var is None else per_target(target_var, "target_var") / unit
        )
        prior = None if inlier_prob is None else per_target(inlier_prob, "inlier_prob")
        names = ["log_t"] + ["log_f"] * self.floor + ["c"] * self.power
        names += ["log_df"] * self.student_t

        def unpack(theta: Tensor) -> dict[str, Tensor]:
            p = {"log_t": theta[0], "log_f": -theta.new_tensor(math.inf), "c": theta.new_zeros(())}
            return p | dict(zip(names, theta.unbind()))

        def loss(theta: Tensor) -> Tensor:
            p = unpack(theta)
            total = (p["log_t"] + (1.0 + p["c"]) * log_v).exp() + p["log_f"].exp() + noise
            zero, scale = torch.zeros_like(r), total.sqrt()
            law = (
                StudentT(p["log_df"].exp(), zero, scale) if self.student_t else Normal(zero, scale)
            )
            log_p = law.log_prob(r)
            if prior is not None:
                log_q = -(r.max() - r.min()).log()
                log_p = torch.logaddexp(prior.log() + log_p, torch.log1p(-prior) + log_q)
            return -log_p.mean()

        weight = torch.ones_like(r) if prior is None else prior
        start = (weight * ((r.square() - noise).clamp_min(0.0) / log_v.exp())).sum() / weight.sum()
        first = {"log_t": float(start.clamp_min(1e-6).log()), "log_f": -1.0, "c": 0.0}
        theta = r.new_tensor([first.get(name, math.log(10.0)) for name in names])
        if names != ["log_t"] or target_var is not None or prior is not None:
            theta = _minimize(loss, theta)
        elif float(start) > 0:
            theta = start.log().reshape(1)
        fitted = unpack(theta)
        self.temperature_ = float(fitted["log_t"].exp())
        self.floor_ = float(fitted["log_f"].exp()) * unit
        self.power_, self._unit = float(fitted["c"]), unit
        self.df_ = min(float(fitted["log_df"].exp()), 1e6) if self.student_t else math.inf
        self._rows = row_keys(pred, y, rows)
        return self

    def __call__(self, pred: Distribution) -> Distribution:
        """The prediction with its new variance."""
        if self.temperature_ is None:
            raise not_fitted(self)
        who = "VarianceTemperatureScaler"
        continuous(pred, who)
        mean, var = mean_and_variance(pred, who)
        new = self.temperature_ * var * (var / self._unit) ** self.power_ + self.floor_
        base = pred.base_dist if isinstance(pred, Independent) else pred
        if type(base) is not Normal and not self.student_t:
            ratio = (new / var.clamp_min(torch.finfo(var.dtype).tiny)).sqrt()
            return mark(scale_about(pred, mean, ratio), pred, self)
        scale = new.clamp_min(torch.finfo(var.dtype).tiny).sqrt()
        out: Distribution = Normal(mean, scale, validate_args=False)
        if self.student_t:
            out = StudentT(torch.full_like(mean, self.df_), mean, scale, validate_args=False)
        if pred.event_shape:
            out = Independent(out, len(pred.event_shape), validate_args=False)
        return mark(out, pred, self)


def _minimize(loss, start: Tensor) -> Tensor:  # type: ignore[no-untyped-def]
    theta = start.clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [theta],
        max_iter=500,
        tolerance_grad=1e-9,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        value = loss(theta)
        (theta.grad,) = torch.autograd.grad(value, [theta])
        return value.detach()

    with torch.enable_grad():
        optimizer.step(closure)  # type: ignore[no-untyped-call]
    return theta.detach()
