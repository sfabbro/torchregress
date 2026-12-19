"""Online residual correction of predictions from labels that arrive late."""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress._rows import _FIT, RowLog, mark, records_fit, row_keys
from torchregress.calibration.posthoc import _continuous, _mean_var, _target
from torchregress.distributions._affine import _apply, _Map

__all__ = ["DelayedLabelResidualAdapter"]

Prediction = Union[Distribution, Tensor]


class DelayedLabelResidualAdapter:
    r"""Online correction of a model's predictions from labels that arrive late.

    The adapter keeps two exponential moving averages over the labelled batches it has
    seen: the residual :math:`y - \mu` of its input predictions, per target component,
    and the variance inflation, the mean of :math:`(y - \mu - \delta)^2 / \sigma^2`
    where :math:`\delta` is the residual average before the batch (so the first batch is
    measured against the uncorrected model). Calling the adapter on a prediction with
    mean :math:`\mu` returns the law of :math:`\mu + \delta + \sqrt{v}\,(Y - \mu)`: the
    prediction shifted by the residual average and widened about its mean by the
    square root of the inflation :math:`v`. Location-scale families stay in their
    family; a tensor of point predictions is shifted. This is output-space adaptation
    in the spirit of COSA (conformal output-space adaptation).

    ``fit(dist, y)`` starts the averages from one labelled batch, and
    ``update(dist, x=None, y=None)`` folds in another as its labels arrive; ``dist`` is
    the model's prediction for those rows (the adapter's input, not its output). An
    update without labels changes nothing, and until labels arrive the adapter returns
    its input unchanged, so a stream can be predicted from the first batch. The
    variance inflation is learned from distributions only. Predictions lead with their
    rows; the averages run over rows, per remaining axis.

    The rows it learned from are recorded for the calibration-row guard, so that a
    conformal step downstream refuses to reuse them. ``cv=`` on that step cannot refit
    an adapter that has been updated after its fit; give the conformal step rows of
    its own.

    Args:
        ema_beta: Weight of each new batch in the residual average (``1`` keeps the last
            batch only).
        scale_ema_beta: Weight of each new batch in the variance inflation.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.test_time import DelayedLabelResidualAdapter
        >>> model = lambda x: Normal(x.sum(-1), torch.ones(len(x)))
        >>> adapter = DelayedLabelResidualAdapter(ema_beta=1.0)
        >>> x = torch.randn(10, 2)
        >>> _ = adapter.update(model(x), y=x.sum(-1) + 1.0)  # the model was off by 1
        >>> out = adapter(model(x))  # a Normal shifted by 1
        >>> torch.allclose(out.mean, x.sum(-1) + 1.0)
        True
    """

    def __init__(self, *, ema_beta: float = 0.1, scale_ema_beta: float = 0.1) -> None:
        for name, beta in (("ema_beta", ema_beta), ("scale_ema_beta", scale_ema_beta)):
            if not 0.0 < beta <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {beta}")
        self.ema_beta = float(ema_beta)
        self.scale_ema_beta = float(scale_ema_beta)
        self.residual_mean_: Optional[Tensor] = None
        self.variance_inflation_: Optional[Tensor] = None
        self._log = RowLog()

    @property
    def _rows(self) -> tuple[Optional[Tensor], Optional[Tensor]]:
        return self._log.rows

    @records_fit
    def fit(
        self, dist: Prediction, y: Tensor, *, rows: Optional[Tensor] = None
    ) -> DelayedLabelResidualAdapter:
        """Start the averages from one labelled batch: predictions ``dist`` (a
        distribution with a mean and a variance, or point predictions) and targets
        ``y`` of the same shape. ``rows`` are optional integer row ids."""
        self.residual_mean_ = self.variance_inflation_ = None
        self._log = RowLog()
        self._learn(dist, y, rows, "DelayedLabelResidualAdapter.fit")
        return self

    def update(
        self,
        dist: Prediction,
        x: Optional[Tensor] = None,
        y: Optional[Tensor] = None,
        *,
        rows: Optional[Tensor] = None,
    ) -> DelayedLabelResidualAdapter:
        """Fold in a batch whose labels ``y`` have arrived; ``dist`` is the model's
        prediction for those rows. ``x`` is not used. Without ``y`` nothing changes."""
        del x
        if y is None:
            return self
        self._learn(dist, y, rows, "DelayedLabelResidualAdapter.update")
        try:  # its state no longer follows from its fit alone
            setattr(self, _FIT, None)
        except AttributeError:
            pass
        return self

    @torch.no_grad()
    def _learn(self, dist: Prediction, y: Tensor, rows: Optional[Tensor], who: str) -> None:
        if isinstance(dist, Distribution):
            mean, var = _mean_var(dist, who)
            _continuous(dist, who)
            rowless = not dist.batch_shape
        else:
            mean, var = torch.as_tensor(dist), None
            rowless = mean.dim() == 0
        if rowless:
            raise ValueError(f"{who} needs predictions with one row per batch element")
        target = _target(y, mean, who).to(mean.dtype)
        error = target - mean
        previous = self.residual_mean_
        if var is not None:
            # Measured against the correction in place before this batch (zero at
            # first): centring on the batch's own mean would deflate the inflation.
            shift = previous if previous is not None else torch.zeros_like(error[0])
            z2 = ((error - shift.to(error)) / var.sqrt().clamp(min=1e-8)).square().mean(0)
            inflation = self.variance_inflation_
            if inflation is not None:
                z2 = (1.0 - self.scale_ema_beta) * inflation.to(z2) + self.scale_ema_beta * z2
            self.variance_inflation_ = z2.clamp(min=1e-5)
        residual, beta = error.mean(0), self.ema_beta
        if previous is not None:
            residual = (1.0 - beta) * previous.to(residual) + beta * residual
        self.residual_mean_ = residual
        self._log.add(*row_keys(dist, target, rows))

    def __call__(self, dist: Prediction) -> Prediction:
        """The prediction corrected by the current averages: a distribution shifted
        and widened about its mean, or point predictions shifted."""
        delta = self.residual_mean_
        if not isinstance(dist, Distribution):
            point = torch.as_tensor(dist)
            out = point if delta is None else point + delta.to(point)
            return mark(out.clone() if out is point else out, point, self)
        mean, _ = _mean_var(dist, "DelayedLabelResidualAdapter")
        _continuous(dist, "DelayedLabelResidualAdapter")
        if delta is None:
            return mark(_apply(dist, _Map()), dist, self)
        inflation = self.variance_inflation_
        k = 1.0 if inflation is None else inflation.to(mean).sqrt()
        return mark(_apply(dist, _Map(center=mean, k=k, delta=delta.to(mean))), dist, self)
