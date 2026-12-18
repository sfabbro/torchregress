"""Causal streaming evaluation of test-time adaptation for regression."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Optional, Sequence, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions.intervals import interval

__all__ = ["CausalTTAHarness"]

Stream = Union[Tensor, Sequence[Any], Any]


class CausalTTAHarness:
    """Causal streaming evaluation of a test-time adapter.

    The stream arrives in batches. For each batch the harness first predicts,
    ``adapter(model(x))``, and scores the prediction against the batch's labels; then
    the adapter learns, from the batch's predictions at once,
    ``adapter.update(model(x), x=x)``, and from its labels ``delay`` batches later,
    ``adapter.update(model(x), x=x, y=y)``. ``model(x)`` is the prediction the adapter
    takes, so the adapter can be any post-hoc object: a fitted calibrator or conformal
    predictor, which has no ``update``, is scored as it is, and ``adapter=None``
    scores the model itself.

    Scores, pooled over the stream (and over target components): ``RMSE`` and ``MAE``
    of the predictive mean, the ``coverage``, ``mean_width`` and ``winkler_score``
    (interval score) of the central ``1 - alpha`` interval, and ``NLL``, the mean
    negative log density per row, when the predictions have one.

    Args:
        delay: Batches between a batch's prediction and the arrival of its labels:
            ``0`` delivers them right after the batch is predicted; ``None`` or a
            negative value never delivers labels (unlabelled adaptation).
        alpha: Miscoverage rate of the scored interval.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.test_time import CausalTTAHarness, DelayedLabelResidualAdapter
        >>> model = lambda x: Normal(x.sum(-1), torch.ones(len(x)))
        >>> x = torch.randn(200, 2)
        >>> y = x.sum(-1) + 1.0  # the model is off by 1
        >>> harness = CausalTTAHarness(delay=1, alpha=0.1)
        >>> static = harness.evaluate(model, x, y, batch_size=20)
        >>> adapted = harness.evaluate(
        ...     model, x, y, adapter=DelayedLabelResidualAdapter(ema_beta=0.5), batch_size=20
        ... )
        >>> adapted["RMSE"] < static["RMSE"]
        True
    """

    def __init__(self, *, delay: Optional[int] = 0, alpha: float = 0.1) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.delay = delay
        self.alpha = float(alpha)

    @staticmethod
    def _batches(stream_x: Stream, stream_y: Stream, batch_size: int) -> list[tuple[Any, Any]]:
        if isinstance(stream_x, (list, tuple)):
            if not isinstance(stream_y, (list, tuple)) or len(stream_y) != len(stream_x):
                raise TypeError("stream_y must be a list of batches like stream_x")
            return [(torch.as_tensor(x), torch.as_tensor(y)) for x, y in zip(stream_x, stream_y)]
        if isinstance(stream_y, (list, tuple)):
            raise TypeError("stream_y cannot be a list of batches when stream_x is not")
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        xs, ys = torch.as_tensor(stream_x), torch.as_tensor(stream_y)
        if len(xs) != len(ys):
            raise ValueError(f"stream_x has {len(xs)} rows and stream_y {len(ys)}")
        return [
            (xs[s : s + batch_size], ys[s : s + batch_size]) for s in range(0, len(xs), batch_size)
        ]

    def evaluate(
        self,
        model: Callable[[Tensor], Distribution],
        stream_x: Stream,
        stream_y: Stream,
        *,
        adapter: Any = None,
        batch_size: int = 1,
    ) -> dict[str, float]:
        """Run the stream and return the pooled scores.

        Args:
            model: Maps a batch of inputs to its prediction, a distribution with one
                row per input (the input of ``adapter``).
            stream_x: Inputs, cut into batches of ``batch_size`` rows, or a list of
                batches.
            stream_y: Targets, the same way (``batch_shape + event_shape`` of the
                predictions, batch by batch).
            adapter: A post-hoc object called on each prediction, with an optional
                ``update(dist, x=None, y=None)``. ``None`` scores the model itself.
            batch_size: Rows per batch when the stream is not a list of batches.
        """
        learns = adapter is not None and callable(getattr(adapter, "update", None))
        delay = self.delay if self.delay is not None and self.delay >= 0 else None
        waiting: deque[tuple[Distribution, Any, Any]] = deque()
        errors: list[Tensor] = []
        lowers: list[Tensor] = []
        uppers: list[Tensor] = []
        targets: list[Tensor] = []
        nll: Optional[list[Tensor]] = []
        for x, y in self._batches(stream_x, stream_y, batch_size):
            with torch.no_grad():
                dist = model(x)
                out = dist if adapter is None else adapter(dist)
                try:
                    mean = out.mean
                except NotImplementedError as err:
                    raise TypeError(
                        f"CausalTTAHarness scores the predictive mean; {type(out).__name__} "
                        "has none"
                    ) from err
                target = y.to(device=mean.device, dtype=mean.dtype)
                lo, hi = interval(out, self.alpha)
                errors.append((mean - target).reshape(-1))
                lowers.append(lo.reshape(-1))
                uppers.append(hi.reshape(-1))
                targets.append(target.reshape(-1))
                if nll is not None:
                    try:
                        nll.append(-out.log_prob(target).reshape(-1))
                    except NotImplementedError:
                        nll = None
            if learns:
                adapter.update(dist, x=x)
                if delay is not None:
                    waiting.append((dist, x, y))
                    if len(waiting) > delay:
                        old, x_old, y_old = waiting.popleft()
                        adapter.update(old, x=x_old, y=y_old)
        return self._scores(errors, lowers, uppers, targets, nll)

    def _scores(
        self,
        errors: list[Tensor],
        lowers: list[Tensor],
        uppers: list[Tensor],
        targets: list[Tensor],
        nll: Optional[list[Tensor]],
    ) -> dict[str, float]:
        if not errors:
            raise ValueError("the stream is empty")
        err, lo, hi, y = (torch.cat(v) for v in (errors, lowers, uppers, targets))
        width = hi - lo
        miss = (lo - y).clamp(min=0.0) + (y - hi).clamp(min=0.0)
        scores = {
            "RMSE": float(err.square().mean().sqrt()),
            "MAE": float(err.abs().mean()),
            "coverage": float(((y >= lo) & (y <= hi)).to(err.dtype).mean()),
            "mean_width": float(width.mean()),
            "winkler_score": float((width + (2.0 / self.alpha) * miss).mean()),
        }
        if nll:
            scores["NLL"] = float(torch.cat(nll).mean())
        return scores
