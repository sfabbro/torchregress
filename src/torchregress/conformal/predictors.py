"""The conformal predictors: intervals, density level sets, and CV+."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional, Self, Union, cast

import torch
from torch import Tensor
from torch.distributions import Distribution

from .. import _predictions as _pred
from .._predictions import Prediction
from .._rows import check_fresh, mark, not_fitted, provenance, records_fit, row_keys
from ..distributions._support import log_density
from ..distributions._univariate import _from_normal_scores, _score_ends
from ..distributions.empirical import Empirical
from ..distributions.intervals import interval
from ..distributions.operators import _per_target, mixture
from ..distributions.pytree import _reference_tensor, tree_map
from ..utils.numerics import traced
from ..utils.validation import as_dist
from . import _crossfit
from . import _outputs as _out
from ._thresholds import Calibration, rank, rows_needed

__all__ = ["CQR", "CTI", "CVPlus", "DistributionalConformal", "SplitConformal"]


class _Predictor:
    """What the predictors share: calibration on held-out rows, and the call.

    A predictor says which predictions it takes (:meth:`_shape`), how it scores the targets of
    the calibration rows (:meth:`_scores`), and what it returns at given thresholds
    (:meth:`_output`).
    """

    _cross_fits = False

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.threshold_: Optional[Tensor] = None
        self.groups_: Optional[Tensor] = None
        self._calibration: Optional[Calibration] = None
        self._cv: Optional[tuple[_crossfit.CrossFit, list[Tensor]]] = None
        self._law: Optional[_out.ResidualLaw] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @property
    def _who(self) -> str:
        return type(self).__name__

    @records_fit
    def fit(
        self,
        pred: Prediction,
        y: Tensor,
        *,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        bandwidth: Optional[float] = None,
        cv: Union[int, Tensor, None] = None,
        rows: Optional[Tensor] = None,
    ) -> Self:
        """Calibrate on held-out rows.

        Args:
            pred: Predictions of ``n`` rows that the model was not trained on: a distribution
                with the rows on its first batch axis, or a tensor of points (interval
                predictors that say so).
            y: Their targets.
            groups: ``[n]`` integers, for one threshold per group.
            weights: ``[n]`` weights of the rows, for covariate shift: the density ratio of the
                new inputs to these inputs, on any scale.
            x: ``[n, p]`` features, for thresholds that count the rows near a new row more.
            bandwidth: Width of these neighbourhoods, in standard deviations of each feature.
                Default: ``n ** (-1 / (p + 4))``.
            cv: Folds, a number or one label per row, to cross-fit the post-hoc steps that made
                ``pred`` and were fitted on these same rows (interval predictors, without
                ``groups``, ``weights`` or ``x``). There is then no single threshold, and
                ``threshold_`` is ``None``.
            rows: Integer ids of the rows, if these are what tells a repeated row, rather than
                equal predictions and targets.

        Raises:
            ValueError: If a step upstream of ``pred`` was fitted on some of these rows (and
                ``cv`` is not given), or if they are too few for ``alpha``.
        """
        who = self._who
        shape = self._shape(pred)
        target = _pred.target_like(y, shape, _pred.device_of(pred), who)
        keys, ids = row_keys(pred, target, rows)
        self._calibration = self._cv = self._law = self.threshold_ = self.groups_ = None
        cross = None
        if cv is not None:
            if not self._cross_fits:
                raise TypeError(f"{who} takes no cv=; the interval predictors do")
            if not (groups is None and weights is None and x is None):
                raise ValueError(f"{who}: cv= does not combine with groups=, weights= or x=")
            folds = _crossfit.fold_ids(cv, int(shape[0]), who)
            cross = _crossfit.CrossFit(pred, keys, ids, folds, who)
        if cross is not None and cross.active:
            self._cv = cross, self._fold_scores(cross, target)
            cross.freeze()
        else:  # nothing upstream saw these rows: split conformal
            check_fresh(pred, keys, ids, who, cross_fits=self._cross_fits)
            scores = self._scores(pred, target)
            self._calibration = Calibration(
                scores, (self.alpha,), who, groups=groups, weights=weights, x=x, bandwidth=bandwidth
            )
            self._calibration.require_bounded()
            self.groups_ = self._calibration.group_ids
            table = self._calibration.table[:, 0]
            table = table.squeeze(-1) if not getattr(self, "per_target", False) else table
            self.threshold_ = table[0] if self.groups_ is None else table
        if not isinstance(pred, Distribution):
            self._law = _out.ResidualLaw.fit(torch.as_tensor(pred), target)
        self._rows = (keys, ids)
        return self

    def __call__(
        self,
        pred: Prediction,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> Distribution:
        """The calibrated predictions of new rows.

        Args:
            pred: Predictions of ``m`` new rows, of the kind that was fitted.
            groups: ``[m]`` groups of the new rows, after a fit with ``groups``.
            test_weights: ``[m]`` weights of the new rows, on the scale of ``weights``.
                Default: the mean weight of the calibration rows.
            x: ``[m, p]`` features of the new rows, after a fit with ``x``.

        Returns:
            A distribution whose :func:`~torchregress.distributions.interval` and
            :func:`~torchregress.distributions.contains` are those of the conformal sets.

        Warns:
            UserWarning: If some sets are unbounded, because too little weight is left to the
                calibration rows. Their intervals are infinite.
        """
        call = {"groups": groups, "test_weights": test_weights, "x": x}
        if self._cv is not None:
            if any(value is not None for value in call.values()):
                raise ValueError(f"{self._who}: a fit with cv= takes no {', '.join(call)}")
            out = self._cross_output(pred)
        elif self._calibration is None:
            raise not_fitted(self)
        else:
            shape = self._shape(pred)
            q = self._calibration.at(int(shape[0]), **call)[:, 0]
            out = self._output(pred, q, _out.UNBOUNDED_HINT if x is None else _out.LOCAL_HINT)
        return mark(_out.set_level(out, self.alpha), pred, self, **call)

    def _shape(self, pred: Prediction) -> torch.Size:
        """Shape of the targets of ``pred``, which is refused if it cannot be scored."""
        return _pred.value_shape(pred, self._who)

    def _scores(self, pred: Prediction, y: Tensor) -> Tensor:
        """Scores ``[n, K]`` of targets ``y``, one threshold for each of the ``K`` columns."""
        raise NotImplementedError

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        """The sets at thresholds ``q [m, K]``; ``hint`` says why some may be infinite."""
        raise NotImplementedError

    def _fold_scores(self, cross: _crossfit.CrossFit, y: Tensor) -> list[Tensor]:
        raise NotImplementedError

    def _cross_output(self, pred: Prediction) -> Distribution:
        raise NotImplementedError


class _IntervalPredictor(_Predictor):
    """Nested intervals ``[l(q), u(q)]`` per target, from a score that is ``q`` on their edge."""

    _cross_fits = True

    def __init__(self, alpha: float, per_target: bool) -> None:
        super().__init__(alpha)
        self.per_target = per_target

    def _score(self, pred: Prediction, y: Tensor) -> Tensor:
        """Scores of ``y``, target by target, in its shape."""
        raise NotImplementedError

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        """``l(q), u(q)`` for ``q [*S, *value shape]``."""
        raise NotImplementedError

    def _scores(self, pred: Prediction, y: Tensor) -> Tensor:
        with torch.no_grad():
            scores = _pred.rows2d(self._score(pred, y))
        if bool(torch.isnan(scores).any()):
            raise ValueError(
                f"{self._who}: some scores are NaN; leave out rows with missing targets, and "
                "check the predictions"
            )
        return scores if self.per_target else scores.amax(-1, keepdim=True)

    def _limits(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        """Bounds ``[*S, *value shape]`` at thresholds ``q [*S, m, K]``."""
        shape = self._shape(pred)
        lead = q.shape[:-2]
        q = q.expand(lead + (shape[0], math.prod(shape[1:]))).reshape(lead + shape)
        every = q == math.inf
        lower, upper = self._bounds(pred, torch.where(every, 0.0, q))
        return torch.where(every, -math.inf, lower), torch.where(every, math.inf, upper)

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        return self._pinned(pred, *self._limits(pred, q), hint)

    def _pinned(
        self, pred: Prediction, lower: Tensor, upper: Tensor, hint: str = _out.UNBOUNDED_HINT
    ) -> Distribution:
        """``pred`` mapped onto the intervals ``[lower, upper]``."""
        if not isinstance(pred, Distribution):
            if self._law is None:
                raise TypeError(f"{self._who} was fitted on distributions, got a tensor")
            pred = self._law.distribution(pred, self._who)
        return _out.pin(pred, self.alpha, lower, upper, self._who, hint)

    def _enough_rows(self, n: int) -> None:
        if rank(n, self.alpha) > n:
            raise ValueError(
                f"{self._who}: too few calibration rows for alpha={self.alpha} (it needs at "
                f"least {rows_needed(self.alpha)}), so the prediction sets would be unbounded; "
                "raise alpha or calibrate on more rows"
            )

    def _fold_scores(self, cross: _crossfit.CrossFit, y: Tensor) -> list[Tensor]:
        """Scores of the rows of each fold, by the copies of the steps that never saw it."""
        assert cross.prov is not None
        self._enough_rows(len(y))
        out = []
        for k in range(cross.k):
            idx = (cross.folds == k).nonzero().squeeze(1)
            out.append(self._scores(cross.apply(cross.prov, k, idx), y[idx.to(y.device)]))
        return out

    def _cross_output(self, pred: Prediction) -> Distribution:
        assert self._cv is not None
        cross, by_fold = self._cv
        prov = provenance(pred)
        cross.check_chain(prov)
        lower, upper = _crossfit.cv_plus(
            lambda k, idx: cross.predict(prov, k, idx),
            self._shape(pred),
            by_fold,
            self.alpha,
            self._limits,
            _crossfit.splits_by_rows(prov.base),
        )
        return self._pinned(pred, lower, upper)


class SplitConformal(_IntervalPredictor):
    r"""Split conformal prediction: intervals around point predictions, or around a mean.

    .. math::
        s(y) = \max_j \frac{|y_j - \mu_j|}{\sigma_j}, \qquad
        \mu_j \pm \hat q\, \sigma_j,

    where :math:`\hat q` is the conformal quantile of the scores of the calibration rows
    (:func:`finite_sample_quantile`), :math:`\mu` the point prediction or the mean of the
    distribution, and :math:`\sigma = 1`, or the standard deviation of each target with
    ``normalize``.

    A tensor of points becomes a distribution in the output: the points plus the law of the
    residuals of the calibration rows, with a random sign.

    Args:
        alpha: Miscoverage rate.
        normalize: Scale the residuals by the standard deviations that the model predicts, so
            that the width follows them. Needs a distribution: ``Empirical(draws)`` for draws,
            ``Normal(mu, sigma)`` for a difficulty of your own.
        per_target: One threshold per target, so that each interval covers its own target.
            Default: one for all, so that together they cover the whole vector.

    Attributes:
        threshold_: The threshold :math:`\hat q`, ``[]``; ``[D]`` with ``per_target``, and a
            leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torchregress.conformal import SplitConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400)
        >>> y = x + 0.5 * torch.randn(400)
        >>> cp = SplitConformal(alpha=0.1).fit(x[:200], y[:200])  # points, targets
        >>> lower, upper = interval(cp(x[200:]))
        >>> round(((lower <= y[200:]) & (y[200:] <= upper)).float().mean().item(), 2)
        0.9

    References:
        Vovk, Gammerman & Shafer (2005). Algorithmic Learning in a Random World. Springer.

        Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018). Distribution-Free Predictive
        Inference for Regression. *JASA* 113(523). https://arxiv.org/abs/1604.04173
    """

    def __init__(
        self, alpha: float = 0.1, *, normalize: bool = False, per_target: bool = False
    ) -> None:
        super().__init__(alpha, per_target)
        self.normalize = normalize

    def _shape(self, pred: Prediction) -> torch.Size:
        if self.normalize and not isinstance(pred, Distribution):
            raise TypeError(
                "SplitConformal(normalize=True) scales by predicted standard deviations, so it "
                "takes distributions, got a tensor; Normal(mu, sigma) carries your own"
            )
        return super()._shape(pred)

    def _scale(self, pred: Prediction) -> Union[Tensor, float]:
        if not self.normalize:
            return 1.0
        scale = _pred.spread(cast(Distribution, pred), self._who)
        return scale.clamp_min(torch.finfo(scale.dtype).tiny)

    def _score(self, pred: Prediction, y: Tensor) -> Tensor:
        return (y - _pred.center(pred, self._who)).abs() / self._scale(pred)

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        center, half = _pred.center(pred, self._who), q * self._scale(pred)
        return center - half, center + half


class CQR(_IntervalPredictor):
    r"""Conformalized quantile regression: the interval of the model, widened or narrowed.

    With :math:`[\ell_j, u_j]` the central :math:`1 - \alpha` interval of target :math:`j`,

    .. math::
        s(y) = \max_j \frac{\max(\ell_j - y_j,\; y_j - u_j)}{w_j}, \qquad
        [\ell_j - \hat q\, w_j,\; u_j + \hat q\, w_j],

    where :math:`w_j = 1`, or :math:`u_j - \ell_j` with ``normalize`` (CQR-r), so that wide
    intervals change more than narrow ones.

    Args:
        alpha: Miscoverage rate.
        normalize: Scale the scores by the width of the interval.
        per_target: One threshold per target, so that each interval covers its own target.
            Default: one for all, so that together they cover the whole vector.

    Attributes:
        threshold_: The threshold :math:`\hat q`, ``[]``; ``[D]`` with ``per_target``, and a
            leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torchregress.conformal import CQR
        >>> from torchregress.distributions import QuantileDistribution, interval
        >>> _ = torch.manual_seed(0)
        >>> x = 3 * torch.rand(400)
        >>> y = x + (0.2 + 0.5 * x) * torch.randn(400)
        >>> def predict(x):  # the quantiles of a model, too narrow
        ...     return QuantileDistribution([0.05, 0.95], torch.stack([0.7 * x, 1.3 * x], -1))
        >>> cp = CQR(alpha=0.1).fit(predict(x[:200]), y[:200])
        >>> lower, upper = interval(cp(predict(x[200:])))
        >>> round(((lower <= y[200:]) & (y[200:] <= upper)).float().mean().item(), 2)
        0.9

    References:
        Romano, Patterson & Candès (2019). Conformalized Quantile Regression. *NeurIPS*.
        https://arxiv.org/abs/1905.03222

        Sesia & Candès (2020). A comparison of some conformal quantile regression methods.
        *Stat* 9(1), e261. https://arxiv.org/abs/1909.05433
    """

    def __init__(
        self, alpha: float = 0.1, *, normalize: bool = False, per_target: bool = False
    ) -> None:
        super().__init__(alpha, per_target)
        self.normalize = normalize

    def _shape(self, pred: Prediction) -> torch.Size:
        if not isinstance(pred, Distribution):
            level = self.alpha / 2
            raise TypeError(
                "CQR takes distributions, got a tensor; for predicted quantiles pass "
                f"QuantileDistribution([{level:g}, {1 - level:g}], torch.stack([lower, upper], -1))"
            )
        return super()._shape(pred)

    def _band(self, pred: Prediction) -> tuple[Tensor, Tensor, Union[Tensor, float]]:
        lower, upper = interval(cast(Distribution, pred), self.alpha)
        return lower, upper, upper - lower if self.normalize else 1.0

    def _score(self, pred: Prediction, y: Tensor) -> Tensor:
        lower, upper, width = self._band(pred)
        excess = torch.maximum(lower - y, y - upper)
        # an interval of zero width holds its point, and no factor makes it hold another
        return torch.where(excess == 0, 0.0, excess / width)

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        lower, upper, width = self._band(pred)
        return lower - q * width, upper + q * width


class DistributionalConformal(_IntervalPredictor):
    r"""Distributional conformal prediction: the central interval at a calibrated level.

    .. math::
        s(y) = \max_j \bigl|\Phi^{-1}\bigl(F_j(y_j)\bigr)\bigr|, \qquad
        \bigl[F_j^{-1}(\Phi(-\hat q)),\; F_j^{-1}(\Phi(\hat q))\bigr],

    with :math:`F_j` the CDF of target :math:`j` and :math:`\Phi` that of a standard normal,
    which only sets the scale of the scores. A model with the right shape has intervals with
    the right coverage at each input, not only on average. Where :math:`F_j` jumps, as for counts
    and limits, the score is the smallest :math:`q` whose interval holds the target.

    Args:
        alpha: Miscoverage rate.
        per_target: One threshold per target, so that each interval covers its own target.
            Default: one for all, so that together they cover the whole vector.

    Attributes:
        threshold_: The threshold :math:`\hat q`, ``[]``; ``[D]`` with ``per_target``, and a
            leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import DistributionalConformal
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400)
        >>> y = x + 0.5 * torch.randn(400)
        >>> cp = DistributionalConformal(alpha=0.1).fit(Normal(x[:200], 0.3), y[:200])
        >>> cp(Normal(torch.zeros(1), 0.3))  # the noise has scale 0.5
        Normal(loc: tensor([0.]), scale: tensor([0.5196]))

    References:
        Chernozhukov, Wüthrich & Zhu (2021). Distributional conformal prediction. *PNAS*
        118(48). https://arxiv.org/abs/1909.07889
    """

    def __init__(self, alpha: float = 0.1, *, per_target: bool = False) -> None:
        super().__init__(alpha, per_target)

    def _univariate(self, pred: Prediction) -> Distribution:
        """One univariate distribution per target."""
        base = _per_target(as_dist(pred, self._who))
        if isinstance(base, Empirical):
            raise TypeError(f"{self._who} needs the tails of a CDF, and draws have none; use CQR")
        return base

    def _score(self, pred: Prediction, y: Tensor) -> Tensor:
        base = self._univariate(pred)
        below, upto = _score_ends(base, y.to(_reference_tensor(base).dtype))
        return torch.maximum(below, -upto).clamp_min(0.0)  # infinite outside the support

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        base = self._univariate(pred)
        q = q.to(_reference_tensor(base).dtype)
        beyond = q + 128 * torch.finfo(q.dtype).eps * (1 + q)  # outward, as in _outputs.pin
        lower, upper = (_from_normal_scores(base, z) for z in (-beyond, beyond))
        lower, upper = lower - _out.rounding(lower), upper + _out.rounding(upper)
        # Values outside the interval must score more than q. Where the bound does not, the tail
        # is too thin for a number, all values beyond it score the same, and the set holds them.
        return (
            torch.where(_score_ends(base, lower)[0] < -q, lower, -math.inf),
            torch.where(_score_ends(base, upper)[1] > q, upper, math.inf),
        )

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        finite = not traced() and bool(torch.isfinite(q).all())
        return super()._output(pred, q, _out.TAIL_HINT if finite else hint)


class CTI(_Predictor):
    r"""Conformal thresholded intervals: density level sets, the smallest prediction sets.

    .. math::
        s(y) = -\log p(y \mid x), \qquad \{\, y : p(y \mid x) \ge e^{-\hat q} \,\}.

    Of all sets with their coverage these have the smallest average size when the model is right.
    They split into several intervals when the density has several modes, and rows with a
    narrow density are covered more often than rows with a wide one. A call returns the
    predictions, unchanged, carrying their sets: :func:`~torchregress.distributions.contains`
    tests membership, and :func:`~torchregress.distributions.interval` gives the smallest
    interval that holds a set.

    With a :class:`~torchregress.distributions.Histogram`, the sets are its densest bins, and
    with a distribution over counts its most probable values.
    For several targets (an event axis), the sets are joint: they have ``contains`` but no
    interval; :class:`~torchregress.joint.JointConformal` also gives their volumes and
    bounding boxes, and scores whose sets adapt to each row.

    Args:
        alpha: Miscoverage rate.
        grid_size: Values of each row, closest where its mass is, among which
            :func:`~torchregress.distributions.interval` looks for the ends of a set before it
            refines them by bisection.

    Attributes:
        threshold_: The threshold :math:`\hat q`, ``[]``, or one per group.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torch.distributions import Categorical, MixtureSameFamily, Normal
        >>> from torchregress.conformal import CTI
        >>> from torchregress.distributions import contains, interval
        >>> _ = torch.manual_seed(0)
        >>> def predict(n):  # modes at -2 and 2
        ...     modes = Normal(torch.tensor([-2.0, 2.0]).expand(n, 2), 0.5)
        ...     return MixtureSameFamily(Categorical(torch.ones(n, 2)), modes)
        >>> cp = CTI(alpha=0.1).fit(predict(500), predict(500).sample())
        >>> out = cp(predict(3))
        >>> contains(out, torch.tensor([2.0, 0.0, -2.0]))  # the gap between the modes is out
        tensor([ True, False,  True])
        >>> lower, upper = interval(out)
        >>> bool((lower < -2.5).all() and (upper > 2.5).all())
        True

    References:
        Luo & Zhou (2025). Conformal Thresholded Intervals for Efficient Regression. *AAAI*.
        https://arxiv.org/abs/2407.14495

        Guha, Natarajan, Möllenhoff, Khan & Ndiaye (2024). Conformal Prediction via
        Regression-as-Classification. *ICLR*. https://arxiv.org/abs/2404.08168
    """

    def __init__(self, alpha: float = 0.1, *, grid_size: int = 500) -> None:
        super().__init__(alpha)
        self.grid_size = grid_size

    def _shape(self, pred: Prediction) -> torch.Size:
        dist = as_dist(pred, self._who)
        if math.prod(dist.batch_shape[1:]) != 1:
            raise ValueError(
                f"CTI scores one density per row: the batch shape must be [n] or [n, 1], got "
                f"{tuple(dist.batch_shape)}; Independent(dist, k) makes the last k axes one event"
            )
        return super()._shape(dist)

    def _scores(self, pred: Prediction, y: Tensor) -> Tensor:
        dist = cast(Distribution, pred)
        with torch.no_grad():
            y = y.to(_reference_tensor(dist).dtype) if y.is_floating_point() else y
            scores = -log_density(dist, y)
        if bool(torch.isnan(scores).any()):
            raise ValueError("CTI: some log-densities are NaN; leave out rows with missing targets")
        return _pred.rows2d(scores)

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        dist = cast(Distribution, pred)
        threshold = _out.warn_unbounded_sets(q[:, 0], self.alpha, self._who, hint)
        threshold = threshold.reshape(dist.batch_shape)  # [n] or [n, 1]
        return _out.with_set(dist, _out.DensitySet(dist, threshold, self.alpha, self.grid_size))


class CVPlus:
    r"""CV+ and jackknife+: conformal intervals from the models of a cross-validation.

    No rows are set aside. Model :math:`k` of :math:`K` is trained without fold :math:`k`, each
    row is scored by the model that did not see it, and a new row is predicted by all of them.
    With :math:`[\ell_k(x, q), u_k(x, q)]` the interval of model :math:`k` at threshold
    :math:`q`, and :math:`s_i` the score of row :math:`i`, of fold :math:`k(i)`, the interval is

    .. math::
        \Bigl[\, \lfloor \alpha (n+1) \rfloor \text{-th smallest } \ell_{k(i)}(x, s_i),\;
        \lceil (1-\alpha)(n+1) \rceil \text{-th smallest } u_{k(i)}(x, s_i) \,\Bigr].

    Coverage is at least :math:`1 - 2\alpha`, minus a term that vanishes with the size of the
    folds, and in practice near :math:`1 - \alpha`. With one row per fold this is the jackknife+.

    To cross-fit a calibrator, not the model, pass ``cv=`` to the ``fit`` of the predictor.

    Args:
        predictor: The predictor that scores and builds the intervals:
            :class:`SplitConformal`, :class:`CQR` or :class:`DistributionalConformal`, with its
            ``alpha``. Default: ``SplitConformal()``.

    Example:
        >>> import torch
        >>> from torchregress.conformal import CVPlus, SplitConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x, folds = torch.randn(200, 1), torch.arange(200) % 5
        >>> y = 2 * x + 0.5 * torch.randn(200, 1)
        >>> slopes = [torch.linalg.lstsq(x[folds != k], y[folds != k]).solution for k in range(5)]
        >>> held_out = x * torch.stack(slopes)[folds, 0]  # each row by the model without it
        >>> cp = CVPlus(SplitConformal(alpha=0.1)).fit(held_out, y, folds=folds)
        >>> x_new = torch.tensor([[0.0], [1.0]])
        >>> lower, upper = interval(cp([x_new @ slope for slope in slopes]))
        >>> upper - lower
        tensor([[1.7680],
                [1.7766]])

    References:
        Barber, Candès, Ramdas & Tibshirani (2021). Predictive inference with the jackknife+.
        *Annals of Statistics* 49(1). https://arxiv.org/abs/1905.02928

        Gupta, Kuchibhotla & Ramdas (2022). Nested conformal prediction and quantile
        out-of-bag ensemble methods. *Pattern Recognition* 127.
        https://arxiv.org/abs/1910.10562
    """

    def __init__(self, predictor: Optional[_IntervalPredictor] = None) -> None:
        predictor = SplitConformal() if predictor is None else predictor
        if not isinstance(predictor, _IntervalPredictor):
            raise TypeError(
                "CVPlus takes SplitConformal, CQR or DistributionalConformal, got "
                f"{predictor!r}; CVPlus(SplitConformal(alpha)) sets the miscoverage rate"
            )
        self.predictor = predictor
        self.alpha = predictor.alpha
        self._by_fold: Optional[list[Tensor]] = None
        self._law: Optional[_out.ResidualLaw] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @records_fit
    def fit(
        self, pred: Prediction, y: Tensor, *, folds: Tensor, rows: Optional[Tensor] = None
    ) -> Self:
        """Calibrate on out-of-fold predictions.

        Args:
            pred: Predictions of the ``n`` training rows, each by the model that was trained
                without its fold.
            y: Their targets.
            folds: ``[n]`` integers, the fold of each row, from 0 to ``K - 1``.
            rows: Integer ids of the rows, as for the other predictors.
        """
        spec, who = self.predictor, "CVPlus"
        shape = spec._shape(pred)
        target = _pred.target_like(y, shape, _pred.device_of(pred), who)
        fold = torch.as_tensor(folds, device=target.device)
        if fold.shape != shape[:1] or fold.is_floating_point() or bool((fold < 0).any()):
            raise ValueError(f"{who}: folds must be [{shape[0]}] integers from 0 to K - 1")
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, who, cross_fits=False)
        spec._enough_rows(len(target))
        scores = spec._scores(pred, target)
        self._by_fold = [scores[fold == k] for k in range(int(fold.max()) + 1)]
        self._law = None
        if not isinstance(pred, Distribution):
            self._law = _out.ResidualLaw.fit(torch.as_tensor(pred), target)
        self._rows = (keys, ids)
        return self

    def __call__(
        self, members: Union[Prediction, Sequence[Prediction]], *, dim: Optional[int] = None
    ) -> Distribution:
        """The calibrated predictions of new rows: the members pooled, on the CV+ intervals.

        Args:
            members: Predictions of the new rows by each of the ``K`` models, in the order of
                the folds they left out: a sequence, or one prediction with the models on its
                axis ``dim``.
            dim: The axis of the models, when ``members`` is one prediction.
        """
        spec, who = self.predictor, "CVPlus"
        if self._by_fold is None:
            raise not_fitted(self, "fit(pred, y, folds=folds)")
        preds = _member_list(members, dim, who)
        if len(preds) != len(self._by_fold):
            raise ValueError(
                f"{who} was fitted with {len(self._by_fold)} folds, so it takes one member for "
                f"each, got {len(preds)}"
            )
        shape = spec._shape(preds[0])
        if any(spec._shape(p) != shape for p in preds[1:]):
            raise ValueError(f"{who}: the members predict values of different shapes")
        lower, upper = _crossfit.cv_plus(
            lambda k, idx: preds[k] if idx is None else _crossfit.take_rows(preds[k], idx),
            shape,
            self._by_fold,
            self.alpha,
            spec._limits,
            all(_crossfit.splits_by_rows(p) for p in preds),
        )
        if all(isinstance(p, Distribution) for p in preds):
            pooled = mixture(cast(list[Distribution], preds))
        elif self._law is not None and not any(isinstance(p, Distribution) for p in preds):
            points = torch.stack([torch.as_tensor(p) for p in preds]).mean(0)
            pooled = self._law.distribution(points, who)
        else:
            raise TypeError(f"{who}: the members must be of the kind that was fitted")
        out = _out.pin(pooled, self.alpha, lower, upper, who)
        return mark(_out.set_level(out, self.alpha), pooled, self)


def _member_list(members: Any, dim: Optional[int], who: str) -> list[Prediction]:
    """The members of an ensemble as a list: a sequence as it is, or one prediction split along
    its axis ``dim``."""
    if not isinstance(members, (Distribution, Tensor)) and not hasattr(members, "__array__"):
        if dim is not None:
            raise ValueError(f"{who}: dim= is for one prediction with an axis for the members")
        return list(members)
    if dim is None:
        raise ValueError(f"{who}: pass dim=, the axis of the members in this prediction")
    if not isinstance(members, Distribution):
        return list(torch.as_tensor(members).unbind(dim))
    axes = len(members.batch_shape)
    if not -axes <= dim < axes:
        raise ValueError(f"{who}: dim={dim} is not a batch axis of {tuple(members.batch_shape)}")
    axis, k = dim % axes, members.batch_shape[dim]
    return [tree_map(lambda t, j=j: t.select(axis, j), members) for j in range(k)]
