"""WALDO: Wald-statistic confidence regions from conditional mean/covariance.

WALDO (Masserano et al., AISTATS 2023, arXiv:2205.15680) replaces the classical
Wald statistic's MLE and variance with a conditional mean and covariance
estimator:

.. math::

    \\tau(y_0 \\mid x)
    = (\\mathbb E[y\\mid x]-y_0)^T\\,\\mathbb V[y\\mid x]^{-1}
      (\\mathbb E[y\\mid x]-y_0).

The confidence region is the Neyman inversion
``{y0 : tau(y0|x) <= C(y0)}``.  The original method estimates the critical
value function ``C`` by quantile regression on simulated parameters.  This
module implements the same score and a deterministic binned quantile estimate
of ``C(y0)`` (or a user-supplied callable or regressor) for regression
targets; it is a practical tabular adaptation, not a reproduction of the SBI
simulator pipeline.

The split-conformal threshold is the special case of a constant ``C``.  With
the binned critical-value function the region can be locally tighter, but the
coverage guarantee then depends on the quality of that regression estimate;
always validate empirical coverage by parameter region.
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Optional, Protocol, Self

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent

from .._rows import check_fresh, mark, records_fit, row_keys
from ..conformal import _outputs as _out
from ..conformal.predictors import finite_sample_quantile
from ..distributions.empirical import Empirical
from ..distributions.intervals import _candidates

# Draws (rows x draws) per chunk of the moments of ``Empirical`` draws (bounded memory).
_SAMPLE_BUDGET = 1 << 20


class _CriticalValueModel(Protocol):
    """Interface of a critical-value regressor accepted by the WALDO classes.

    Satisfied by :class:`WaldoCriticalValueRegressor` and by
    :class:`torchregress.inference.CriticalValueRegressor` (single level).
    """

    def fit(self, features: Tensor, scores: Tensor, /) -> object: ...

    def predict_critical(self, features: Tensor, /) -> Tensor: ...


def waldo_statistic(
    mean: Tensor,
    target: Tensor,
    covariance: Optional[Tensor] = None,
    *,
    covariance_type: str = "diagonal",
    eps: float = 1e-8,
) -> Tensor:
    """Wald statistic ``(mean-target)^T Cov^{-1} (mean-target)`` per row.

    Args:
        mean: Conditional mean ``[N, D]`` or ``[N]``.
        target: Candidate/target values, same shape as ``mean``.
        covariance: Diagonal variances ``[N, D]`` or full matrices ``[N, D, D]``.
            If ``None``, an identity covariance is used.
        covariance_type: ``"diagonal"`` or ``"full"``.
        eps: Variance floor for numerical stability.

    Examples:
        >>> import torch
        >>> from torchregress.inference import waldo_statistic
        >>> waldo_statistic(torch.zeros(2, 1), torch.tensor([[1.0], [2.0]]), torch.ones(2, 1))
        tensor([1., 4.])
    """
    if mean.dim() == 1:
        mean = mean.unsqueeze(-1)
    if target.dim() == 1:
        target = target.unsqueeze(-1)
    if mean.shape != target.shape:
        raise ValueError("mean and target must have the same shape")
    if covariance is None:
        return (target - mean).square().sum(dim=-1)
    if covariance_type == "diagonal":
        cov = covariance.reshape(mean.shape)
    elif covariance_type == "full":
        cov = covariance.reshape(mean.shape[0], mean.shape[1], mean.shape[1])
    else:
        raise ValueError("covariance_type must be 'diagonal' or 'full'")
    return _wald(mean, _regularized(cov, eps), target)


def _regularized(cov: Tensor, eps: float) -> Tensor:
    """The covariance the statistic uses: variances floored at ``eps`` (diagonal,
    ``[..., d]``), or ``eps`` added to the diagonal (full, ``[..., d, d]``)."""
    if cov.dim() >= 3:
        return cov + eps * torch.eye(cov.shape[-1], device=cov.device, dtype=cov.dtype)
    return cov.clamp_min(eps)


def _wald(mean: Tensor, cov: Tensor, y: Tensor) -> Tensor:
    """``(y - mean)^T cov^{-1} (y - mean)`` of ``y [*S, *batch, d]`` under ``mean
    [*batch, d]`` and a regularized ``cov`` (``[*batch, d]`` diagonal or ``[*batch, d,
    d]``): ``[*S, *batch]``."""
    if cov.dim() == mean.dim():
        return ((y - mean).square() / cov).sum(dim=-1)
    try:
        return _out.gaussian_score(mean, cov, y, "mahalanobis")
    except torch.linalg.LinAlgError as err:
        raise ValueError(
            "the WALDO statistic needs a positive definite predictive covariance on every "
            "row; with draws, take more draws than targets, or covariance_type='diagonal'"
        ) from err


def _interp_critical(left: Tensor, right: Tensor, frac: Tensor) -> Tensor:
    """Linear interpolation between bin critical values.

    A bin with too few points for the requested level has a ``+inf`` finite-sample
    threshold; next to such a bin the critical value is ``+inf`` (the region is
    everything) instead of the ``nan`` that ``inf - inf`` would give.
    """
    inf = torch.isinf(left) | torch.isinf(right)
    safe_left = torch.where(inf, torch.zeros_like(left), left)
    safe_right = torch.where(inf, torch.zeros_like(right), right)
    return torch.where(inf, torch.maximum(left, right), safe_left + frac * (safe_right - safe_left))


class WaldoCriticalValueRegressor:
    """Dependency-free local quantile estimate of a WALDO critical value.

    The original WALDO method learns ``C(theta_0)`` by quantile regression on
    simulator draws.  When no simulator is available, this class fits a
    **local quantile curve** on held-out calibration data: it bins a scalar key
    (the mean of the supplied features, typically the candidate target) and
    estimates the ``1 - alpha`` quantile of the WALDO statistic in each bin,
    with interpolation between bin centers.  Sparse bins fall back to the global
    split-conformal quantile.

    This is a practical simulator-free approximation, not a conditional
    guarantee.  Always validate coverage by region.

    Examples:
        >>> import torch
        >>> from torchregress.inference import WaldoCriticalValueRegressor
        >>> _ = torch.manual_seed(0)
        >>> feats, scores = torch.rand(500, 1), torch.randn(500).abs()
        >>> reg = WaldoCriticalValueRegressor(alpha=0.1, n_bins=5).fit(feats, scores)
        >>> reg.predict_critical(torch.rand(3, 1)).shape
        torch.Size([3])
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        n_bins: int = 10,
        min_samples_per_bin: int = 8,
    ) -> None:
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if int(n_bins) < 2:
            raise ValueError("n_bins must be >= 2")
        if int(min_samples_per_bin) < 1:
            raise ValueError("min_samples_per_bin must be positive")
        self.alpha = float(alpha)
        self.n_bins = int(n_bins)
        self.min_samples_per_bin = int(min_samples_per_bin)
        self.centers_: Optional[Tensor] = None
        self.values_: Optional[Tensor] = None
        self.global_value_: Optional[Tensor] = None
        self.is_fitted = False

    @staticmethod
    def _key(features: Tensor) -> Tensor:
        if features.dim() == 1:
            return features.reshape(-1)
        if features.dim() != 2:
            raise ValueError("features must be [N] or [N, F]")
        return features.mean(dim=-1)

    def fit(self, features: Tensor, scores: Tensor) -> "WaldoCriticalValueRegressor":
        """Fit local quantiles from calibration features and Wald scores."""
        if features.shape[0] != scores.numel():
            raise ValueError("features and scores must agree on the number of rows")
        key = self._key(features).detach()
        scores = scores.detach().reshape(-1)
        if key.numel() < 2 or scores.numel() < 2:
            raise ValueError("at least two calibration rows are required")
        self.global_value_ = finite_sample_quantile(scores, self.alpha)
        n_bins = min(self.n_bins, max(2, key.numel() // self.min_samples_per_bin))
        q = torch.linspace(0.0, 1.0, n_bins + 1, device=key.device, dtype=key.dtype)
        edges = torch.quantile(key, q).unique()
        if edges.numel() < 3:
            self.centers_ = None
            self.values_ = None
            self.is_fitted = True
            return self
        centers, values = [], []
        for left, right in zip(edges[:-1], edges[1:]):
            mask = (key >= left) & (key <= right)
            if int(mask.sum()) < self.min_samples_per_bin:
                continue
            centers.append((left + right) / 2.0)
            values.append(finite_sample_quantile(scores[mask], self.alpha))
        if len(centers) < 2:
            self.centers_ = None
            self.values_ = None
        else:
            self.centers_ = torch.stack(centers)
            self.values_ = torch.stack(values).clamp_min(0.0)
            if not bool(torch.isfinite(self.values_).all()):
                warnings.warn(
                    f"WaldoCriticalValueRegressor: some of the {len(centers)} bins hold too "
                    f"few rows for alpha={self.alpha:g}, so their critical value is infinite "
                    "and regions hold every target there; use fewer n_bins or more rows",
                    UserWarning,
                    skip_file_prefixes=(_out._PACKAGE,),
                )
        self.is_fitted = True
        return self

    def predict_critical(self, features: Tensor) -> Tensor:
        """Interpolated critical value for each row of features."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        key = self._key(features)
        if self.centers_ is None or self.values_ is None:
            if self.global_value_ is None:
                raise RuntimeError("regressor has no fitted values")
            return self.global_value_.to(key.device, key.dtype).expand_as(key)
        centers = self.centers_.to(key.device, key.dtype)
        values = self.values_.to(key.device, key.dtype)
        idx = torch.searchsorted(centers, key).clamp(1, centers.numel() - 1)
        left, right = idx - 1, idx
        frac = ((key - centers[left]) / (centers[right] - centers[left]).clamp_min(1e-12)).clamp(
            0.0, 1.0
        )
        return _interp_critical(values[left], values[right], frac)


def _draw_moments(draws: Tensor, full: bool) -> tuple[Tensor, Tensor]:
    """Mean ``[n, d]`` and covariance (``[n, d, d]``, or variances ``[n, d]``) of draws
    ``[S, n, d]``, in row chunks, so that no temporary is as large as the draws."""
    s, n, d = draws.shape
    if s < 2:
        raise ValueError("the moments of draws need at least two draws per row")
    rows = max(1, _SAMPLE_BUDGET // s)
    means, covs = [], []
    for a in range(0, n, rows) if n else [0]:
        chunk = draws[:, a : a + rows]
        mean = chunk.mean(dim=0)
        centred = chunk - mean
        if full:
            covs.append(torch.einsum("sni,snj->nij", centred, centred) / (s - 1))
        else:
            covs.append(centred.square().sum(dim=0) / (s - 1))
        means.append(mean)
    return torch.cat(means), torch.cat(covs)


def _moments(pred: Distribution, full: bool, n_samples: int, who: str) -> tuple[Tensor, Tensor]:
    """Mean ``[n, d]`` and covariance (``[n, d, d]``, or variances ``[n, d]``) of the rows
    of ``pred``: its own moments where it has them, else those of its draws."""
    if not isinstance(pred, Distribution):
        raise TypeError(
            f"{who} takes the predictive distributions of the rows (Normal, Independent, "
            f"MultivariateNormal, Empirical draws, or any distribution that draws); got "
            f"{type(pred).__name__}"
        )
    batch, event = pred.batch_shape, pred.event_shape
    if len(batch) != 1 or len(event) > 1:
        raise ValueError(
            f"{who} needs batch shape [n] and event shape [] or [d], got {tuple(batch)} and "
            f"{tuple(event)}: wrap one distribution per target as Independent(dist, 1), "
            "and draws [S, n, d] as Empirical(draws, event_dims=1)"
        )
    n, d = batch[0], (event[0] if event else 1)
    # The components of an Independent distribution are uncorrelated: their variances
    # are its whole covariance.
    full = full and bool(event) and not isinstance(pred, Independent)
    if isinstance(pred, Empirical):
        return _draw_moments(pred.samples.reshape(pred.n_samples, n, d), full)
    try:
        mean = pred.mean
        cov = getattr(pred, "covariance_matrix", None) if full else pred.variance
    except NotImplementedError:
        cov = None
    if cov is None:  # no moments (a flow), or no covariance (a mixture over targets)
        with torch.no_grad():
            draws = pred.sample((n_samples,))
        return _draw_moments(draws.reshape(n_samples, n, d), full)
    return mean.reshape(n, d), cov.reshape((n, d, d) if full else (n, d))


class _Critical:
    """The critical value ``C(y)`` of a fitted :class:`WaldoConformal`: targets ``[M, d]
    -> [M]``."""

    def __init__(
        self,
        q_hat: Tensor,
        fn: Optional[Callable[[Tensor], Tensor]],
        regressor: Optional[_CriticalValueModel],
    ) -> None:
        self.q_hat = q_hat
        self.fn = fn
        self.regressor = regressor

    @property
    def constant(self) -> bool:
        return self.fn is None and self.regressor is None

    def __call__(self, target: Tensor) -> Tensor:
        if self.fn is not None:
            return self.fn(target).reshape(-1)
        if self.regressor is not None:
            return self.regressor.predict_critical(target).reshape(-1)
        return self.q_hat.to(target.device, target.dtype).expand(target.shape[0])


class _WaldoSet:
    """``{y : tau(y | x) <= C(y)}`` for each row (:class:`WaldoConformal`), an ellipsoid
    when ``C`` is constant."""

    def __init__(
        self,
        mean: Tensor,
        cov: Tensor,
        critical: _Critical,
        event: torch.Size,
        alpha: float,
        grid_size: int,
    ) -> None:
        self.mean = mean  # [*batch, d]
        self.cov = cov  # regularized: [*batch, d] or [*batch, d, d]
        self.critical = critical
        self.event = torch.Size(event)
        self.alphas = (float(alpha),)
        self.grid_size = int(grid_size)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        batch, d = self.mean.shape[:-1], self.mean.shape[-1]
        y = _candidates(y, torch.Size(batch + self.event), self.mean).to(self.mean.dtype)
        y = y.reshape(y.shape[: y.dim() - len(batch) - len(self.event)] + self.mean.shape)
        tau = _wald(self.mean, self.cov, y)
        return tau <= self.critical(y.reshape(-1, d)).reshape(tau.shape).to(tau)

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        batch, d = self.mean.shape[:-1], self.mean.shape[-1]
        shape = batch + self.event
        variance = self.cov if self.cov.dim() == self.mean.dim() else self.cov.diagonal(0, -2, -1)
        if self.critical.constant:
            half = (self.critical.q_hat.to(self.mean) * variance).sqrt()
            return (self.mean - half).reshape(shape), (self.mean + half).reshape(shape)
        if d != 1:
            raise TypeError(
                "a WALDO region whose critical value follows the target has no bounding box "
                "in closed form for vector targets: test membership with contains(out, y) "
                "(y may lead with axes of candidates), or fit without a critical-value "
                "model for ellipsoids, whose boxes interval gives"
            )
        mean, std = self.mean[..., 0], variance[..., 0].sqrt()
        # The region always holds the mean (tau = 0); start the search 8 radii out.
        at_mean = self.critical(self.mean.reshape(-1, 1)).reshape(mean.shape).to(mean)
        radius = torch.where(torch.isfinite(at_mean), at_mean, torch.ones_like(at_mean))
        reach = 8.0 * radius.clamp(min=1.0).sqrt() * std

        def score_of(v: Tensor) -> Tensor:  # v [*S, *batch]: tau - C, inside where <= 0
            tau = ((v - mean) / std).square()
            return tau - self.critical(v.reshape(-1, 1)).reshape(v.shape).to(tau)

        lower, upper = _out.level_hull(
            score_of, torch.zeros_like(mean), mean - reach, mean + reach, self.grid_size
        )
        return lower.reshape(shape), upper.reshape(shape)

    def map(self, fn: Callable[..., Tensor], *others: _WaldoSet) -> _WaldoSet:
        sets = (self, *others)
        _out._same_levels(sets)
        if any(s.critical is not self.critical or s.event != self.event for s in others):
            raise TypeError("these WALDO regions come from different fits")
        mean = fn(*(s.mean for s in sets))
        cov = fn(
            *(_out._by_rows(s.cov, s.mean.shape[:-1], s.cov.dim() - s.mean.dim() + 1) for s in sets)
        )
        return _WaldoSet(mean, cov, self.critical, self.event, self.alphas[0], self.grid_size)


class WaldoConformal:
    """WALDO confidence regions (Masserano et al. 2023): the Wald statistic of each
    row's predictive mean and covariance, inverted against a critical value.

    Fitted on held-out rows, then called on new predictions::

        cp = WaldoConformal(alpha=0.1).fit(pred_cal, y_cal)
        calibrated = cp(pred_test)          # the input, carrying its WALDO regions
        inside = contains(calibrated, y_test)
        lower, upper = interval(calibrated)

    The score of a target ``y`` is ``tau(y | x) = (mu - y)^T Sigma^{-1} (mu - y)``, with
    the predictive mean ``mu`` and covariance ``Sigma`` of the row, and the region of a
    row is ``{y : tau(y | x) <= C(y)}``. The moments are those of the prediction: of a
    ``Normal``, an ``Independent`` or a ``MultivariateNormal`` (or any distribution with
    a mean and a covariance), the sample moments of
    :class:`~torchregress.distributions.Empirical` draws (``[S, n, d]`` with
    ``event_dims=1``), and for a distribution without them (a normalizing flow, a
    mixture over several targets) the moments of ``n_samples`` of its draws.

    Without a critical-value model, ``C`` is the split-conformal threshold of the
    calibration scores: each region is an ellipsoid (for Gaussian predictions, the
    region of :class:`~torchregress.conformal.MultivariateScoreConformal` with the
    Mahalanobis score), and ``interval`` gives its exact bounding box. With one
    (``critical_value_regressor`` or ``critical_value_fn``), ``C(y)`` follows the target
    (Neyman inversion): ``contains`` tests the region itself, and ``interval``, for
    scalar targets, is the smallest interval that holds it, found on a grid of
    ``grid_size`` points and refined by bisection.

    Args:
        alpha: Nominal miscoverage; regions target ``1 - alpha`` coverage.
        critical_value_regressor: Optional regressor of ``C(y)`` at level ``alpha``,
            fitted at :meth:`fit` on the calibration targets and Wald scores
            (``fit(target, scores)``, ``predict_critical(target)``):
            :class:`WaldoCriticalValueRegressor` (quantiles of the scores in bins of
            the targets) or the multi-parameter
            :class:`torchregress.inference.CriticalValueRegressor` (quantile MLP or
            k-NN on the full target vector, LF2I-style).
        critical_value_fn: Optional callable ``target [M, d] -> [M]``, an externally
            fitted critical value, used as it is.
        covariance_type: ``"full"`` (default) uses the full covariance where the
            prediction has one (``MultivariateNormal``, draws); ``"diagonal"`` uses
            the variance of each target alone.
        n_samples: Draws per row for distributions without moments.
        grid_size: Grid points of the interval search with a target-dependent
            critical value.
        min_variance: Variance floor (added to the diagonal of full covariances).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import contains, interval
        >>> from torchregress.inference import WaldoConformal
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(500)
        >>> cp = WaldoConformal(alpha=0.1).fit(Normal(torch.zeros(500), 1.0), y)
        >>> calibrated = cp(Normal(torch.zeros(2), 1.0))
        >>> lower, upper = interval(calibrated)
        >>> (upper - lower).round(decimals=2)
        tensor([3.1700, 3.1700])
        >>> contains(calibrated, torch.tensor([0.5, 3.0]))
        tensor([ True, False])
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        critical_value_regressor: Optional[_CriticalValueModel] = None,
        critical_value_fn: Optional[Callable[[Tensor], Tensor]] = None,
        covariance_type: str = "full",
        n_samples: int = 256,
        grid_size: int = 500,
        min_variance: float = 1e-8,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if covariance_type not in ("diagonal", "full"):
            raise ValueError("covariance_type must be 'diagonal' or 'full'")
        if critical_value_fn is not None and critical_value_regressor is not None:
            raise ValueError("pass critical_value_fn or critical_value_regressor, not both")
        level = getattr(critical_value_regressor, "alpha", None)
        if isinstance(level, (int, float)) and not math.isclose(level, alpha):
            raise ValueError(
                f"critical_value_regressor estimates C(y) at alpha={level:g}, but "
                f"WaldoConformal has alpha={alpha:g}: give both the same level"
            )
        if int(n_samples) < 2:
            raise ValueError(f"n_samples must be at least 2, got {n_samples}")
        if int(grid_size) < 2:
            raise ValueError(f"grid_size must be at least 2, got {grid_size}")
        self.alpha = float(alpha)
        self.critical_value_fn = critical_value_fn
        self.critical_value_regressor = critical_value_regressor
        self.covariance_type = covariance_type
        self.n_samples = int(n_samples)
        self.grid_size = int(grid_size)
        self.min_variance = float(min_variance)
        self.q_hat: Optional[Tensor] = None
        self._critical: Optional[_Critical] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @property
    def threshold(self) -> Optional[Tensor]:
        """Global split-conformal threshold of the scores (``None`` before :meth:`fit`)."""
        return self.q_hat

    def _moments(self, pred: Distribution) -> tuple[Tensor, Tensor]:
        full = self.covariance_type == "full"
        return _moments(pred, full, self.n_samples, type(self).__name__)

    @records_fit
    def fit(self, pred: Distribution, y: Tensor, *, rows: Optional[Tensor] = None) -> Self:
        """Calibrate the critical value on held-out rows.

        Args:
            pred: Predictive distributions of the rows, batch ``[n]`` and event ``[]``
                or ``[d]`` (see the class docstring).
            y: Targets, ``[n]`` or ``[n, d]``.
            rows: Optional integer ids of the rows, compared with the ids that
                upstream objects were fitted with.

        Raises:
            ValueError: when some of these rows were used to fit an object upstream
                of ``pred``, or when they are too few for ``alpha`` and the critical
                value is constant.
        """
        who = type(self).__name__
        mean, cov = self._moments(pred)
        value_shape = torch.Size(pred.batch_shape + pred.event_shape)
        target = _out.target_like(y, value_shape, mean.device, who).to(mean.dtype)
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, who, cross_fits=False)
        target = target.reshape(mean.shape).detach()
        scores = _wald(mean, _regularized(cov, self.min_variance), target).detach()
        self.q_hat = finite_sample_quantile(scores, self.alpha)
        if self.critical_value_regressor is not None:
            self.critical_value_regressor.fit(target, scores)
        self._critical = _Critical(
            self.q_hat, self.critical_value_fn, self.critical_value_regressor
        )
        if self._critical.constant:
            _out.require_finite(self.q_hat, self.alpha, mean.shape[0], who, False)
        self._rows = (keys, ids)
        return self

    def critical_value(self, target: Tensor) -> Tensor:
        """Critical value ``C(y)`` at targets ``[M]`` or ``[M, d]``: ``[M]``."""
        if self._critical is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before use")
        return self._critical(target if target.dim() > 1 else target.unsqueeze(-1))

    def __call__(self, pred: Distribution) -> Distribution:
        """The input distribution carrying its calibrated WALDO regions, for
        :func:`~torchregress.distributions.contains` and
        :func:`~torchregress.distributions.interval`.

        Args:
            pred: Predictive distributions of new rows, of the kind passed to
                :meth:`fit`.
        """
        who = type(self).__name__
        if self._critical is None:
            raise RuntimeError(f"{who} must be fitted before use: call fit(pred, y) first")
        mean, cov = self._moments(pred)
        carried = _WaldoSet(
            mean,
            _regularized(cov, self.min_variance),
            self._critical,
            pred.event_shape,
            self.alpha,
            self.grid_size,
        )
        out = _out.set_level(_out.with_set(pred, carried), self.alpha)
        return mark(out, pred, self)
