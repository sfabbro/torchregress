r"""Post-hoc calibration of predictive distributions.

Every calibrator is fitted on held-out calibration rows and then called on
predictions::

    cal = PITCalibrator().fit(model(x_cal), y_cal)
    calibrated = cal(model(x_test))  # a torch Distribution

:class:`VarianceTemperatureScaler` and :class:`PITCalibrator` (and
:class:`BinnedPITCalibrator`) take and return distributions;
:class:`IsotonicMeanCalibrator` takes a distribution or a tensor of point
predictions and returns the same kind; :class:`VarianceRestoringCalibrator` maps
point predictions. Calls chain as ordinary Python, ``pit(scaler(model(x)))``. Each
fitted object remembers its calibration rows, and the predictions it returns carry
them, so that a conformal predictor downstream can refuse to reuse them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal, StudentT

from torchregress._rows import mark, records_fit, row_keys
from torchregress.distributions._affine import scale_about, shift
from torchregress.distributions._recalibrated import Recalibrated, pit_map
from torchregress.distributions.operators import _cdf
from torchregress.distributions.pytree import _reference_tensor
from torchregress.utils.tensor_ops import _MAD_TO_SIGMA, _median
from torchregress.utils.validation import _values_checked

_NO_ROWS: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)


def _distribution(dist: Any, who: str) -> Distribution:
    if not isinstance(dist, Distribution):
        raise TypeError(
            f"{who} takes a torch.distributions.Distribution, got {type(dist).__name__}"
        )
    return dist


def _mean_var(dist: Distribution, who: str) -> tuple[Tensor, Tensor]:
    """``dist.mean`` and ``dist.variance``, with an error that names the calibrator."""
    _distribution(dist, who)
    try:
        return dist.mean, dist.variance
    except NotImplementedError as err:
        raise TypeError(
            f"{who} needs the mean and variance of {type(dist).__name__}, which has none"
        ) from err


def _continuous(dist: Distribution, who: str) -> None:
    """Refuse a discrete distribution, which an affine map would take off its support."""
    base = dist.base_dist if isinstance(dist, Independent) else dist
    try:
        discrete = bool(getattr(base.support, "is_discrete", False))
    except NotImplementedError:
        discrete = False
    if discrete:
        raise TypeError(f"{who} needs a continuous distribution; {type(base).__name__} is discrete")


def _target(y: Any, like: Tensor, who: str) -> Tensor:
    target = torch.as_tensor(y, device=like.device)
    if target.shape != like.shape:
        raise ValueError(
            f"{who}: y has shape {tuple(target.shape)}, the predictions "
            f"{tuple(like.shape)} (batch then event axes)"
        )
    return target


def _pit_values(dist: Any, y: Any, who: str) -> Tensor:
    """PIT values ``F(y)`` of a continuous scalar-event distribution (per component of
    an ``Independent`` one)."""
    _distribution(dist, who)
    base = dist.base_dist if isinstance(dist, Independent) else dist
    if base.event_shape:
        raise TypeError(
            f"{who} recalibrates scalar targets; take marginal(dist, j) of a joint "
            "distribution first"
        )
    _continuous(dist, who)
    ref = _reference_tensor(base)
    target = torch.as_tensor(y, device=ref.device)
    if target.shape != dist.batch_shape + dist.event_shape:
        raise ValueError(
            f"{who}: y has shape {tuple(target.shape)}, the predictions "
            f"{tuple(dist.batch_shape + dist.event_shape)}"
        )
    with torch.no_grad():
        return _cdf(base, target.to(ref.dtype))


def _point(pred: Any, who: str) -> Tensor:
    """Point predictions: a tensor as it is, or the mean of a distribution."""
    if isinstance(pred, Distribution):
        try:
            return pred.mean
        except NotImplementedError as err:
            raise TypeError(
                f"{who} needs the mean of {type(pred).__name__}, which has none"
            ) from err
    return torch.as_tensor(pred)


def _points_only(pred: Any) -> Tensor:
    if isinstance(pred, Distribution):
        raise TypeError(
            "VarianceRestoringCalibrator maps point predictions (tensors). A calibrated "
            "predictive distribution already has the targets' marginal as its average "
            "over rows; use VarianceTemperatureScaler or PITCalibrator on it, or pass "
            "dist.mean."
        )
    return torch.as_tensor(pred)


@dataclass
class VarianceTemperatureScaler:
    """Scalar variance-temperature calibration of a predictive distribution.

    ``fit(dist, y)`` fits ``T`` (and optionally an additive variance floor ``f``) by
    the Gaussian negative log-likelihood of the predictive mean and variance on a
    held-out calibration split, so that the calibrated predictive variance is
    ``T * var + f``. Calling the fitted scaler on a distribution returns a ``Normal``
    with that variance for a ``Normal`` input, and otherwise the input family rescaled
    about its mean to that variance (any family with a mean and a variance works, and
    ``Independent`` ones are rescaled per component).

    Two optional extensions of the scalar temperature, both off by default:

    * ``target_var``: per-sample variance of a *noisy* target (labels with their
      own uncertainty). The likelihood then uses ``T * pred_var + f + target_var``
      (the label noise convolved with the prediction, as
      :func:`~torchregress.distributions.convolve` gives it), so label noise is not
      attributed to the model. The calibrated distribution describes the noise-free
      target.
    * ``fit_floor``: also fit ``f >= 0``. A temperature alone cannot represent an
      error budget with a floor (e.g. template or systematics error added to
      a photon-noise error), which shows up as under-coverage for the
      best-measured samples and over-coverage for the worst.

    * ``inlier_prob``: per-sample prior probability that the target is a draw
      from the predictive at all (e.g. a label-confidence score such as a
      redshift catalogue's probability that the redshift is right). The rest
      come from a broad outlier density ``outlier_density`` (default: uniform
      over the span of the observed residuals), and the fit maximises the
      mixture likelihood ``pi N(y; mu, T var + f) + (1 - pi) q``, so wrong
      labels inflate neither ``T`` nor ``f``. Without ``fit_floor`` or
      ``target_var`` this is solved by EM (closed-form ``T`` updates from the
      inlier responsibilities); otherwise Adam minimises the mixture NLL.

    * ``fit_power``: also fit an exponent ``c``, so that the calibrated variance is
      ``T * v0 * (pred_var / v0) ** (1 + c) + f`` with ``v0`` the median predicted
      variance of the calibration split (stored as ``power_unit``). ``c < 0``
      widens the sharpest predictions relative to the broadest, which a floor
      alone does only at the very small end.
    * ``tails="student_t"``: the calibrated predictive is a Student t centred on
      the mean, with scale ``sqrt(T * var + f)`` and ``df`` degrees of freedom
      fitted with the rest, for residuals with heavier tails than a Gaussian (a
      Gaussian that matches the 68 % interval then under-covers the 95 % one).
      :func:`~torchregress.distributions.interval` gives central intervals of
      either.

    ``clip`` drops calibration samples whose residual lies more than ``clip``
    robust standard deviations (1.482602218505602 MAD) from the median before fitting, so
    a few catastrophic failures do not set the scale. This is a trade-off: the
    variance is then fitted *without* the outliers, so outliers met at test time
    are scored against a narrower predictive distribution (better CRPS and
    coverage of the bulk, worse NLL on the outliers).

    Without ``target_var``, ``fit_floor`` or a preset ``variance_floor`` the
    Gaussian NLL optimum is available in closed form,
    ``T = mean((y - mu)^2 / pred_var)``, and is returned exactly (no
    iterations). Otherwise the closed-form value seeds an Adam optimisation
    over ``log T`` (and ``log f``).

    ``T`` is not bounded by default. ``temperature_bounds=(t_min, t_max)``
    constrains it (the constrained optimum is the projection of the
    unconstrained one in the closed-form case, and Adam iterates are projected
    onto the box otherwise). Versions before 0.3 silently clamped ``T`` to
    ``[0.05, 20]``; pass ``temperature_bounds=(0.05, 20.0)`` to reproduce that.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import VarianceTemperatureScaler
        >>> _ = torch.manual_seed(0)
        >>> mean = torch.randn(500)
        >>> y = mean + 2.0 * torch.randn(500)  # true variance 4, model says 1
        >>> scaler = VarianceTemperatureScaler().fit(Normal(mean, 1.0), y)
        >>> calibrated = scaler(Normal(torch.zeros(3), 1.0))  # a Normal again
        >>> bool(calibrated.variance.mean() > 2.0)
        True

    References
    ----------
    .. [1] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration
       of Modern Neural Networks. In *ICML 2017*. https://arxiv.org/abs/1706.04599
    .. [2] Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate Uncertainties for
       Deep Learning Using Calibrated Regression. In *ICML 2018*.
       https://arxiv.org/abs/1807.00263
    """

    temperature: float = 1.0
    eps: float = 1e-8
    variance_floor: float = 0.0
    power: float = 0.0
    power_unit: float = 1.0
    df: float = math.inf

    def __post_init__(self) -> None:
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = _NO_ROWS

    @records_fit
    def fit(
        self,
        dist: Distribution,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        max_iter: int | None = None,
        lr: float = 0.05,
        target_var: Tensor | None = None,
        fit_floor: bool = False,
        clip: float | None = None,
        temperature_bounds: tuple[float, float] | None = None,
        inlier_prob: Tensor | None = None,
        outlier_density: float | Tensor | None = None,
        fit_power: bool = False,
        tails: str = "gaussian",
    ) -> "VarianceTemperatureScaler":
        """Fit the temperature (and optionally the floor) on a calibration split.

        Parameters
        ----------
        dist : Distribution
            Predictions on the calibration rows; only their ``mean`` and
            ``variance`` enter the fit.
        y : Tensor
            Targets, shaped like ``dist.mean``.
        rows : Tensor, optional
            Integer ids of the calibration rows, checked by conformal predictors
            downstream as well as the fingerprint of the rows themselves.
        max_iter : int, optional
            Adam iterations when no closed form applies (default 200, or 2000
            with ``fit_power`` or Student t tails, which add slow directions).
        lr : float
            Adam learning rate (on ``log T`` / ``log f``).
        target_var : Tensor, optional
            Per-sample variance of noisy targets, added to the likelihood only.
        fit_floor : bool
            Also fit an additive variance floor ``f >= 0``.
        clip : float, optional
            Drop samples with residuals beyond ``clip`` robust sigmas first.
        temperature_bounds : tuple of float, optional
            ``(t_min, t_max)`` box for ``T``; ``None`` (default) leaves it free.
        inlier_prob : Tensor, optional
            Per-sample prior probability in ``[0, 1]`` that the target is a draw
            from the predictive; the rest follow ``outlier_density``.
        outlier_density : float or Tensor, optional
            Density of the outlier component in target units (scalar or per
            sample). Default with ``inlier_prob``: ``1 / (max r - min r)`` over
            the residuals ``r = target - pred_mean`` that are kept.
        fit_power : bool
            Also fit the exponent ``c`` of ``(pred_var / v0) ** (1 + c)``.
        tails : {"gaussian", "student_t"}
            Family of the calibrated predictive; ``"student_t"`` also fits ``df``.

        Returns
        -------
        VarianceTemperatureScaler
            ``self``, fitted.
        """
        who = "VarianceTemperatureScaler.fit"
        pred_mean, pred_var = _mean_var(dist, who)
        target = _target(y, pred_mean, who)
        self._fit_moments(
            pred_mean,
            pred_var,
            target,
            max_iter=max_iter,
            lr=lr,
            target_var=target_var,
            fit_floor=fit_floor,
            clip=clip,
            temperature_bounds=temperature_bounds,
            inlier_prob=inlier_prob,
            outlier_density=outlier_density,
            fit_power=fit_power,
            tails=tails,
        )
        self._rows = row_keys(dist, target, rows)
        return self

    def _fit_moments(
        self,
        pred_mean: Tensor,
        pred_var: Tensor,
        target: Tensor,
        *,
        max_iter: int | None,
        lr: float,
        target_var: Tensor | None,
        fit_floor: bool,
        clip: float | None,
        temperature_bounds: tuple[float, float] | None,
        inlier_prob: Tensor | None,
        outlier_density: float | Tensor | None,
        fit_power: bool,
        tails: str,
    ) -> None:
        if target_var is not None and target_var.shape != pred_var.shape:
            raise ValueError("target_var must share shape with pred_var")
        if clip is not None and not clip > 0:
            raise ValueError("clip must be positive")
        if inlier_prob is not None:
            if inlier_prob.shape != pred_var.shape:
                raise ValueError("inlier_prob must share shape with pred_var")
            if bool(((inlier_prob < 0) | (inlier_prob > 1)).any()):
                raise ValueError("inlier_prob must lie in [0, 1]")
        elif outlier_density is not None:
            raise ValueError("outlier_density needs inlier_prob")
        if tails not in ("gaussian", "student_t"):
            raise ValueError("tails must be 'gaussian' or 'student_t'")
        student = tails == "student_t"
        if max_iter is None:
            max_iter = 2000 if fit_power or student else 200
        if temperature_bounds is not None:
            t_lo, t_hi = (float(b) for b in temperature_bounds)
            if not 0.0 < t_lo <= t_hi:
                raise ValueError("temperature_bounds must satisfy 0 < t_min <= t_max")
            log_bounds: tuple[float, float] | None = (math.log(t_lo), math.log(t_hi))
        else:
            log_bounds = None

        mean = pred_mean.detach().double()
        # ``eps`` is applied after rescaling to the typical variance below, so a
        # target measured in tiny units (variances ~1e-10) is not clamped.
        var = pred_var.detach().double().clamp_min(torch.finfo(torch.float64).tiny)
        y = target.detach().double()
        noise = (
            torch.zeros_like(var)
            if target_var is None
            else target_var.detach().double().clamp_min(0.0)
        )
        keep = torch.isfinite(mean) & torch.isfinite(var) & torch.isfinite(y)
        keep &= torch.isfinite(noise)
        prior = None if inlier_prob is None else inlier_prob.detach().double()
        if prior is not None:
            keep &= torch.isfinite(prior)
        if clip is not None:
            residual = (y - mean)[keep]
            centre = _median(residual)
            robust = _MAD_TO_SIGMA * _median((residual - centre).abs())
            if float(robust) > 0:
                keep &= (y - mean - centre).abs() <= clip * robust
        if int(keep.sum()) < 2:
            raise ValueError("need at least two finite calibration samples")
        mean, var, y, noise = mean[keep], var[keep], y[keep], noise[keep]
        log_q = None
        if prior is not None:
            prior = prior[keep]
            if outlier_density is None:
                span = float((y - mean).max() - (y - mean).min())
                if not span > 0:
                    raise ValueError("residuals have no spread for the default outlier_density")
                q = torch.full_like(y, 1.0 / span)
            else:
                q = torch.as_tensor(outlier_density, dtype=torch.float64).to(y.device)
                q = q.expand_as(keep)[keep] if q.dim() > 0 else torch.full_like(y, float(q))
                if not bool((q > 0).all()) or not bool(torch.isfinite(q).all()):
                    raise ValueError("outlier_density must be positive and finite")

        # Work in units of the typical predicted variance, so the optimiser sees
        # O(1) numbers whatever the physical scale of the target.
        unit = _median(var).clamp_min(torch.finfo(torch.float64).tiny)
        var_u, noise_u = (var / unit).clamp_min(self.eps), noise / unit
        residual_sq = (y - mean) ** 2 / unit
        floor_u = self.variance_floor / float(unit)
        if prior is not None:
            # the outlier density in the scaled residual units r / sqrt(unit)
            log_q = torch.log(q * unit.sqrt())
            log_in, log_out = torch.log(prior), torch.log1p(-prior)

        def nll_terms(total: Tensor, df: Tensor | None = None) -> Tensor:
            if df is None:
                dens = -0.5 * (torch.log(total) + residual_sq / total + math.log(2.0 * math.pi))
            else:  # Student t with scale^2 ``total``
                dens = (
                    torch.lgamma((df + 1.0) / 2.0)
                    - torch.lgamma(df / 2.0)
                    - 0.5 * torch.log(df * math.pi * total)
                    - (df + 1.0) / 2.0 * torch.log1p(residual_sq / (df * total))
                )
            if log_q is None:
                return -dens
            return -torch.logaddexp(log_in + dens, log_out + log_q)

        def project(log_t_value: float) -> float:
            if log_bounds is None:
                return log_t_value
            return min(max(log_t_value, log_bounds[0]), log_bounds[1])

        # M-CAL-002: closed-form NLL optimum of T * var (moment-corrected for
        # label noise and a preset floor); exact when neither is present.
        excess = (residual_sq - noise_u - floor_u).clamp_min(0.0) / var_u
        t_closed = float(excess.mean())
        exact = target_var is None and not fit_floor and floor_u == 0.0
        exact = exact and not fit_power and not student
        self.power, self.power_unit, self.df = 0.0, 1.0, math.inf
        if exact and prior is not None and log_q is not None:
            # EM: inlier responsibilities, then the weighted closed-form T.
            t_em = float((prior * excess).sum() / prior.sum().clamp_min(1e-300))
            t_em = t_em if t_em > 0.0 else self.temperature
            for _ in range(max(max_iter, 1000)):
                total = (var_u * t_em).clamp_min(self.eps)
                gauss = -0.5 * (torch.log(total) + residual_sq / total + math.log(2.0 * math.pi))
                resp = torch.sigmoid(log_in + gauss - (log_out + log_q))
                new = float((resp * excess).sum() / resp.sum().clamp_min(1e-300))
                new = math.exp(project(math.log(new))) if new > 0.0 else t_em
                done = abs(new - t_em) <= 1e-10 * max(t_em, 1e-300)
                t_em = new
                if done:
                    break
            self.temperature = t_em
            return
        if prior is not None:
            t_closed = float((prior * excess).sum() / prior.sum().clamp_min(1e-300))
        if exact and t_closed > 0.0:
            # The NLL is convex in log T, so projecting the optimum onto the
            # bounds gives the constrained optimum.
            self.temperature = math.exp(project(math.log(t_closed)))
            return
        log_t0 = math.log(t_closed) if t_closed > 0.0 else math.log(self.temperature)

        log_t = torch.nn.Parameter(torch.tensor(project(log_t0), dtype=torch.float64))
        parameters = [log_t]
        log_f = None
        if fit_floor:
            start = max(floor_u, 1e-2)
            log_f = torch.nn.Parameter(torch.tensor(math.log(start), dtype=torch.float64))
            parameters.append(log_f)
        c = None
        if fit_power:
            c = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
            parameters.append(c)
        log_df = None
        if student:
            log_df = torch.nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float64))
            parameters.append(log_df)
        optimizer = torch.optim.Adam(parameters, lr=lr)
        log_var_u = torch.log(var_u)

        def total_variance() -> Tensor:
            t = torch.exp(log_t)
            floor = (
                torch.exp(log_f)
                if log_f is not None
                else torch.tensor(floor_u, dtype=torch.float64)
            )
            scaled = var_u if c is None else torch.exp((1.0 + c) * log_var_u)
            return (scaled * t + floor + noise_u).clamp_min(self.eps)

        for _ in range(max_iter):
            optimizer.zero_grad(set_to_none=True)
            total = total_variance()
            loss = nll_terms(total, None if log_df is None else torch.exp(log_df)).mean()
            loss.backward()
            optimizer.step()
            if log_bounds is not None:
                with torch.no_grad():
                    log_t.clamp_(log_bounds[0], log_bounds[1])

        self.temperature = float(torch.exp(log_t).item())
        if log_f is not None:
            self.variance_floor = float(torch.exp(log_f).item() * float(unit))
        if c is not None:
            self.power, self.power_unit = float(c.item()), float(unit)
        if log_df is not None:
            self.df = float(torch.exp(log_df).item())

    def _variance(self, pred_var: Tensor) -> Tensor:
        """Calibrated variance ``T * var + f`` (``T * v0 * (var / v0) ** (1 + c) + f``
        with a fitted power), clamped below at ``eps``, in the caller's variance units."""
        if self.power == 0.0:
            scaled = pred_var * self.temperature
        else:
            v0 = self.power_unit
            scaled = self.temperature * v0 * (pred_var / v0) ** (1.0 + self.power)
        return (scaled + self.variance_floor).clamp_min(self.eps)

    def __call__(self, dist: Distribution) -> Distribution:
        """The calibrated predictive distribution.

        A ``Normal`` with variance ``T * var + f`` for a ``Normal`` input, otherwise the
        input family rescaled about its mean to that variance; with
        ``tails="student_t"`` a Student t centred on the mean with squared scale
        ``T * var + f`` (its variance is ``df / (df - 2)`` times larger for ``df > 2``).
        An unfitted scaler (``T = 1``, no floor) returns the input's law unchanged.
        """
        mean, var = _mean_var(dist, "VarianceTemperatureScaler")
        _continuous(dist, "VarianceTemperatureScaler")
        calibrated = self._variance(var)
        base = dist.base_dist if isinstance(dist, Independent) else dist
        if math.isinf(self.df) and type(base) is not Normal:
            tiny = torch.finfo(var.dtype).tiny
            out = scale_about(dist, mean, (calibrated / var.clamp_min(tiny)).sqrt())
            return mark(out, dist, self)
        # Built from the calibrated variance itself, which a rescaling cannot reach
        # where the input variance is zero.
        if math.isinf(self.df):
            out = Normal(mean, calibrated.sqrt(), validate_args=False)
        else:
            df = torch.full_like(mean, self.df)
            out = StudentT(df, mean, calibrated.sqrt(), validate_args=False)
        if dist.event_shape:
            out = Independent(out, len(dist.event_shape), validate_args=False)
        return mark(out, dist, self)


@dataclass
class IsotonicMeanCalibrator:
    """Isotonic regression calibrator of the predictive mean.

    ``fit(pred, y)`` fits the least-squares non-decreasing map ``g`` from point
    predictions (a tensor, or the ``mean`` of a distribution) to targets. Calling
    the fitted calibrator on a tensor returns ``g(pred)``; on a distribution it
    returns the distribution shifted so that its mean is ``g(mean)``, its shape
    unchanged (the same family for location-scale families).

    ``g`` comes from the Pool Adjacent Violators Algorithm (PAVA), run directly on
    PyTorch tensors so no scikit-learn dependency is required. The fit reproduces
    ``sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")``:

    1. targets sharing the same prediction are averaged (ties are pooled, with
       the tie counts as weights);
    2. weighted PAVA merges adjacent blocks that violate monotonicity;
    3. each block is stored by its first and last prediction (the
       ``X_thresholds_`` of scikit-learn), so the map returns the block value
       on the whole block and interpolates linearly *between* blocks.

    ``out_of_bounds="clip"`` (default) holds the end values outside the
    training range; any other value extrapolates the end segments linearly.

    Example:
        >>> import torch
        >>> from torchregress.calibration import IsotonicMeanCalibrator
        >>> _ = torch.manual_seed(0)
        >>> pred = torch.rand(300)
        >>> y = pred**2 + 0.05 * torch.randn(300)  # monotone but biased predictions
        >>> cal = IsotonicMeanCalibrator().fit(pred, y)
        >>> cal(torch.tensor([0.1, 0.5, 0.9])).shape
        torch.Size([3])

    References
    ----------
    .. [1] Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate
       multiclass probability estimates. In *KDD 2002*. https://doi.org/10.1145/775047.775151
    .. [2] Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D. (1972).
       *Statistical Inference under Order Restrictions*. Wiley.
    """

    out_of_bounds: str = "clip"

    def __post_init__(self) -> None:
        self._x: Tensor | None = None
        self._y: Tensor | None = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = _NO_ROWS

    @staticmethod
    def _pava(x: Tensor | np.ndarray, y: Tensor | np.ndarray) -> tuple[Any, Any]:
        """Isotonic fit; returns block thresholds ``(x_thresholds, y_thresholds)``.

        Each PAVA block contributes its first and last (unique) ``x`` with the
        block mean as value; single-point blocks contribute one point.
        """
        is_numpy = isinstance(x, np.ndarray)
        x_t = torch.as_tensor(x).detach().reshape(-1).double()
        y_t = torch.as_tensor(y).detach().reshape(-1).double()

        if x_t.numel() == 0:
            if is_numpy:
                return np.array([], dtype=float), np.array([], dtype=float)
            return x_t.clone(), y_t.clone()

        # 1. Pool ties: mean target per unique prediction, counts as weights.
        ux, inverse = torch.unique(x_t, sorted=True, return_inverse=True)
        counts = torch.zeros_like(ux).index_add_(0, inverse, torch.ones_like(y_t))
        sums = torch.zeros_like(ux).index_add_(0, inverse, y_t)
        means = (sums / counts).tolist()
        weights = counts.tolist()

        # 2. Weighted PAVA over the unique predictions (stack of blocks).
        values: list[float] = []
        block_w: list[float] = []
        first: list[int] = []
        last: list[int] = []
        for i, (m, w) in enumerate(zip(means, weights)):
            values.append(m)
            block_w.append(w)
            first.append(i)
            last.append(i)
            while len(values) >= 2 and values[-2] > values[-1]:
                v2, w2, l2 = values.pop(), block_w.pop(), last.pop()
                first.pop()
                w1 = block_w[-1]
                values[-1] = (values[-1] * w1 + v2 * w2) / (w1 + w2)
                block_w[-1] = w1 + w2
                last[-1] = l2

        # 3. Block end points (scikit-learn X_thresholds_ / y_thresholds_).
        idx: list[int] = []
        vals: list[float] = []
        for v, a, b in zip(values, first, last):
            idx.append(a)
            vals.append(v)
            if b != a:
                idx.append(b)
                vals.append(v)
        result_x = ux[torch.tensor(idx, dtype=torch.long)]
        result_y = torch.tensor(vals, dtype=torch.float64)

        if is_numpy:
            return result_x.numpy(), result_y.numpy()
        return result_x, result_y

    def _interpolate(self, x_query: Tensor) -> Tensor:
        xq = torch.as_tensor(x_query)
        if self._x is None or self._y is None:
            raise ValueError("IsotonicMeanCalibrator must be fitted before use")

        if self._x.numel() == 0:
            return torch.zeros_like(xq)

        if self._x.numel() == 1:
            val = float(self._y[0].item())
            return torch.full_like(xq, val)

        idx = torch.searchsorted(self._x, xq.contiguous()).clamp(1, len(self._x) - 1)
        x_left = self._x[idx - 1]
        x_right = self._x[idx]
        y_left = self._y[idx - 1]
        y_right = self._y[idx]

        # Thresholds are strictly increasing unique predictions, so denom > 0;
        # no absolute tolerance (it would break predictions on tiny scales).
        denom = x_right - x_left
        t = torch.where(denom > 0, (xq - x_left) / denom, torch.zeros_like(xq))

        if self.out_of_bounds == "clip":
            t = t.clamp(0.0, 1.0)
            y_out = y_left + t * (y_right - y_left)
            y_out = torch.where(xq <= self._x[0], self._y[0], y_out)
            y_out = torch.where(xq >= self._x[-1], self._y[-1], y_out)
            return y_out

        return y_left + t * (y_right - y_left)

    @records_fit
    def fit(
        self,
        pred: Union[Distribution, Tensor],
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
    ) -> "IsotonicMeanCalibrator":
        """Fit ``g`` on calibration rows: point predictions or distributions (their
        ``mean``) and targets of the same shape. ``rows`` are optional integer row ids
        (see :class:`VarianceTemperatureScaler`)."""
        point = _point(pred, "IsotonicMeanCalibrator.fit")
        target = _target(y, point, "IsotonicMeanCalibrator.fit")
        self._x, self._y = self._pava(
            point.detach().reshape(-1).double(), target.reshape(-1).double()
        )
        self._rows = row_keys(pred, target, rows)
        return self

    def _map(self, point: Tensor) -> Tensor:
        x = point.detach().reshape(-1).double()
        return self._interpolate(x).reshape(point.shape).to(point.dtype)

    def __call__(self, pred: Union[Distribution, Tensor]) -> Union[Distribution, Tensor]:
        """``g(pred)`` for a tensor; for a distribution, the distribution shifted by
        ``g(mean) - mean``."""
        if isinstance(pred, Distribution):
            mean = _point(pred, "IsotonicMeanCalibrator")
            _continuous(pred, "IsotonicMeanCalibrator")
            return mark(shift(pred, self._map(mean) - mean.detach()), pred, self)
        point = torch.as_tensor(pred)
        return mark(self._map(point), point, self)


@dataclass
class PITCalibrator:
    r"""Recalibrates a predictive distribution through its PIT values (Kuleshov et al. 2018).

    ``fit(dist, y)`` takes the probability integral transform :math:`u = F(y)` of
    held-out rows and builds :math:`R`, the empirical CDF of those values (linear
    between them, with :math:`R(0) = 0` and :math:`R(1) = 1`). Calling the fitted
    calibrator on a distribution returns the distribution with CDF :math:`R(F(y))`,
    whose PIT values are uniform on rows like the calibration rows, so its central
    intervals have their nominal coverage on average. ``Independent`` distributions
    are recalibrated per component with one map. PIT values are clamped to
    ``[eps, 1 - eps]`` before fitting.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import PITCalibrator
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = 2.0 * torch.randn(2000)  # the model below is too narrow by half
        >>> cal = PITCalibrator().fit(Normal(torch.zeros(2000), 1.0), y)
        >>> lo, hi = interval(cal(Normal(torch.zeros(1), 1.0)), alpha=0.1)
        >>> bool(abs(hi.item() - 1.645 * 2.0) < 0.3)  # the true 95 % quantile
        True

    References
    ----------
    .. [1] Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate Uncertainties for
       Deep Learning Using Calibrated Regression. In *ICML 2018*.
       https://arxiv.org/abs/1807.00263
    """

    eps: float = 1e-6

    def __post_init__(self) -> None:
        self._map: Optional[tuple[tuple[float, ...], tuple[float, ...]]] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = _NO_ROWS

    @records_fit
    def fit(
        self, dist: Distribution, y: Tensor, *, rows: Optional[Tensor] = None
    ) -> "PITCalibrator":
        """Fit the map on calibration rows: predictions ``dist`` (continuous, scalar
        event or ``Independent``) and targets ``y`` of shape ``batch + event``.
        ``rows`` are optional integer row ids (see :class:`VarianceTemperatureScaler`)."""
        pit = _pit_values(dist, y, "PITCalibrator.fit")
        self._map = pit_map(pit.clamp(self.eps, 1.0 - self.eps))
        self._rows = row_keys(dist, y, rows)
        return self

    def __call__(self, dist: Distribution) -> Distribution:
        """The recalibrated distribution, with CDF ``R(F(y))``."""
        if self._map is None:
            raise ValueError("PITCalibrator must be fitted before use")
        _distribution(dist, "PITCalibrator")
        if isinstance(dist, Independent):
            inner = Recalibrated(dist.base_dist, (self._map,))
            out: Distribution = Independent(
                inner, dist.reinterpreted_batch_ndims, validate_args=False
            )
        else:
            out = Recalibrated(dist, (self._map,))
        return mark(out, dist, self)


@dataclass
class BinnedPITCalibrator:
    """PIT calibration inside covariate bins (group-conditional, Mondrian-style).

    A single :class:`PITCalibrator` restores the *marginal* uniformity of PIT
    values, but a predictor can be too wide in one part of covariate space and
    too narrow in another, and one global map then trades one against the
    other. This calibrator bins the calibration rows on a grid of covariate
    quantiles and fits one PIT map per cell, so that PIT values are uniform
    conditionally on the cell (the Mondrian taxonomy of Vovk et al. 2005,
    applied to the PIT map of Kuleshov et al. 2018). ``fit(dist, y, covariates)``
    and ``cal(dist, covariates)`` take one covariate row (``[n]`` or ``[n, d]``)
    per row of a scalar-event ``dist``; the result has CDF ``R_c(F(y))`` with the
    map of each row's cell. Covariates should be functions of the inputs or of
    the prediction (e.g. the predictive width or median), never of the target.

    ``n_bins`` is the number of quantile bins per covariate column (an int for
    every column, or one per column); cells are the product of the per-column
    bins, with edges taken from the calibration covariates. With
    ``nested=True`` the bins of each column are quantiles *within* each cell of
    the columns before it, so every cell holds about the same number of
    calibration rows even when the covariates are correlated (e.g. predictive
    median and width), where a product grid leaves cells nearly empty. ``fit``
    fails closed when a cell holds fewer than ``min_count`` calibration rows.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import BinnedPITCalibrator
        >>> _ = torch.manual_seed(0)
        >>> width = torch.rand(1000) + 0.5  # the true scale; the model says 1
        >>> y = width * torch.randn(1000)
        >>> model = Normal(torch.zeros(1000), torch.ones(1000))
        >>> cal = BinnedPITCalibrator(n_bins=4, min_count=50).fit(model, y, width)
        >>> cal(model, width).batch_shape
        torch.Size([1000])
    """

    n_bins: int | tuple[int, ...] = 5
    min_count: int = 100
    eps: float = 1e-6
    nested: bool = False

    def __post_init__(self) -> None:
        self._edges: list[Tensor] | None = None
        self._bins: tuple[int, ...] = ()
        self._maps: tuple[tuple[tuple[float, ...], tuple[float, ...]], ...] = ()
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = _NO_ROWS

    @staticmethod
    def _columns(covariates: Tensor) -> Tensor:
        c = covariates.detach().double()
        if c.ndim == 1:
            c = c[:, None]
        if c.ndim != 2:
            raise ValueError(f"covariates must be [n] or [n, d], got {tuple(covariates.shape)}")
        if _values_checked() and not torch.isfinite(c).all():
            raise ValueError("covariates must be finite")
        return c

    def cells(self, covariates: Tensor) -> Tensor:
        """Cell index of each row, in ``[0, prod(n_bins))``."""
        if self._edges is None:
            raise ValueError("BinnedPITCalibrator must be fitted before use")
        c = self._columns(covariates)
        if c.shape[1] != len(self._edges):
            raise ValueError(f"fitted on {len(self._edges)} covariate columns, got {c.shape[1]}")
        cell = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        for j, edges in enumerate(self._edges):
            cell = cell * self._bins[j] + self._column_bin(c[:, j], edges.to(c.device), cell)
        return cell

    def _column_bin(self, x: Tensor, edges: Tensor, parent: Tensor) -> Tensor:
        if not self.nested:
            return torch.bucketize(x.contiguous(), edges, right=True)
        # nested: edges [parent cells, bins - 1], one row of edges per parent cell
        return torch.searchsorted(edges[parent], x[:, None].contiguous(), right=True)[:, 0]

    @records_fit
    def fit(
        self,
        dist: Distribution,
        y: Tensor,
        covariates: Tensor,
        *,
        rows: Optional[Tensor] = None,
    ) -> "BinnedPITCalibrator":
        """Fit the cells and one PIT map per cell on calibration rows. ``rows`` are
        optional integer row ids (see :class:`VarianceTemperatureScaler`)."""
        if isinstance(dist, Independent):
            raise TypeError("BinnedPITCalibrator takes a scalar-event distribution")
        pit = _pit_values(dist, y, "BinnedPITCalibrator.fit").reshape(-1).double()
        pit = pit.clamp(self.eps, 1.0 - self.eps)
        c = self._columns(covariates).to(pit.device)
        if c.shape[0] != pit.shape[0]:
            raise ValueError(f"{pit.shape[0]} predictions but {c.shape[0]} covariate rows")
        bins = (self.n_bins,) * c.shape[1] if isinstance(self.n_bins, int) else tuple(self.n_bins)
        if len(bins) != c.shape[1] or min(bins) < 1:
            raise ValueError(f"n_bins {self.n_bins!r} does not fit {c.shape[1]} covariate columns")
        self._bins = bins
        if self.nested:
            self._edges = []
            parent = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
            for j, b in enumerate(bins):
                n_parent = math.prod(bins[:j])
                levels = torch.linspace(0, 1, b + 1, dtype=c.dtype, device=c.device)[1:-1]
                edge_rows = []
                for k in range(n_parent):
                    x = c[parent == k, j]
                    if x.numel() < max(self.min_count, 1):
                        raise ValueError(
                            f"column {j}: parent cell {k} holds {x.numel()} calibration rows "
                            f"(< min_count={self.min_count}); use fewer bins"
                        )
                    edge_rows.append(torch.quantile(x, levels))
                edges = torch.stack(edge_rows) if b > 1 else c.new_zeros((n_parent, 0))
                self._edges.append(edges)
                parent = parent * b + self._column_bin(c[:, j], edges, parent)
        else:
            self._edges = [
                torch.quantile(
                    c[:, j],
                    torch.linspace(0, 1, b + 1, dtype=c.dtype, device=c.device)[1:-1],
                )
                for j, b in enumerate(bins)
            ]
        cell = self.cells(c)
        counts = torch.bincount(cell, minlength=math.prod(bins))
        if int(counts.min()) < self.min_count:
            k = int(counts.argmin())
            raise ValueError(
                f"cell {k} holds {int(counts[k])} calibration rows (< min_count={self.min_count}); "
                "use fewer bins"
            )
        self._maps = tuple(pit_map(pit[cell == k]) for k in range(counts.numel()))
        self._rows = row_keys(dist, y, rows)
        return self

    def __call__(self, dist: Distribution, covariates: Tensor) -> Distribution:
        """The recalibrated distribution: CDF ``R_c(F(y))`` with each row's cell ``c``."""
        _distribution(dist, "BinnedPITCalibrator")
        if dist.event_shape or isinstance(dist, Independent):
            raise TypeError("BinnedPITCalibrator takes a scalar-event distribution")
        cell = self.cells(covariates)
        n = int(torch.Size(dist.batch_shape).numel())
        if cell.shape[0] != n:
            raise ValueError(f"{n} predictions but {cell.shape[0]} covariate rows")
        device = _reference_tensor(dist).device
        out = Recalibrated(dist, self._maps, cell.reshape(dist.batch_shape).to(device))
        return mark(out, dist, self, covariates=covariates)


@dataclass
class VarianceRestoringCalibrator:
    """Restore the marginal variance and tails of conditional-mean predictions.

    A predictor trained with mean-squared error estimates the conditional mean
    ``E[y | x]``. The law of total variance,

        Var(y) = Var(E[y | x]) + E[Var(y | x)],

    implies that such predictions are generically *under-dispersed*: the target
    noise term is not represented, the marginal variance of the predictions is
    smaller than that of the targets, and extreme targets (e.g. stars with
    ``[Fe/H] < -2.5``) are compressed toward the bulk. This calibrator re-shapes
    the point predictions themselves so that their marginal distribution
    matches the calibration-target distribution. It provides two maps:

    * ``method="affine"`` (moment matching): with prior mean ``mu0`` (default
      ``mean(target)``) and ``s = sqrt(Var(target) / Var(pred))``,

          T(z) = mu0 + s * (z - mu0).

      Fitted attributes are ``prior_mean_`` (``mu0``) and ``scale_`` (``s``).
      The variance ratio is matched exactly by construction; the mean moves by
      the same stretch, so it equals the target mean only when the fit
      predictions are already centred on ``mu0``.
    * ``method="quantile"`` (1-D optimal transport): sort the calibration
      predictions and targets as ``x_(1) <= ... <= x_(n)`` and
      ``y_(1) <= ... <= y_(n)``; between the pairs ``(x_(i), y_(i))`` the map is
      the piecewise-linear monotone interpolant, continued beyond the
      calibration range according to ``out_of_bounds``. In one dimension the
      monotone map is the W2-optimal transport map between the empirical
      marginals, and it reproduces the calibration marginal exactly. Fitted
      attributes are the sorted grids ``_x`` and ``_y``.

    .. warning::
       Marginal matching is *not* conditional-mean calibration. For a perfectly
       calibrated MSE-optimal predictor (``E[y | z] = z``), the missing spread
       is irreducible target noise: stretching restores the marginal variance
       and tails but increases the MSE (by about ``(s - 1)^2 Var(pred)`` for the
       affine map). For an attenuated / under-dispersed predictor
       (``pred = rho * y + noise`` with ``rho < 1``) it can reduce both the
       Wasserstein-1 distance and the MSE. There is no unconditional
       improvement guarantee, so :meth:`describe` reports ``mse_before`` and
       ``mse_after`` next to the marginal diagnostics. Use this calibrator when
       the *population* distribution of predictions is the quantity of interest
       (e.g. population-level metallicity studies), not as a free fix for
       conditional bias.

    It maps point predictions only (``fit(pred, y)`` and ``cal(pred)`` on
    tensors). A calibrated predictive distribution already has the marginal of
    the targets as its average over rows: sample it, or calibrate it with
    :class:`VarianceTemperatureScaler` or :class:`PITCalibrator`.

    A per-sample heteroscedastic rescaling, ``sigma * sqrt(1 + sigma**2 /
    Var(mu))``, was considered for the original audit but is intentionally not
    implemented: it is an ad hoc rule rather than the solution of a transport or
    moment-matching objective and it diverges where the predicted-mean variance
    is small. Global moment matching and the 1-D optimal-transport map are the
    principled versions of the same intuition.

    Parameters
    ----------
    method : {"affine", "quantile"}
        Moment matching (two parameters) or 1-D optimal transport (fully
        non-parametric) marginal matching.
    out_of_bounds : {"clip", "linear"}
        ``"clip"`` (default) holds the end values outside the calibration
        prediction range; ``"linear"`` extrapolates the end segments linearly.
        Only used by ``method="quantile"``.
    eps : float
        Small positive floor in target-variance (squared-target) units, used as
        a denominator guard for the affine scale and for the ratios reported by
        :meth:`describe`. Lower it when targets live on tiny scales.

    Example:
        >>> import torch
        >>> from torchregress.calibration import VarianceRestoringCalibrator
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(500)
        >>> pred = 0.5 * y + 0.1 * torch.randn(500)  # shrunk toward the mean
        >>> cal = VarianceRestoringCalibrator().fit(pred, y)
        >>> bool(cal(pred).std() > pred.std())
        True

    References
    ----------
    .. [1] Villani, C. (2009). *Optimal Transport: Old and New*. Grundlehren der
       mathematischen Wissenschaften 338. Springer.
    .. [2] Peyre, G., & Cuturi, M. (2019). Computational Optimal Transport.
       *Foundations and Trends in Machine Learning*, 11(5-6), 355-607.
    .. [3] Kuleshov, V., Fenner, N., & Ermon, S. (2018). Accurate Uncertainties
       for Deep Learning Using Calibrated Regression. In *ICML 2018*.
       https://arxiv.org/abs/1807.00263
    .. [4] Casella, G., & Berger, R. L. (2002). *Statistical Inference*
       (2nd ed.). Duxbury. (Law of total variance.)
    """

    method: str = "affine"
    out_of_bounds: str = "clip"
    eps: float = 1e-8

    def __post_init__(self) -> None:
        self.prior_mean_: float | None = None
        self.scale_: float | None = None
        self._x: Tensor | None = None
        self._y: Tensor | None = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = _NO_ROWS

    def _validate_hyperparameters(self) -> None:
        if self.method not in ("affine", "quantile"):
            raise ValueError(f"unknown method {self.method!r}; expected 'affine' or 'quantile'")
        if self.method == "quantile" and self.out_of_bounds not in ("clip", "linear"):
            raise ValueError(
                f"unknown out_of_bounds {self.out_of_bounds!r}; expected 'clip' or 'linear'"
            )
        if not self.eps > 0:
            raise ValueError("eps must be positive")

    @records_fit
    def fit(
        self,
        pred: Tensor,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        prior_mean: float | Tensor | None = None,
    ) -> "VarianceRestoringCalibrator":
        """Fit the marginal map on a held-out calibration split.

        Parameters
        ----------
        pred : Tensor
            Point predictions on the calibration set (any shape; flattened).
        y : Tensor
            Targets on the calibration set (same number of elements).
        rows : Tensor, optional
            Integer ids of the calibration rows (see
            :class:`VarianceTemperatureScaler`).
        prior_mean : float or Tensor, optional
            Centre ``mu0`` of the affine map. Defaults to ``mean(target)``.
            Must be a finite scalar and is only accepted by
            ``method="affine"``.

        Returns
        -------
        VarianceRestoringCalibrator
            ``self``, fitted.

        Notes
        -----
        Non-finite pairs are dropped before fitting. At least two finite
        samples and a non-zero prediction variance are required.
        """
        self._validate_hyperparameters()
        pred_mean, target = _points_only(pred), torch.as_tensor(y)
        if pred_mean.numel() != target.numel():
            raise ValueError("pred and y must contain the same number of elements")
        if prior_mean is not None:
            if self.method != "affine":
                raise ValueError("prior_mean is only used by method='affine'")
            prior = torch.as_tensor(prior_mean, dtype=torch.float64).detach().reshape(-1)
            if prior.numel() != 1:
                raise ValueError("prior_mean must be a scalar")
            if not bool(torch.isfinite(prior).all()):
                raise ValueError("prior_mean must be finite")

        x = pred_mean.detach().reshape(-1).double()
        y = target.detach().reshape(-1).double()
        keep = torch.isfinite(x) & torch.isfinite(y)
        if int(keep.sum()) < 2:
            raise ValueError("need at least two finite calibration samples")
        x, y = x[keep], y[keep]
        var_x = float(x.var(unbiased=False))
        if not var_x > 0.0:
            raise ValueError(
                "pred_mean must have non-zero variance to fit a variance-restoring map"
            )

        self.prior_mean_ = None
        self.scale_ = None
        self._x = None
        self._y = None
        if self.method == "affine":
            var_y = float(y.var(unbiased=False))
            self.scale_ = math.sqrt(var_y / max(var_x, self.eps))
            if not math.isfinite(self.scale_):
                raise ValueError("degenerate calibration data: affine scale is not finite")
            if prior_mean is None:
                self.prior_mean_ = float(y.mean())
            else:
                self.prior_mean_ = float(torch.as_tensor(prior_mean, dtype=torch.float64))
        else:
            self._x = x.sort().values.contiguous()
            self._y = y.sort().values.contiguous()
        self._rows = row_keys(pred_mean, target, rows)
        return self

    def _affine_map(self, x: Tensor) -> Tensor:
        prior = self.prior_mean_
        scale = self.scale_
        if prior is None or scale is None:
            raise ValueError("VarianceRestoringCalibrator must be fitted before use")
        return prior + scale * (x - prior)

    def _quantile_map(self, x: Tensor) -> Tensor:
        grid_x = self._x
        grid_y = self._y
        if grid_x is None or grid_y is None:
            raise ValueError("VarianceRestoringCalibrator must be fitted before use")
        n = grid_x.numel()
        if n < 2:  # defensive; fit() requires at least two finite samples
            return torch.full_like(x, float(grid_y[0]))

        # torch.searchsorted returns n for queries beyond the last grid point.
        idx = torch.searchsorted(grid_x, x.contiguous()).clamp(1, n - 1)
        x_left = grid_x[idx - 1]
        x_right = grid_x[idx]
        y_left = grid_y[idx - 1]
        y_right = grid_y[idx]

        # Duplicate calibration predictions would give a zero width; map them to
        # the left end of the tie block (the map is not single-valued there).
        denom = x_right - x_left
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        t = torch.where(denom > 0, (x - x_left) / safe_denom, torch.zeros_like(x))

        if self.out_of_bounds == "clip":
            t = t.clamp(0.0, 1.0)
            mapped = y_left + t * (y_right - y_left)
            mapped = torch.where(x <= grid_x[0], grid_y[0], mapped)
            return torch.where(x >= grid_x[-1], grid_y[-1], mapped)
        return y_left + t * (y_right - y_left)

    def __call__(self, pred: Tensor) -> Tensor:
        """Apply the fitted marginal map to point predictions, preserving shape and
        dtype. Raises a ``ValueError`` if the calibrator has not been fitted yet."""
        self._validate_hyperparameters()
        point = _points_only(pred)
        x = point.detach().reshape(-1).double()
        if self.method == "affine":
            mapped = self._affine_map(x)
        else:
            mapped = self._quantile_map(x)
        return mark(mapped.reshape(point.shape).to(point.dtype), point, self)

    def describe(self, pred_mean: Tensor, target: Tensor) -> dict[str, float]:
        """Diagnostics of the fitted map on the data supplied by the caller.

        This is an evaluation helper, not a fitting step. It reports both the
        point-error trade-off and the marginal-distribution match, so that the
        cost of restoring the marginal is visible:

        ``mse_before`` / ``mse_after`` / ``mse_ratio``
            Mean squared error of the raw and transformed predictions.
        ``wasserstein1_before`` / ``wasserstein1_after``
            Empirical 1-Wasserstein distance between the predictions and the
            targets (equal sample sizes; sorted-pair average absolute gap).
        ``var_ratio_before`` / ``var_ratio_after``
            ``Var(pred) / Var(target)`` before and after the transform; both
            methods match it to about one after fitting.

        Non-finite pairs are dropped. The ``eps`` floor is used for ratios
        whose denominator is zero, so every returned value is finite.
        """
        if pred_mean.numel() != target.numel():
            raise ValueError("pred_mean and target must contain the same number of elements")
        raw = pred_mean.detach().reshape(-1)
        y = target.detach().reshape(-1)
        keep = torch.isfinite(raw) & torch.isfinite(y)
        if int(keep.sum()) < 2:
            raise ValueError("need at least two finite samples to describe")
        raw = raw[keep].double()
        y = y[keep].double()
        after = self(raw).double()

        mse_before = float(torch.mean((raw - y) ** 2))
        mse_after = float(torch.mean((after - y) ** 2))
        w1_before = float(torch.mean((raw.sort().values - y.sort().values).abs()))
        w1_after = float(torch.mean((after.sort().values - y.sort().values).abs()))
        var_y = float(y.var(unbiased=False))
        var_before = float(raw.var(unbiased=False))
        var_after = float(after.var(unbiased=False))
        denom = max(var_y, self.eps)
        return {
            "mse_before": mse_before,
            "mse_after": mse_after,
            "mse_ratio": mse_after / max(mse_before, self.eps),
            "wasserstein1_before": w1_before,
            "wasserstein1_after": w1_after,
            "var_ratio_before": var_before / denom,
            "var_ratio_after": var_after / denom,
        }


__all__ = [
    "VarianceTemperatureScaler",
    "IsotonicMeanCalibrator",
    "PITCalibrator",
    "BinnedPITCalibrator",
    "VarianceRestoringCalibrator",
]
