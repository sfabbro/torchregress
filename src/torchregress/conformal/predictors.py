"""
Conformal prediction for regression.

Provides standalone conformal predictors (calibration + prediction). Most
methods provide finite-sample marginal coverage guarantees ``>= 1-alpha``
under exchangeability (split/CQR/CTI/etc.). Cross-validation variants (CV+/Jackknife+) provide
``>= 1-2alpha`` (Barber et al. 2021, Thm 1). Weighted variants with the true
density ratio ``w(x) = dP_target/dP_source(x)`` provide ``>= 1-alpha`` under
covariate shift (Tibshirani et al. 2019); weights estimated on independent
data lose at most ``0.5 * E_source|w_hat - w|`` for weights of mean one
(Lei & Candes 2021, Thm 3). No weights of ``x`` can detect a change in
``p(y | x)``; ``torchregress.experimental.drift.DriftRobustConformal`` covers a
declared amount of such drift.
----------
- SplitConformal: absolute residual scores, ŷ ± q_hat
- CQR: conformalized quantile regression
- UACQR: CQR with scores normalized by predicted quantile band width (thin wrapper)
- CTI: conformal thresholded intervals (density-level sets, smallest intervals)
- DistributionalConformal: PIT-based approximate conditional coverage
- R2CConformal: regression-as-classification for multimodal targets
- MultiTargetConformal: per-dimension calibration for multi-output
- DensityConformal: density-adaptive split conformal for long-tail targets
- PrevalenceAdjustedCP: group-prevalence adjusted split conformal
- MonteCarloConformal: MC-sample conformal with uncertainty-normalized scores

Composable features (all predictors):
- Normalized scores (difficulty-adaptive intervals)
- Mondrian groups (group-conditional calibration)
- Weighted scores (covariate-shift robustness)

``torchregress.losses.ConformalLoss`` wraps a training loss around these
predictors.
"""

import logging
import math
from typing import Any, Callable, Dict, List, Optional, Self, Sequence, Tuple, Union, cast

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress import _crossfit
from torchregress._rows import check_fresh, mark, provenance, records_fit, row_keys
from torchregress.distributions.empirical import Empirical, Histogram, QuantileDistribution
from torchregress.distributions.intervals import interval
from torchregress.distributions.operators import _cdf, mixture
from torchregress.distributions.pytree import _reference_tensor, tree_map
from torchregress.utils.tensor_ops import _median
from torchregress.utils.validation import _values_checked

from . import _outputs as _out

Prediction = Union[Distribution, Tensor]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _to_1d(values: Tensor) -> Tensor:
    if values.dim() == 1:
        return values
    return values.reshape(values.shape[0], -1).mean(dim=-1)


def _inf_like(ref: Tensor) -> Tensor:
    """Scalar ``+inf`` with the (floating) dtype and device of ``ref``."""
    dtype = ref.dtype if ref.is_floating_point() else torch.get_default_dtype()
    return torch.full((), float("inf"), dtype=dtype, device=ref.device)


def _row_difficulty(difficulty: Tensor, n: int) -> Tensor:
    """One difficulty per row, ``[n]``: the mean over components when ``normalize_fn``
    returns one per component (``[n, d]``). Dividing ``[n]`` scores by an ``[n, 1]``
    difficulty would broadcast to ``[n, n]``."""
    difficulty = torch.as_tensor(difficulty)
    if difficulty.dim() == 0:
        return difficulty.expand(n)
    if difficulty.shape[0] != n:
        raise ValueError(f"normalize_fn returned {difficulty.shape[0]} difficulties for {n} rows")
    return difficulty.reshape(n, -1).mean(-1)


# Relative tolerance for comparing an (augmented) cumulative weight mass with
# the target level: absorbs float64 cumsum round-off so that a level hit
# exactly in exact arithmetic is not missed by one ulp.
_LEVEL_RTOL = 1e-12


def _weighted_conformal_thresholds(
    scores: Tensor,
    q: float,
    weights: Tensor,
    test_weights: Optional[Tensor] = None,
) -> Tensor:
    """Weighted conformal thresholds for one or more test-point weights.

    Implements the weighted split-conformal quantile of Tibshirani et al.
    (2019): the level-``q`` quantile of the augmented distribution
    ``sum_i p_i delta_{s_i} + p_{n+1} delta_{+inf}`` with
    ``p_i = w_i / (sum_j w_j + w_{n+1})`` and ``p_{n+1} = w_{n+1} / (...)``.
    The calibration weights are first normalised to mean one, so the
    procedure is invariant to rescaling the weights; ``test_weights`` are
    interpreted on the SAME (raw) scale as ``weights`` and default to the
    mean calibration weight (``w_{n+1} = 1`` after normalisation).  When the
    level falls on the test-point atom the threshold is ``+inf``.

    Args:
        scores: 1-D calibration scores ``[n]``.
        q: Quantile level in ``[0, 1]`` (``1 - alpha``).
        weights: 1-D non-negative calibration weights ``[n]``.
        test_weights: Optional 1-D non-negative test-point weights ``[m]``
            (raw scale).  ``None`` means one test point with the mean weight.

    Returns:
        Thresholds ``[m]`` (``[1]`` when ``test_weights`` is ``None``) in the
        dtype of ``scores`` (``+inf`` where the level is not reached).
    """
    flat = scores.reshape(-1)
    w = weights.reshape(-1).to(device=flat.device, dtype=torch.float64)
    if w.numel() == 0:
        raise ValueError("Input weights tensor is empty.")
    if w.numel() != flat.numel():
        raise ValueError(f"weights must have shape ({flat.numel()},), got {tuple(weights.shape)}")
    if torch.any(w < 0):
        raise ValueError("Sample weights must be non-negative.")
    w_mean = w.mean()
    if not float(w_mean) > 0.0 or not bool(torch.isfinite(w_mean)):
        raise ValueError("Sum of sample weights must be positive and finite.")
    if test_weights is None:
        w_test = torch.ones(1, dtype=torch.float64, device=flat.device)
    else:
        w_test = test_weights.reshape(-1).to(device=flat.device, dtype=torch.float64)
        if torch.any(w_test < 0) or not bool(torch.isfinite(w_test).all()):
            raise ValueError("Test weights must be non-negative and finite.")
        w_test = w_test / w_mean
    w = w / w_mean

    sorted_idx = flat.argsort()
    sorted_scores = flat[sorted_idx]
    cum_w = torch.cumsum(w[sorted_idx], dim=0)  # unnormalised calibration mass
    # Level ``q`` on the augmented distribution, in units of the unnormalised
    # mass: first index with cum_w >= q * (sum_j w_j + w_{n+1}).
    need = float(q) * (cum_w[-1] + w_test)
    need = need - _LEVEL_RTOL * need.abs()
    idx = torch.searchsorted(cum_w, need)
    n = sorted_scores.numel()
    out_dtype = flat.dtype if flat.is_floating_point() else torch.get_default_dtype()
    thresholds = torch.full(idx.shape, float("inf"), dtype=out_dtype, device=flat.device)
    hit = idx < n
    thresholds[hit] = sorted_scores[idx[hit]].to(out_dtype)
    return thresholds


def _weighted_quantile(
    scores: Tensor,
    q: float,
    weights: Optional[Tensor] = None,
    test_weight: Optional[Union[float, Tensor]] = None,
) -> Tensor:
    """Compute the (weighted) finite-sample conformal quantile of 1-D scores.

    For the unweighted case, delegates to :func:`finite_sample_quantile` at
    level ``1 - q`` (the exact finite-sample order statistic, ``+inf`` when
    ``ceil((n+1) q) > n``).  For the weighted case, evaluates ``q`` on the
    AUGMENTED empirical distribution that includes the held-out test point
    (Tibshirani et al., 2019): ``p_i = w_i / (sum_j w_j + w_{n+1})``.  The
    weights are normalised to mean one and the test-point weight
    ``w_{n+1}`` defaults to the mean calibration weight, so the result is
    invariant to rescaling ``weights`` and constant weights reproduce
    :func:`finite_sample_quantile` exactly (TR-COR-05).  If the cumulative
    calibration mass never reaches ``q`` (the level falls on the test-point
    atom), the quantile is ``+inf``.

    Args:
        scores: 1-D tensor of nonconformity scores.
        q: Quantile level in [0, 1] (e.g. 1 - alpha).
        weights: Optional 1-D importance weights (any positive scale).
        test_weight: Optional weight of the test point on the same (raw)
            scale as ``weights``; defaults to ``weights.mean()``.

    Returns:
        Scalar tensor with the quantile value (possibly ``+inf``).
    """
    if weights is None:
        if test_weight is not None:
            raise ValueError("test_weight requires calibration weights.")
        if q >= 1.0:
            # Level 1 is only attained by the test-point atom at +inf.
            return _inf_like(scores)
        return finite_sample_quantile(scores, 1.0 - q)

    flat_w = weights.reshape(-1)
    if (
        test_weight is None
        and flat_w.numel() > 0
        and bool(torch.all(flat_w == flat_w[0]))
        and float(flat_w[0]) > 0.0
        and q < 1.0
    ):
        # Constant weights: exactly split CP (bitwise-identical threshold).
        return finite_sample_quantile(scores, 1.0 - q)
    tw = None if test_weight is None else torch.as_tensor(test_weight, dtype=torch.float64)
    return _weighted_conformal_thresholds(scores, q, weights, tw)[0]


def finite_sample_quantile(scores: Tensor, alpha: float) -> Tensor:
    """Smallest order statistic k = ceil((n+1)*(1-alpha)); exact split-conformal threshold.

    Sorts the scores and returns ``sorted_scores[k - 1]`` with
    ``k = ceil((n+1)*(1-alpha))`` -- the smallest threshold whose
    exchangeability coverage guarantee is at least ``1 - alpha``.  When
    ``k > n`` (too few calibration points for the requested ``alpha``, i.e.
    ``alpha < 1/(n+1)``) no finite order statistic carries the guarantee and
    the threshold is ``+inf`` (Lei et al. 2018; Angelopoulos & Bates 2023):
    the resulting prediction interval is the whole real line.

    Args:
        scores: Tensor of nonconformity scores (any shape; flattened).
        alpha: Miscoverage level in (0, 1).

    Returns:
        Scalar tensor with the finite-sample conformal threshold (``+inf``
        when ``ceil((n+1)*(1-alpha)) > n``).

    Example:
        >>> import torch
        >>> from torchregress.conformal import finite_sample_quantile
        >>> finite_sample_quantile(torch.arange(1.0, 20.0), alpha=0.1)
        tensor(18.)
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    flat = scores.reshape(-1)
    n = flat.numel()
    if n == 0:
        raise ValueError("Input scores tensor is empty.")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return _inf_like(flat)
    return torch.sort(flat).values[k - 1]


def _weighted_conformal_threshold(
    scores_cal: Tensor,
    w_cal: Optional[Tensor],
    alpha: float,
    test_weights: Optional[Tensor] = None,
) -> Tensor:
    """Weighted finite-sample conformal threshold at miscoverage ``alpha``.

    Delegates to the Tibshirani augmented ECDF (see
    :func:`_weighted_conformal_thresholds`) so uniform and non-uniform
    weights share one implementation (NEW-HIGH-01).  Returns a scalar when
    ``test_weights`` is ``None`` and a ``[m]`` tensor of per-test-point
    thresholds otherwise; ``+inf`` where the level falls on the test atom.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    flat = scores_cal.reshape(-1)
    n = flat.numel()
    if n == 0:
        raise ValueError("Input scores tensor is empty.")
    if w_cal is None:
        if test_weights is not None:
            # Unit calibration weights: test weights are on that scale.
            w_cal = torch.ones(n, dtype=torch.float64, device=flat.device)
        else:
            return finite_sample_quantile(flat, alpha)
    w = w_cal.reshape(-1)
    if w.numel() != n:
        raise ValueError(f"weights must have shape ({n},), got {tuple(w_cal.shape)}")
    if test_weights is not None:
        return _weighted_conformal_thresholds(flat, 1.0 - alpha, w, test_weights)
    # _weighted_quantile expects quantile level q=1-alpha on augmented distribution
    return _weighted_quantile(flat, 1.0 - alpha, weights=w)


def _weight_diagnostics(weights: Optional[Tensor], n: int) -> Dict[str, float]:
    """Kish effective sample size, largest weight share and TV from uniform.

    ``weights=None`` means uniform weights over ``n`` points.  Descriptive
    only: see :meth:`torchregress.experimental.drift.DriftRobustConformal.weight_diagnostics`.
    """
    if n <= 0:
        raise ValueError("weight diagnostics need at least one calibration point")
    if weights is None:
        return {
            "n": float(n),
            "effective_sample_size": float(n),
            "max_weight_ratio": 1.0 / n,
            "tv_from_uniform": 0.0,
        }
    w = weights.reshape(-1).to(torch.float64)
    p = w / w.sum()
    return {
        "n": float(n),
        "effective_sample_size": float(1.0 / (p * p).sum()),
        "max_weight_ratio": float(p.max()),
        "tv_from_uniform": float(0.5 * (p - 1.0 / n).abs().sum()),
    }


def _member_list(members: Any, dim: Optional[int], who: str) -> List[Prediction]:
    """The members of an ensemble prediction as a list: a sequence as it is, or one
    distribution or tensor split along its axis ``dim``."""
    if isinstance(members, (Distribution, Tensor)) or hasattr(members, "__array__"):
        if dim is None:
            raise ValueError(
                f"{who}: pass dim= to read the members along an axis of one prediction"
            )
        if isinstance(members, Distribution):
            nb = len(members.batch_shape)
            if not -nb <= dim < nb:
                raise ValueError(f"{who}: dim={dim} is not a batch axis of {members.batch_shape}")
            axis = dim % nb
            k = int(members.batch_shape[axis])
            return [tree_map(lambda t, j=j: t.select(axis, j), members) for j in range(k)]
        return list(torch.as_tensor(members).unbind(dim))
    if dim is not None:
        raise ValueError(f"{who}: dim= is for one prediction with a member axis")
    out = list(members)
    if not out:
        raise ValueError(f"{who}: no members")
    return out


class MultivariateScoreConformal:
    """Weighted conformal regions for multi-target regression via a scalar score.

    Conformalizes a scalar multivariate nonconformity score of a predictive
    Gaussian ``(mu, Sigma)``: the Mahalanobis distance
    ``(y - mu)^T Sigma^{-1} (y - mu)`` (default) or the Gaussian negative log
    likelihood (``score_fn="nll"``, which adds the constant log-determinant
    terms).  Because the score is scalar, the resulting prediction region is a
    joint ellipsoid ``{y : s(mu, Sigma, y) <= r}`` whose radius carries a
    joint-marginal coverage guarantee: under exchangeability,
    ``P(s(mu, Sigma, Y_new) <= r) >= 1 - alpha``; with importance weights
    equal to the density ratio of a covariate shift, the same holds for the
    target (Tibshirani et al. 2019).  Per-target conditional coverage is an
    empirical diagnostic only and is deliberately NOT claimed as a guarantee.

    Covariances may be full per-point ``[n, d, d]``, a single shared
    ``[d, d]`` matrix, or diagonal ``[n, d]`` / ``[d]``.

    Predictions are a ``MultivariateNormal`` (or any distribution with a
    ``covariance_matrix``) or an ``Independent`` distribution over ``d`` targets
    (diagonal covariance), with batch shape ``[n]``. A call returns the input
    carrying its ellipsoids: :func:`~torchregress.distributions.contains` tests
    membership, and :func:`~torchregress.distributions.interval` returns their
    bounding boxes, ``mu_j +- sqrt(r Sigma_jj)``, which hold the vector with the same
    joint guarantee. :meth:`calibrate` and :meth:`covers` take raw tensors.

    This is the Gaussian counterpart of
    :class:`~torchregress.joint.JointConformal` with
    :class:`~torchregress.joint.MahalanobisScore` (``score_fn="nll"``: with
    :class:`~torchregress.joint.DensityScore`); both use the same threshold
    rule.  See the joint regression guide for which to use.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.conformal import MultivariateScoreConformal
        >>> from torchregress.distributions import contains, interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(400, 2)
        >>> mu = y + 0.3 * torch.randn(400, 2)
        >>> def predict(rows):
        ...     return MultivariateNormal(mu[rows], 0.1 * torch.eye(2))
        >>> cp = MultivariateScoreConformal(alpha=0.1).fit(predict(slice(0, 200)), y[:200])
        >>> out = cp(predict(slice(200, 400)))  # carries one ellipse per row
        >>> contains(out, y[200:]).shape  # joint membership, one per row
        torch.Size([200])
        >>> lower, upper = interval(out)  # the bounding boxes
        >>> lower.shape
        torch.Size([200, 2])
    """

    _VALID_SCORE_FNS = ("mahalanobis", "nll")

    def __init__(self, alpha: float, score_fn: str = "mahalanobis") -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if score_fn not in self._VALID_SCORE_FNS:
            raise ValueError(f"score_fn must be one of {self._VALID_SCORE_FNS}, got {score_fn!r}")
        self.alpha = float(alpha)
        self.score_fn = score_fn
        self.threshold_: Optional[Tensor] = None
        self._scores_cal: Optional[Tensor] = None
        self._w_cal: Optional[Tensor] = None
        self._rows: Tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @staticmethod
    def _prepare_covariances(cov: Tensor, n: int, d: int, ref: Tensor) -> Tensor:
        cov = cov.to(device=ref.device, dtype=ref.dtype)
        if cov.dim() == 1:
            if cov.numel() != d:
                raise ValueError(f"diagonal covariance must have {d} entries, got {cov.numel()}")
            return cov.unsqueeze(0).expand(n, d)
        if cov.dim() == 2 and cov.shape[0] == cov.shape[1]:
            if cov.shape != (d, d):
                raise ValueError(f"shared covariance must be ({d}, {d}), got {tuple(cov.shape)}")
            return cov.unsqueeze(0).expand(n, d, d)
        if cov.dim() == 2:
            if cov.shape != (n, d):
                raise ValueError(
                    f"per-point diagonal covariance must be ({n}, {d}), got {tuple(cov.shape)}"
                )
            return cov
        if cov.dim() == 3:
            if cov.shape != (n, d, d):
                raise ValueError(
                    f"per-point covariance must be ({n}, {d}, {d}), got {tuple(cov.shape)}"
                )
            return cov
        raise ValueError(f"unsupported covariance shape {tuple(cov.shape)}")

    def _scores(self, mu: Tensor, cov: Tensor, y: Tensor) -> Tensor:
        if mu.shape != y.shape or mu.dim() != 2:
            raise ValueError(
                f"mu and y must be 2-D with matching shapes, "
                f"got {tuple(mu.shape)} vs {tuple(y.shape)}"
            )
        n, d = mu.shape
        cov_p = self._prepare_covariances(cov, n, d, mu)
        diff = (y - mu).to(device=mu.device, dtype=mu.dtype)
        if cov_p.dim() == 2:  # diagonal
            quad = (diff * diff / cov_p.clamp_min(torch.finfo(mu.dtype).tiny)).sum(dim=-1)
            logdet = torch.log(cov_p.clamp_min(torch.finfo(mu.dtype).tiny)).sum(dim=-1)
        else:
            chol = torch.linalg.cholesky(cov_p)
            solved = torch.cholesky_solve(diff.unsqueeze(-1), chol).squeeze(-1)
            quad = (diff * solved).sum(dim=-1)
            logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
        if self.score_fn == "nll":
            return 0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)
        return quad

    def calibrate(
        self,
        mu_cal: Tensor,
        cov_cal: Tensor,
        y_cal: Tensor,
        w_cal: Optional[Tensor] = None,
    ) -> "MultivariateScoreConformal":
        """Calibrate the region radius from held-out predictive Gaussians.

        Args:
            mu_cal: ``[n, d]`` predictive means.
            cov_cal: Predictive covariances (see class docstring for shapes).
            y_cal: ``[n, d]`` held-out targets.
            w_cal: Optional 1-D importance weights toward the target
                distribution; ``None`` reduces to exact multivariate split CP.

        Returns:
            ``self`` for chaining.

        Notes:
            The radius is ``+inf`` (the region is all of ``R^d``) when the
            calibration mass cannot reach ``1 - alpha``, e.g. ``n`` too small
            for the requested ``alpha``.
        """
        scores = self._scores(mu_cal, cov_cal, y_cal).detach()
        self._scores_cal = scores
        self._w_cal = None if w_cal is None else w_cal.reshape(-1).detach()
        self.threshold_ = _weighted_conformal_threshold(scores, w_cal, self.alpha)
        return self

    def region_radius(self) -> float:
        """Calibrated scalar radius ``r`` of the joint ellipsoidal region."""
        if self.threshold_ is None:
            raise RuntimeError("call calibrate() before region_radius()")
        return float(self.threshold_)

    def covers(
        self,
        mu_test: Tensor,
        cov_test: Tensor,
        y_test: Tensor,
        *,
        test_weights: Optional[Tensor] = None,
    ) -> Tensor:
        """Per-test-point membership of ``y`` in the joint conformal region.

        Args:
            mu_test: ``[m, d]`` predictive means.
            cov_test: Predictive covariances (see class docstring).
            y_test: ``[m, d]`` targets.
            test_weights: Optional ``[m]`` weights ``w(X_test)`` on the raw
                calibration-weight scale for per-point weighted radii.
        """
        if self.threshold_ is None or self._scores_cal is None:
            raise RuntimeError("call calibrate() before covers()")
        scores = self._scores(mu_test, cov_test, y_test)
        if test_weights is None:
            radius = self.threshold_
        else:
            radius = _weighted_conformal_threshold(
                self._scores_cal, self._w_cal, self.alpha, test_weights=test_weights
            )
        return scores <= radius.to(device=scores.device, dtype=scores.dtype)

    # -- Post-hoc protocol ---------------------------------------------------

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Self:
        """Calibrate the radius on held-out rows.

        Args:
            pred: Predictive distributions of the rows, batch ``[n]`` and event ``[d]``
                (see the class docstring).
            y: ``[n, d]`` targets.
            rows: Optional integer ids of the rows, compared with the ids that
                upstream objects were fitted with.
            weights: Optional ``[n]`` importance weights toward the target
                distribution.

        Raises:
            ValueError: when some of these rows were used to fit an object upstream
                of ``pred``, or when they are too few for ``alpha``.
        """
        who = type(self).__name__
        mean, cov = self._moments(pred)
        target = _out.target_like(y, mean.shape, mean.device, who).to(mean.dtype)
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, who, cross_fits=False)
        self.calibrate(mean, cov, target, w_cal=weights)
        _out.require_finite(
            cast(Tensor, self.threshold_), self.alpha, mean.shape[0], who, weights is not None
        )
        self._rows = (keys, ids)
        return self

    def __call__(
        self, pred: Distribution, *, test_weights: Optional[Tensor] = None
    ) -> Distribution:
        """The input distribution carrying its calibrated ellipsoids.

        Args:
            pred: Predictive distributions of new rows, of the kind passed to
                :meth:`fit`.
            test_weights: Optional ``[m]`` weights ``w(x)`` of the new rows, on the
                scale of the calibration weights, for per-row radii.
        """
        who = type(self).__name__
        if self.threshold_ is None or self._scores_cal is None:
            raise RuntimeError(f"{who} must be fitted before use: call fit(pred, y) first")
        mean, cov = self._moments(pred)
        if test_weights is None:
            radius = self.threshold_.to(mean).expand(mean.shape[0])
        else:
            radius = _weighted_conformal_threshold(
                self._scores_cal, self._w_cal, self.alpha, test_weights=test_weights
            ).to(mean)
        _out.require_bounded(radius, self.alpha, who)
        carried = _out.EllipsoidSet(mean, cov, radius, self.alpha, self.score_fn)
        out = _out.set_level(_out.with_set(pred, carried), self.alpha)
        return mark(out, pred, self, test_weights=test_weights)

    @staticmethod
    def _moments(pred: Distribution) -> Tuple[Tensor, Tensor]:
        """Mean ``[n, d]`` and covariance (``[n, d, d]``, or ``[n, d]`` when diagonal)."""
        who = "MultivariateScoreConformal"
        if not isinstance(pred, Distribution):
            raise TypeError(
                f"{who} takes a distribution over d targets (MultivariateNormal, or "
                f"Independent); got {type(pred).__name__}. calibrate(mu, cov, y) takes tensors"
            )
        if len(pred.batch_shape) != 1 or len(pred.event_shape) != 1:
            raise ValueError(
                f"{who} needs batch shape [n] and event shape [d], got "
                f"{tuple(pred.batch_shape)} and {tuple(pred.event_shape)}"
            )
        try:
            cov = getattr(pred, "covariance_matrix", None)
        except NotImplementedError:
            cov = None
        if cov is None:
            if not isinstance(pred, torch.distributions.Independent):
                raise TypeError(
                    f"{who} needs a covariance: a MultivariateNormal, or an Independent "
                    f"distribution with a variance; got {type(pred).__name__}"
                )
            cov = pred.variance
        return pred.mean, cov


# ---------------------------------------------------------------------------
# Base Conformal Predictor
# ---------------------------------------------------------------------------


class ConformalPredictor:
    """Base class for conformal prediction methods.

    A conformal predictor is fitted on held-out rows and then called on new
    predictions::

        cp = SplitConformal(alpha=0.1).fit(model(x_cal), y_cal)
        calibrated = cp(model(x_test))       # a torch Distribution
        lower, upper = interval(calibrated)  # the conformal sets

    Predictions are distributions whose first batch axis indexes the rows, or
    tensors of point predictions. The call returns a distribution whose central
    ``1 - alpha`` interval is the conformal set of each row (see :meth:`__call__`),
    so it goes to any loss, metric or operator as well. :meth:`fit` refuses rows
    that an object upstream of the prediction (a calibrator, another conformal
    step) was fitted on, because reusing them voids the coverage guarantee.

    Score normalization, Mondrian grouping and weighted quantiles are composable
    features. Subclasses implement ``_compute_scores`` and ``_build_intervals``.

    With too few calibration points for the requested ``alpha`` (``k =
    ceil((n+1)(1-alpha)) > n``, per Mondrian group when ``groups`` are used)
    or, for weighted calibration, when the weighted calibration mass cannot
    reach ``1 - alpha``, the calibrated threshold is ``+inf``: :meth:`fit` and
    the call raise, and :meth:`predict_interval` returns an infinite interval.

    Args:
        alpha: Desired miscoverage rate (e.g. 0.1 for 90% coverage).
        normalize_fn: Optional callable ``(y_pred, x) -> difficulty`` that
            returns per-sample difficulty estimates (one per row, or one per
            component, then averaged over the row).  Scores are divided by
            difficulty to produce adaptive intervals.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import ConformalPredictor, SplitConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> mu = torch.randn(400)
        >>> y = mu + 0.5 * torch.randn(400)
        >>> cp = SplitConformal(alpha=0.1).fit(Normal(mu[:200], 0.3), y[:200])
        >>> calibrated = cp(Normal(mu[200:], 0.3))  # widened onto the 90% sets
        >>> lower, upper = interval(calibrated)
        >>> isinstance(cp, ConformalPredictor), type(calibrated).__name__, lower.shape
        (True, 'Normal', torch.Size([200]))
    """

    # Why a set can be unbounded, for the error that the call raises.
    _unbounded = _out.UNBOUNDED_HINT
    # Whether fit takes cv= (cross-fitted CV+ over the upstream steps): the score must
    # give nested intervals through ``_scores_of`` and ``_bounds_at``.
    _cross_fits = False

    def __init__(
        self,
        alpha: float = 0.1,
        normalize_fn: Optional[Callable[..., Tensor]] = None,
    ) -> None:
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.normalize_fn = normalize_fn
        self._is_calibrated = False
        # Scalar quantile (no groups) or dict group_key -> quantile
        self.q_hat: Optional[Union[Tensor, Dict[Any, Tensor]]] = None
        self._groups_list: Optional[List[Any]] = None
        # Calibration scores/weights/groups kept for per-test-point weighted
        # thresholds (``predict_interval(test_weights=...)``).
        self._cal_scores: Optional[Tensor] = None
        self._cal_weights: Optional[Tensor] = None
        self._cal_groups: Optional[Tensor] = None
        # Post-hoc protocol: keys of the calibration rows, and the residual law that
        # stands for tensor point predictions in the outputs.
        self._rows: Tuple[Optional[Tensor], Optional[Tensor]] = (None, None)
        self._law: Optional[_out.ResidualLaw] = None
        self._n_cal = 0
        # A cross-fitted (cv=) fit: the fold chains and the out-of-fold scores.
        self._cv: Optional[Tuple[_crossfit.CrossFit, Tuple[Tensor, ...]]] = None

    # -- Subclass hooks ------------------------------------------------------

    def _compute_scores(
        self,
        y_pred: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Return 1-D tensor of nonconformity scores.  Override in subclass."""
        raise NotImplementedError

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return (lower, upper) from predictions and calibrated quantile."""
        raise NotImplementedError

    # -- Public API ----------------------------------------------------------

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        """Calibrate on held-out data.

        Args:
            y_pred: Predictions on calibration set.
            target: True values.
            mask: Optional boolean mask for valid samples.
            groups: Optional 1-D integer/categorical tensor for Mondrian CP.
                Separate quantiles are computed per unique group value.
            weights: Optional 1-D importance weights for weighted CP
                (covariate shift robustness; Tibshirani et al. 2019).  Only
                relative weights matter: the test point receives the mean
                calibration weight unless ``test_weights`` is passed to
                :meth:`predict_interval`.
            x: Optional input features, passed to ``normalize_fn``.
        """
        # Apply mask
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            y_pred = y_pred[mask_1d]
            target = target[mask_1d]
            if groups is not None:
                groups = groups[mask_1d]
            if weights is not None:
                weights = weights[mask_1d]
            if x is not None:
                x = x[mask_1d]

        if y_pred.shape[0] == 0:
            raise ValueError(
                "Calibration set is empty (after masking, if applicable). "
                "Cannot calibrate with zero samples."
            )

        scores = self._compute_scores(y_pred, target)

        # Normalize by difficulty (one per row)
        if self.normalize_fn is not None and x is not None:
            difficulty = _row_difficulty(self.normalize_fn(y_pred, x), scores.shape[0])
            scores = scores / difficulty.clamp(min=1e-8)

        q_level = 1.0 - self.alpha
        self._cal_scores = scores.detach()
        self._cal_weights = None if weights is None else weights.reshape(-1).detach()
        self._cal_groups = None if groups is None else groups.reshape(-1).detach()

        if groups is not None:
            # Mondrian: per-group quantiles
            unique_groups = groups.unique().tolist()
            self.q_hat = {}
            self._groups_list = unique_groups
            for g in unique_groups:
                g_mask = groups == g
                g_scores = scores[g_mask]
                g_weights = weights[g_mask] if weights is not None else None
                self.q_hat[g] = _weighted_quantile(g_scores, q_level, g_weights)
        else:
            self.q_hat = _weighted_quantile(scores, q_level, weights)
            self._groups_list = None

        self._is_calibrated = True

    def _test_weighted_q(self, cal_mask: Optional[Tensor], test_weights: Tensor) -> Tensor:
        """Weighted thresholds for explicit test-point weights (one group)."""
        if self._cal_scores is None:
            raise RuntimeError(
                "test_weights require a predictor calibrated via ConformalPredictor.calibrate()."
            )
        scores = self._cal_scores if cal_mask is None else self._cal_scores[cal_mask]
        if self._cal_weights is None:
            w = torch.ones(scores.shape[0], dtype=torch.float64, device=scores.device)
        else:
            w = self._cal_weights if cal_mask is None else self._cal_weights[cal_mask]
        return _weighted_conformal_thresholds(scores, 1.0 - self.alpha, w, test_weights)

    def _per_sample_q(
        self,
        n: int,
        *,
        groups: Optional[Tensor],
        device: torch.device,
        dtype: torch.dtype,
        test_weights: Optional[Tensor] = None,
    ) -> Tensor:
        """Per-sample calibrated thresholds ``[n]`` (Mondrian- and weight-aware).

        Args:
            n: Number of test points.
            groups: Test group ids (required when calibrated with groups).
            device: Output device.
            dtype: Output dtype.
            test_weights: Optional ``[n]`` test-point weights on the raw
                calibration-weight scale (unit scale for unweighted
                calibration) for per-point weighted thresholds.

        Returns:
            ``[n]`` thresholds, ``+inf`` where the finite-sample level is
            not attainable.
        """
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError(
                "Predictor must be calibrated before making predictions. Call calibrate() first."
            )
        tw: Optional[Tensor] = None
        if test_weights is not None:
            tw = test_weights.reshape(-1)
            if tw.numel() != n:
                raise ValueError(f"test_weights must have shape ({n},), got {tuple(tw.shape)}")
        if isinstance(self.q_hat, dict):
            # Typed local binding: ty cannot narrow ``self.q_hat`` through the
            # Tensor|dict union, so help it with an explicit cast.
            q_map = cast(Dict[Any, Tensor], self.q_hat)
            if groups is None:
                raise ValueError("groups must be provided at prediction time for Mondrian CP")
            groups_flat = groups.reshape(-1).to(device)
            if groups_flat.numel() != n:
                raise ValueError(f"groups must have shape ({n},), got {tuple(groups.shape)}")
            # Dictionary lookup per calibrated key (no dense look-up table, so
            # negative or sparse group ids map to their own quantile).
            q = torch.full((n,), float("nan"), device=device, dtype=dtype)
            for g, q_val in q_map.items():
                g_mask = groups_flat == g
                if not bool(g_mask.any()):
                    continue
                if tw is None:
                    q[g_mask] = q_val.to(device=device, dtype=dtype)
                else:
                    cal_groups = cast(Tensor, self._cal_groups)
                    cal_mask = cal_groups.to(device) == g
                    q[g_mask] = self._test_weighted_q(cal_mask, tw[g_mask]).to(
                        device=device, dtype=dtype
                    )
            unseen_mask = torch.isnan(q)
            if unseen_mask.any():
                unseen_ids = groups_flat[unseen_mask].unique().tolist()
                raise ValueError(
                    f"unseen group id(s) {sorted(unseen_ids)}; "
                    "calibrate with these groups or use PrevalenceAdjustedCP"
                )
            return q
        if tw is not None:
            return self._test_weighted_q(None, tw).to(device=device, dtype=dtype)
        return self.q_hat.to(device=device, dtype=dtype).reshape(()).expand(n)

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Predict intervals using calibrated quantile(s).

        Args:
            y_pred: Model predictions.
            groups: Group labels (must match calibration groups for Mondrian).
            x: Input features for normalized CP (passed to normalize_fn).
            test_weights: Optional 1-D importance weights ``w(X_test)`` of
                the test points, on the same raw scale as the calibration
                ``weights`` (unit scale if calibration was unweighted).
                Gives per-test-point weighted thresholds (Tibshirani et al.
                2019); default uses the mean calibration weight.

        Returns:
            Tuple of (lower_bound, upper_bound) tensors.  Bounds are
            ``-inf``/``+inf`` where the calibrated threshold is infinite
            (too few calibration points for the requested ``alpha``).
        """
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError(
                "Predictor must be calibrated before making predictions. Call calibrate() first."
            )

        difficulty = None
        if self.normalize_fn is not None and x is not None:
            # Same clamp as in calibrate() (scores / difficulty.clamp(1e-8)),
            # which also keeps ``inf * difficulty`` from becoming NaN.
            difficulty = _row_difficulty(self.normalize_fn(y_pred, x), y_pred.shape[0])
            difficulty = difficulty.clamp(min=1e-8)

        if isinstance(self.q_hat, dict) or test_weights is not None:
            q_per_sample = self._per_sample_q(
                y_pred.shape[0],
                groups=groups,
                device=y_pred.device,
                dtype=y_pred.dtype,
                test_weights=test_weights,
            )
            # Reshape for broadcasting
            q = q_per_sample.view(-1, *([1] * (y_pred.dim() - 1)))
        else:
            q = self.q_hat.to(y_pred.device)

        return self._build_intervals(y_pred, q, difficulty)

    # -- Post-hoc protocol ---------------------------------------------------

    @records_fit
    def fit(
        self,
        pred: Prediction,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        cv: Union[int, Tensor, None] = None,
    ) -> Self:
        """Calibrate on held-out rows.

        Args:
            pred: Predictions of the calibration rows: a distribution whose first
                batch axis indexes the rows, or a tensor of point predictions
                ``[n, ...]``.
            y: Targets of those rows, one per prediction (``[n]`` and ``[n, 1]`` both
                fit a scalar target).
            rows: Optional integer ids of the rows, compared with the ids that
                upstream objects were fitted with.
            groups: Optional ``[n]`` group ids for Mondrian (group-conditional)
                calibration; pass the test rows' groups when calling.
            weights: Optional ``[n]`` importance weights (covariate shift,
                Tibshirani et al. 2019).
            x: Optional features, for ``normalize_fn`` and the local methods.
            cv: Cross-fit (CV+) the post-hoc steps upstream of ``pred`` that were
                fitted on these same rows, instead of raising: a number of folds
                ``K``, or one fold label per row (spatial blocks, say). Each such step
                is refitted ``K`` times without one fold, the fold's scores come from
                the copies that never saw it, and the call combines the ``K`` chains
                by the CV+ rule (coverage at least ``1 - 2 alpha``, close to
                ``1 - alpha`` in practice). Without such steps it changes nothing.
                Taken by :class:`SplitConformal`, :class:`CQR`,
                :class:`DistributionalConformal` and :class:`MonteCarloConformal`,
                without ``groups`` or ``weights``.

        Returns:
            ``self``, fitted.

        Raises:
            ValueError: when some of these rows were used to fit an object upstream
                of ``pred`` and ``cv`` is not given (reusing them voids the coverage
                guarantee), or when there are too few rows for ``alpha`` (every set
                would be unbounded).
        """
        return self._fit(pred, y, rows, cv=cv, groups=groups, weights=weights, x=x)

    def __call__(
        self,
        pred: Prediction,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Distribution:
        """Calibrated predictive distribution of new rows.

        Its central ``1 - alpha`` interval is the conformal set of each row, which
        :func:`~torchregress.distributions.interval` returns (``alpha`` defaults to
        the calibrated level): the input distribution mapped by the increasing affine
        map that sends its own central interval onto that set (location-scale families
        stay in their family). A tensor of point predictions stands for the point plus
        the law of the calibration residuals, with a random sign.

        Args:
            pred: Predictions of the new rows, of the kind passed to :meth:`fit`.
            groups: ``[m]`` group ids, required after a Mondrian calibration.
            x: Features, required by the local methods and ``normalize_fn``.
            test_weights: Optional ``[m]`` weights ``w(x)`` of the new rows, on the
                scale of the calibration weights, for per-row weighted thresholds.

        Raises:
            ValueError: when a set is unbounded (too few calibration rows near a
                row, in its group, or a test weight too large).
        """
        return self._call(pred, groups=groups, x=x, test_weights=test_weights)

    def _fit(
        self,
        pred: Prediction,
        y: Any,
        rows: Optional[Tensor],
        cv: Union[int, Tensor, None] = None,
        **kwargs: Any,
    ) -> Self:
        who = type(self).__name__
        shape = self._value_shape(pred)
        target = _out.target_like(y, shape, _out.device_of(pred), who)
        keys, ids = row_keys(self._keyed(pred), target, rows)
        self._cv = None
        cross = None if cv is None else self._cross_fit(pred, keys, ids, cv, int(shape[0]), kwargs)
        if cross is None:
            check_fresh(pred, keys, ids, who, cross_fits=self._cross_fits)
            self._calibrate_on(pred, target, **kwargs)
            self._n_cal = int(shape[0])
            _out.require_finite(
                self.q_hat, self.alpha, self._n_cal, who, kwargs.get("weights") is not None
            )
        else:
            self._fit_folds(cross, target, kwargs.get("x"))
        self._fit_tensor_base(pred, target)
        self._rows = (keys, ids)
        return self

    def _call(self, pred: Prediction, **kwargs: Any) -> Distribution:
        who = type(self).__name__
        if not self._is_calibrated:
            raise RuntimeError(f"{who} must be fitted before use: call fit(pred, y) first")
        out = self._output(pred, **kwargs) if self._cv is None else self._output_cv(pred, **kwargs)
        return mark(_out.set_level(out, self.alpha), pred, self, **kwargs)

    # -- Cross-fitting (cv=) -------------------------------------------------

    def _cross_fit(
        self,
        pred: Prediction,
        keys: Optional[Tensor],
        ids: Optional[Tensor],
        cv: Union[int, Tensor],
        n: int,
        kwargs: Dict[str, Any],
    ) -> Optional[_crossfit.CrossFit]:
        """The fold chains of a ``cv=`` fit, or ``None`` when no upstream step needs a
        refit (the fit is then split conformal)."""
        who = type(self).__name__
        if not self._cross_fits:
            raise TypeError(
                f"{who} does not take cv=: cross-fitting (CV+) is available for "
                "SplitConformal, CQR, DistributionalConformal and MonteCarloConformal"
            )
        if kwargs.get("groups") is not None or kwargs.get("weights") is not None:
            raise ValueError(f"{who}: cv= does not combine with groups= or weights=")
        folds = _crossfit.fold_ids(cv, n, who)
        cross = _crossfit.CrossFit(pred, keys, ids, folds, who)
        return cross if cross.active else None

    def _fit_folds(self, cross: _crossfit.CrossFit, target: Tensor, x: Optional[Tensor]) -> None:
        """Out-of-fold scores: the rows of each fold through the copies that never saw
        them."""
        who = type(self).__name__
        n = int(target.shape[0])
        parts = []
        for k in range(cross.k):
            idx = (cross.folds == k).nonzero().squeeze(1)
            assert cross.prov is not None
            pred_k = cross.apply(cross.prov, k, idx)
            x_k = None if x is None else torch.as_tensor(x)[idx.to(torch.as_tensor(x).device)]
            parts.append((idx, self._scores_of(pred_k, target[idx.to(target.device)], x_k)))
        scores = torch.empty(n, dtype=parts[0][1].dtype, device=parts[0][1].device)
        for idx, part in parts:
            scores[idx.to(scores.device)] = part.reshape(-1)
        finite = math.ceil((1.0 - self.alpha) * (n + 1)) <= n
        _out.require_finite(torch.tensor(0.0 if finite else math.inf), self.alpha, n, who, False)
        cross.freeze()
        self._cv = (cross, _crossfit.scores_by_fold(scores.detach(), cross.folds))
        self.q_hat = None
        self._cal_scores = self._cal_weights = self._cal_groups = None
        self._n_cal = n
        self._is_calibrated = True

    def _output_cv(self, pred: Prediction, **kwargs: Any) -> Distribution:
        """The input mapped onto the CV+ interval of each row."""
        who = type(self).__name__
        if kwargs.get("groups") is not None or kwargs.get("test_weights") is not None:
            raise ValueError(
                f"{who} was cross-fitted (cv=), which takes no groups= or test_weights="
            )
        cross, by_fold = cast(Tuple[_crossfit.CrossFit, Tuple[Tensor, ...]], self._cv)
        shape = self._value_shape(pred)
        prov = provenance(pred)
        cross.check_chain(prov)
        lower, upper = _crossfit.cv_plus(
            lambda k, idx: cross.predict(prov, k, idx),
            int(shape[0]),
            max(1, math.prod(shape[1:])),
            by_fold,
            self.alpha,
            self._bounds_at,
            kwargs.get("x"),
            _crossfit.splits_by_rows(prov.base),
        )
        base = pred if isinstance(pred, Distribution) else self._tensor_base(pred)
        return _out.pin(
            base, self.alpha, lower.reshape(shape), upper.reshape(shape), who, self._unbounded
        )

    def _scores_of(self, pred: Prediction, target: Tensor, x: Optional[Tensor]) -> Tensor:
        """Scores ``[n]`` of rows ``pred`` with targets ``target`` (value shape)."""
        inputs = self._inputs(pred)
        scores = self._compute_scores(inputs, _out.rows2d(target))
        if self.normalize_fn is not None and x is not None:
            difficulty = _row_difficulty(self.normalize_fn(inputs, x), scores.shape[0])
            scores = scores / difficulty.clamp(min=1e-8)
        return scores

    def _bounds_at(self, pred: Prediction, q: Tensor, x: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """Bounds ``[r, rows, components]`` of the sets of the rows of ``pred`` at each
        threshold of ``q [r]`` (the CV+ candidates of ``r`` calibration rows)."""
        inputs = self._inputs(pred)
        difficulty = None
        if self.normalize_fn is not None and x is not None:
            difficulty = _row_difficulty(self.normalize_fn(inputs, x), inputs.shape[0])
            difficulty = difficulty.clamp(min=1e-8)
        return self._each_threshold(inputs, q, difficulty)

    def _each_threshold(
        self, inputs: Tensor, q: Tensor, difficulty: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor]:
        """``_build_intervals`` at each threshold of ``q [r]``, stacked first."""
        q = q.to(inputs.dtype if inputs.is_floating_point() else torch.get_default_dtype())
        if q.numel() == 1:
            lower, upper = self._build_intervals(inputs, q.reshape(()), difficulty)
            return lower.unsqueeze(0), upper.unsqueeze(0)
        return torch.vmap(lambda qi: self._build_intervals(inputs, qi, difficulty))(q.reshape(-1))

    def _output(self, pred: Prediction, **kwargs: Any) -> Distribution:
        """The calibrated distribution: here the input (or the distribution a tensor
        stands for) mapped onto the conformal interval of each row."""
        shape = self._value_shape(pred)
        lower, upper = self._interval_of(pred, **kwargs)
        base = pred if isinstance(pred, Distribution) else self._tensor_base(pred)
        return _out.pin(
            base,
            self.alpha,
            lower.reshape(shape),
            upper.reshape(shape),
            type(self).__name__,
            self._unbounded,
        )

    def _thresholds(self, n: int, ref: Tensor, **kwargs: Any) -> Tensor:
        """Calibrated thresholds of ``n`` new rows (per group and test weight), each
        checked to give a bounded set."""
        q = self._per_sample_q(
            n,
            groups=kwargs.get("groups"),
            device=ref.device,
            dtype=ref.dtype if ref.is_floating_point() else torch.get_default_dtype(),
            test_weights=kwargs.get("test_weights"),
        )
        return _out.require_bounded(q, self.alpha, type(self).__name__, self._unbounded)

    # Hooks of the protocol. The defaults treat predictions as points: a tensor as it
    # is, the mean of a distribution.

    def _value_shape(self, pred: Prediction) -> torch.Size:
        return _out.value_shape(pred, type(self).__name__)

    def _keyed(self, pred: Prediction) -> Prediction:
        """What the calibration rows' keys are computed from."""
        return pred

    def _inputs(self, pred: Prediction) -> Tensor:
        """The predictions as ``calibrate`` and ``predict_interval`` take them."""
        return _out.rows2d(_out.center(pred, type(self).__name__))

    def _calibrate_on(self, pred: Prediction, target: Tensor, **kwargs: Any) -> None:
        self.calibrate(self._inputs(pred), _out.rows2d(target), **kwargs)

    def _interval_of(self, pred: Prediction, **kwargs: Any) -> Tuple[Tensor, Tensor]:
        return self.predict_interval(self._inputs(pred), **kwargs)

    def _fit_tensor_base(self, pred: Prediction, target: Tensor) -> None:
        self._law = _out.ResidualLaw.fit(_out.center(pred, type(self).__name__), target)

    def _tensor_base(self, pred: Tensor) -> Distribution:
        """The distribution that a tensor prediction stands for in the output."""
        if self._law is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before use")
        return self._law.distribution(torch.as_tensor(pred), type(self).__name__)


# ---------------------------------------------------------------------------
# Level-Set Conformal Predictor (base for functional/level-set methods)
# ---------------------------------------------------------------------------


class LevelSetConformalPredictor(ConformalPredictor):
    """Base class for conformal predictors that build regions from a function.

    Subclasses use a function of the prediction (density, CDF, frontier) to decide
    whether each candidate ``y`` belongs to the prediction set. :class:`CTI` returns
    the input distribution carrying that set, :class:`DistributionalConformal` maps
    the input onto its interval, and :class:`SLSConformal` returns a region. The base
    class provides a shared :meth:`_grid_search_level_set` utility for grid-based
    interval construction.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import (
        ...     DistributionalConformal,
        ...     LevelSetConformalPredictor,
        ... )
        >>> _ = torch.manual_seed(0)
        >>> dcp = DistributionalConformal(alpha=0.1)  # a LevelSetConformalPredictor subclass
        >>> dcp = dcp.fit(Normal(torch.zeros(200), 1.0), torch.randn(200))
        >>> isinstance(dcp, LevelSetConformalPredictor)
        True
    """

    @staticmethod
    def _grid_search_level_set(
        eval_fn: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        threshold: Tensor,
        y_min: float,
        y_max: float,
        grid_size: int,
    ) -> Tuple[Tensor, Tensor]:
        """Find the bounding box of a level set via grid evaluation.

        Evaluates ``eval_fn(y_grid, x)`` on a uniform grid, identifies grid
        points where the output is at or below *threshold*, and returns the
        tightest ``[lower, upper]`` enclosing box.

        Args:
            eval_fn: ``(y_grid, x) -> values`` where ``y_grid`` has shape
                ``(grid_size,)`` and ``x`` has shape ``(n_test, n_features)``.
                Returns a ``(n_test, grid_size)`` tensor.
            x: Test inputs, shape ``(n_test, n_features)``.
            threshold: Per-sample upper bound for the level set, shape
                ``(n_test,)`` or broadcastable scalar.
            y_min: Lower bound of the evaluation grid.
            y_max: Upper bound of the evaluation grid.
            grid_size: Number of grid points.

        Returns:
            ``(lower, upper)`` tensors of shape ``(n_test, 1)``.  Samples whose
            threshold is ``+inf`` (calibrated quantile not attainable with the
            available calibration data) get ``(-inf, +inf)``: the level set is
            the whole real line, not just the evaluation grid.
        """
        device = x.device
        dtype = x.dtype
        n_test = x.shape[0]

        y_grid = torch.linspace(y_min, y_max, grid_size, device=device, dtype=dtype)
        values = eval_fn(y_grid, x)  # (n_test, grid_size)

        # Ensure threshold broadcasts: (n_test,) or scalar -> (n_test, 1)
        if threshold.dim() == 0 or threshold.shape[0] == 1:
            threshold = threshold.expand(n_test)
        threshold = threshold.view(-1, 1)

        in_set = values <= threshold  # (n_test, grid_size)
        if values.dim() == 1:
            # A single-row eval_fn may return ``(grid_size,)``; the comparison
            # above already broadcast it to ``(n_test, grid_size)``.
            values = values.unsqueeze(0).expand(n_test, -1)

        has_valid = in_set.any(dim=1)

        # First True from left → lower; last True (first True from right) → upper.
        # Empty level sets fall back to the argmin of the values.  Selection
        # uses ``torch.where`` so no host-device synchronisation is needed.
        start_indices = in_set.int().argmax(dim=1)
        end_indices = grid_size - 1 - in_set.flip(dims=[1]).int().argmax(dim=1)
        fallback_idx = values.argmin(dim=1)
        lower = y_grid[torch.where(has_valid, start_indices, fallback_idx)]
        upper = y_grid[torch.where(has_valid, end_indices, fallback_idx)]

        # Infinite threshold: every y is in the prediction set.
        inf_mask = torch.isposinf(threshold.view(-1))
        lower = torch.where(inf_mask, torch.full_like(lower, float("-inf")), lower)
        upper = torch.where(inf_mask, torch.full_like(upper, float("inf")), upper)

        return lower.view(-1, 1), upper.view(-1, 1)

    def _calibrate_on(self, pred: Prediction, target: Tensor, **kwargs: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not take fit(pred, y)")


# ---------------------------------------------------------------------------
# Split Conformal Prediction
# ---------------------------------------------------------------------------


class SplitConformal(ConformalPredictor):
    """Split conformal prediction using absolute residual scores.

    Score: |y - ŷ| (optionally divided by difficulty), the largest over the
    components of a vector target. Interval: ŷ ± q_hat (or ŷ ± q_hat * difficulty
    for normalized CP). ``ŷ`` is a point prediction, or the mean of a distribution.

    Example:
        >>> import torch
        >>> from torchregress.conformal import SplitConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400)
        >>> y = x + 0.5 * torch.randn(400)
        >>> cp = SplitConformal(alpha=0.1).fit(x[:200], y[:200])  # point predictions, targets
        >>> calibrated = cp(x[200:])  # the points plus the law of the residuals
        >>> lower, upper = interval(calibrated)
        >>> lower.shape
        torch.Size([200])

    References
    ----------
    .. [1] Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*.
       Springer. https://link.springer.com/book/10.1007/b106715
    .. [2] Lei, J., Wasserman, L., Rinaldo, A., & Djolonga, J. (2018). Distribution-Free Predictive
       Inference for Regression. In *JASA*, 113(523), 1094-1111. https://arxiv.org/abs/1604.04173
    """

    _cross_fits = True

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        scores = torch.abs(y_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values
        return scores

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if difficulty is not None:
            width = q * difficulty.view(-1, *([1] * (y_pred.dim() - 1)))
        else:
            width = q
        return y_pred - width, y_pred + width


class CVPlus(ConformalPredictor):
    """CV+ and jackknife+ intervals from ``K`` cross-fitted models (Barber et al. 2021).

    Each calibration row is predicted by the model that did not train on it (its
    fold's model), and a new row by all ``K`` models::

        cp = CVPlus(alpha=0.1).fit(oof_pred, y, folds=fold_of_row)
        calibrated = cp([model(x_new) for model in models])  # model k held out fold k
        lower, upper = interval(calibrated)

    With scores ``R_i = |y_i - mu_{-k(i)}(x_i)|`` (the largest over the components of a
    vector target, divided by ``normalize_fn`` when given), the lower bound is the
    ``floor(alpha (n+1))``-th smallest of ``mu_{-k(i)}(x) - R_i`` and the upper bound
    the ``ceil((1-alpha)(n+1))``-th smallest of ``mu_{-k(i)}(x) + R_i`` (eq. 6). The
    guarantee is ``1 - 2 alpha`` minus a small term for ``K``-fold CV+ (Theorem 4), not
    ``1 - alpha``; coverage is usually close to ``1 - alpha``. Jackknife+ is ``K = n``.

    The call returns the members pooled (the equal-weight mixture of distributions, or
    the mean of point predictions with the law of the out-of-fold residuals), mapped
    onto the CV+ interval of each row.

    To cross-fit post-hoc steps (a calibrator fitted on the calibration rows) rather
    than the model, pass ``cv=K`` to the ``fit`` of :class:`SplitConformal` and the
    other interval predictors.

    Example:
        >>> import torch
        >>> from torchregress.conformal import CVPlus
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(200)
        >>> oof = y + 0.3 * torch.randn(200)  # out-of-fold predictions
        >>> folds = torch.arange(200) % 5  # the model (of K = 5) that held each row out
        >>> cp = CVPlus(alpha=0.1).fit(oof, y, folds=folds)
        >>> members = torch.zeros(5, 3)  # the 5 models' predictions of 3 new rows
        >>> lower, upper = interval(cp(members, dim=0))
        >>> lower.shape
        torch.Size([3])

    References
    ----------
    .. [1] Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021).
       Predictive inference with the jackknife+. *The Annals of Statistics*, 49(1), 486-507.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        normalize_fn: Optional[Callable[..., Tensor]] = None,
    ) -> None:
        super().__init__(alpha=alpha, normalize_fn=normalize_fn)
        self.residuals: Optional[Tensor] = None
        self.fold_indices: Optional[Tensor] = None
        self._oof: Optional[Tuple[Tensor, ...]] = None  # the scores of each fold

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        return SplitConformal._compute_scores(cast(SplitConformal, self), y_pred, target)

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        return SplitConformal._build_intervals(cast(SplitConformal, self), y_pred, q, difficulty)

    @records_fit
    def fit(  # type: ignore[override]
        self,
        pred: Prediction,
        y: Tensor,
        *,
        folds: Tensor,
        rows: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> Self:
        """Calibrate on out-of-fold predictions.

        Args:
            pred: Predictions of the calibration rows, each by the model that did not
                train on it: a distribution (its mean is used) or points ``[n, ...]``.
            y: Targets of those rows.
            folds: ``[n]`` fold of each row: ``k`` when model ``k`` (of ``K``, counted
                from 0) did not train on it.
            rows: Optional integer ids of the rows, compared with the ids that
                upstream objects were fitted with.
            x: Optional features, for ``normalize_fn``.

        Returns:
            ``self``, fitted.
        """
        who = type(self).__name__
        shape = self._value_shape(pred)
        n = int(shape[0])
        target = _out.target_like(y, shape, _out.device_of(pred), who)
        fold = torch.as_tensor(folds)
        if fold.dim() != 1 or fold.shape[0] != n:
            raise ValueError(f"{who}: folds needs one entry per row ({n}), got {tuple(fold.shape)}")
        if fold.is_floating_point() or fold.dtype == torch.bool or bool((fold < 0).any()):
            raise ValueError(f"{who}: folds must hold integer fold numbers 0, 1, ...")
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, who, cross_fits=False)
        scores = self._scores_of(pred, target, x)
        finite = math.ceil((1.0 - self.alpha) * (n + 1)) <= n
        _out.require_finite(torch.tensor(0.0 if finite else math.inf), self.alpha, n, who, False)
        self._oof = _crossfit.scores_by_fold(scores.detach(), fold.long())
        self._n_cal = n
        self._is_calibrated = True
        self._fit_tensor_base(pred, target)
        self._rows = (keys, ids)
        return self

    def __call__(  # type: ignore[override]
        self,
        members: Union[Prediction, Sequence[Prediction]],
        *,
        dim: Optional[int] = None,
        x: Optional[Tensor] = None,
    ) -> Distribution:
        """Calibrated predictive distribution of new rows.

        Args:
            members: The ``K`` models' predictions of the new rows, member ``k`` the
                model that held out fold ``k``: a sequence of distributions or tensors,
                or one distribution or tensor whose axis ``dim`` indexes the members.
            dim: The member axis when ``members`` is one prediction.
            x: Features of the new rows, for ``normalize_fn``.
        """
        who = type(self).__name__
        if self._oof is None:
            raise RuntimeError(f"{who} must be fitted before use: call fit(pred, y, folds=) first")
        by_fold = self._oof
        preds = _member_list(members, dim, who)
        k = len(by_fold)
        if len(preds) != k:
            raise ValueError(
                f"{who} was fitted with {k} folds, so it takes {k} members (member k held "
                f"out fold k); got {len(preds)}"
            )
        shape = self._value_shape(preds[0])
        if any(self._value_shape(p) != shape for p in preds[1:]):
            raise ValueError(f"{who}: the members predict values of different shapes")
        lower, upper = _crossfit.cv_plus(
            lambda j, idx: preds[j] if idx is None else _crossfit.take_rows(preds[j], idx),
            int(shape[0]),
            max(1, math.prod(shape[1:])),
            by_fold,
            self.alpha,
            self._bounds_at,
            x,
            all(_crossfit.splits_by_rows(p) for p in preds),
        )
        if all(isinstance(p, Distribution) for p in preds):
            base = mixture(cast(List[Distribution], preds))
        elif not any(isinstance(p, Distribution) for p in preds):
            points = torch.stack([torch.as_tensor(p) for p in preds]).mean(0)
            base = self._tensor_base(points)
        else:
            raise TypeError(f"{who}: the members must be all distributions or all tensors")
        out = _out.pin(
            base, self.alpha, lower.reshape(shape), upper.reshape(shape), who, self._unbounded
        )
        return mark(_out.set_level(out, self.alpha), base, self, x=x)

    def calibrate_ensemble(
        self,
        y_pred_oob: Tensor,
        target: Tensor,
        fold_indices: Tensor,
        *,
        mask: Optional[Tensor] = None,
    ) -> None:
        """Calibrate on out-of-fold predictions.

        Args:
            y_pred_oob: Out-of-fold predictions [n_samples, output_dim].
            target: True values [n_samples, output_dim].
            fold_indices: 1-D integer tensor [n_samples] of fold indices.
            mask: Optional boolean mask.
        """
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            y_pred_oob = y_pred_oob[mask_1d]
            target = target[mask_1d]
            fold_indices = fold_indices[mask_1d]

        if y_pred_oob.shape[0] == 0:
            raise ValueError("Calibration set is empty after masking.")

        # Compute absolute residuals
        self.residuals = torch.abs(y_pred_oob - target)
        if self.residuals.dim() > 1:
            self.residuals = self.residuals.max(dim=-1).values

        self.fold_indices = fold_indices.long()
        self._is_calibrated = True

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Predict intervals using CV+ combination of member predictions.

        Uses the Barber et al. (2021, eq. 6) ranks: the lower endpoint is the
        ``floor(alpha (n+1))``-th smallest of ``mu_{-i}(x) - R_i`` (``-inf``
        when that rank is 0) and the upper endpoint the
        ``ceil((1-alpha)(n+1))``-th smallest of ``mu_{-i}(x) + R_i`` (``+inf``
        when that rank exceeds ``n``).

        Args:
            y_pred: Member predictions of shape [K, n_test_samples, output_dim]
                where K is the number of folds/models.
            groups: Unused, kept for signature compatibility.
            x: Unused, kept for signature compatibility.
            test_weights: Not supported (CV+ is unweighted); must be ``None``.

        Returns:
            Tuple of (lower_bound, upper_bound) tensors of shape [n_test_samples, output_dim].
        """
        if test_weights is not None:
            raise ValueError("CVPlus does not support test_weights.")
        if not self._is_calibrated or self.residuals is None or self.fold_indices is None:
            raise RuntimeError(
                "Predictor must be calibrated before making predictions. "
                "Call calibrate_ensemble() first."
            )

        device = y_pred.device
        fold_indices = self.fold_indices.to(device)
        residuals = self.residuals.to(device)

        # Finite-sample order statistics over the n_cal candidates
        # (Barber et al., 2021, eq. 6): q^-  = floor(alpha (n+1))-th smallest of
        # mu_{-i}(x) - R_i and q^+ = ceil((1-alpha)(n+1))-th smallest of
        # mu_{-i}(x) + R_i; infinite when the rank falls outside [1, n].
        n_cal = int(fold_indices.shape[0])
        k_upper = math.ceil((n_cal + 1) * (1.0 - self.alpha))
        k_lower = math.floor((n_cal + 1) * self.alpha)
        res = residuals.view(-1, *([1] * (y_pred.dim() - 1)))

        # Candidates are (n_cal, test rows, ...): with CV+ n_cal is the whole
        # training set, so build them in test-row blocks (O(n_cal) memory per
        # block) and take the k-th order statistic with kthvalue, not a sort.
        if y_pred.shape[1] == 0:
            return y_pred[0].clone(), y_pred[0].clone()
        per_row = n_cal * max(1, math.prod(y_pred.shape[2:]))
        block = max(1, (1 << 24) // max(1, per_row))
        lowers, uppers = [], []
        for start in range(0, y_pred.shape[1], block):
            # Member predictions: [K, b, D] -> [n_cal, b, D]
            pred_per_cal = y_pred[:, start : start + block][fold_indices]
            if k_lower >= 1:
                lowers.append(torch.kthvalue(pred_per_cal - res, k_lower, dim=0).values)
            else:
                lowers.append(torch.full_like(pred_per_cal[0], float("-inf")))
            if k_upper <= n_cal:
                uppers.append(torch.kthvalue(pred_per_cal + res, k_upper, dim=0).values)
            else:
                uppers.append(torch.full_like(pred_per_cal[0], float("inf")))
        lower_bound = torch.cat(lowers, dim=0)
        upper_bound = torch.cat(uppers, dim=0)

        return lower_bound, upper_bound


class EnsembleBatchCP(ConformalPredictor):
    """Ensemble Batch Prediction Intervals (EnbPI) / Bootstrap+ Conformal Predictor.

    Uses out-of-bag ensemble predictions and residuals to construct conformal
    intervals, avoiding training separate leave-one-out models.

    During calibration, expects:
    - y_pred_oob: Out-of-bag predictions for each training sample, shape [n_samples, output_dim].
    - target: True values, shape [n_samples, output_dim].

    During prediction, expects:
    - y_pred_mean: Ensemble mean prediction, shape [n_test_samples, output_dim].

    Example:
        >>> import torch
        >>> from torchregress.conformal import EnsembleBatchCP
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(200)
        >>> oob = y + 0.3 * torch.randn(200)  # out-of-bag ensemble predictions
        >>> cp = EnsembleBatchCP(alpha=0.1).fit(oob, y)
        >>> lower, upper = interval(cp(torch.zeros(5)))  # ensemble means of new rows
        >>> lower.shape
        torch.Size([5])

    References
    ----------
    .. [1] Xu, C., & Xie, M. (2021). Conformal prediction interval for dynamic
       time-series. *Proceedings of the 38th International Conference on Machine Learning*.
    """

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        scores = torch.abs(y_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values
        return scores

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if difficulty is not None:
            width = q * difficulty.view(-1, *([1] * (y_pred.dim() - 1)))
        else:
            width = q
        return y_pred - width, y_pred + width


# ---------------------------------------------------------------------------
# Conformalized Quantile Regression (CQR)
# ---------------------------------------------------------------------------


class CQR(ConformalPredictor):
    """Conformalized Quantile Regression.

    ``q_lo`` and ``q_hi`` are the central ``1 - alpha`` interval of a
    distribution, or a tensor ``[n, 2d]`` of lower then upper quantiles.

    Score: max(q_lo - y, y - q_hi).
    Interval: [q_lo - q_hat, q_hi + q_hat]. Called on a distribution, CQR returns
    it widened (or narrowed) about the midpoint of that interval; called on
    quantile pairs, a :class:`~torchregress.distributions.QuantileDistribution`
    through the two conformal quantiles.

    Args:
        alpha: Miscoverage rate.
        normalize_fn: Optional difficulty normalization.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import CQR
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(400) * 3
        >>> y = x + (0.2 + 0.5 * x) * torch.randn(400)
        >>> def model(rows):  # any predictive distribution
        ...     return Normal(x[rows], 0.3 + 0.3 * x[rows])
        >>> cqr = CQR(alpha=0.1).fit(model(slice(0, 200)), y[:200])
        >>> lower, upper = interval(cqr(model(slice(200, None))))
        >>> lower.shape
        torch.Size([200])

    References
    ----------
    .. [1] Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized Quantile Regression.
       In *NeurIPS 2019*. https://arxiv.org/abs/1905.03222
    """

    _cross_fits = True

    def __init__(
        self,
        alpha: float = 0.1,
        normalize_fn: Optional[Callable[..., Tensor]] = None,
    ) -> None:
        super().__init__(alpha=alpha, normalize_fn=normalize_fn)

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        # A 1-D target must gain a trailing feature axis before the
        # arithmetic below: [N] - [N, 1] would broadcast to [N, N] and
        # silently produce garbage scores (max over all targets per row).
        if target.dim() == 1 and y_pred.dim() > 1:
            target = target.unsqueeze(-1)
        n_feat = target.shape[-1] if target.dim() > 1 else 1
        lower_pred = y_pred[..., :n_feat]
        upper_pred = y_pred[..., n_feat:]
        scores = torch.maximum(target - upper_pred, lower_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values
        return scores

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        n_feat = y_pred.shape[-1] // 2
        lower_pred = y_pred[..., :n_feat]
        upper_pred = y_pred[..., n_feat:]
        if difficulty is not None:
            width = q * difficulty.view(-1, *([1] * (lower_pred.dim() - 1)))
        else:
            width = q
        return lower_pred - width, upper_pred + width

    # Post-hoc protocol: a distribution gives its central 1 - alpha interval; a tensor
    # holds the lower then the upper quantiles, [n, 2d].

    def _value_shape(self, pred: Prediction) -> torch.Size:
        if isinstance(pred, Distribution):
            return super()._value_shape(pred)
        t = torch.as_tensor(pred)
        if t.dim() != 2 or t.shape[-1] % 2:
            raise ValueError(
                f"{type(self).__name__} takes a distribution, or a tensor [n, 2d] of the "
                f"lower then the upper quantiles; got shape {tuple(t.shape)}"
            )
        return torch.Size((t.shape[0], t.shape[1] // 2))

    def _inputs(self, pred: Prediction) -> Tensor:
        if isinstance(pred, Distribution):
            lower, upper = interval(pred, self.alpha)
            return torch.cat([_out.rows2d(lower), _out.rows2d(upper)], dim=-1)
        return torch.as_tensor(pred)

    def _fit_tensor_base(self, pred: Prediction, target: Tensor) -> None:
        pass

    def _tensor_base(self, pred: Tensor) -> Distribution:
        t = torch.as_tensor(pred)
        d = t.shape[-1] // 2
        levels = torch.tensor([self.alpha / 2, 1 - self.alpha / 2], dtype=t.dtype, device=t.device)
        return QuantileDistribution(
            levels, torch.stack([t[..., :d], t[..., d:]], dim=-1), validate_args=False
        )


class UACQR(CQR):
    """Uncertainty-aware CQR: normalize nonconformity scores by predicted band width.

    This is a thin wrapper over :class:`CQR` that sets ``normalize_fn`` to divide
    scores by the predicted quantile interval width :math:`(q_{\\mathrm{hi}} -
    q_{\\mathrm{lo}})` (clamped).  Wider model-predicted bands therefore receive
    proportionally wider conformal corrections—an uncertainty-aware adaptive
    variant of CQR without changing the score definition.

    Training and calibration use the same pinball / CQR conventions as
    :class:`CQR`.  If ``x`` is omitted on :meth:`calibrate` or
    :meth:`predict_interval`, a dummy tensor is supplied so normalization runs
    from ``y_pred`` alone (the base class only applies ``normalize_fn`` when
    ``x`` is not ``None``).

    Args:
        alpha: Miscoverage rate.
        min_width: Floor on :math:`q_{\\mathrm{hi}} - q_{\\mathrm{lo}}` for division.
        aggregation: ``\"mean\"`` or ``\"max\"`` across output dimensions for multi-target.

    Example:
        >>> import torch
        >>> from torchregress.conformal import UACQR
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> q = torch.randn(400, 1)
        >>> pred = torch.cat([q - 1, q + 1], dim=-1)  # [lower, upper] quantiles
        >>> y = q + 0.5 * torch.randn(400, 1)
        >>> cp = UACQR(alpha=0.1).fit(pred[:200], y[:200])
        >>> lower, upper = interval(cp(pred[200:]))
        >>> lower.shape
        torch.Size([200, 1])

    References
    ----------
    .. [1] Rossellini, R., et al. (2023). Integrating Uncertainty Awareness into Conformalized
       Quantile Regression. In *arXiv:2306.08693*. https://arxiv.org/abs/2306.08693
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        min_width: float = 1e-6,
        aggregation: str = "mean",
    ) -> None:
        self._uacqr_min_width = float(min_width)
        if aggregation not in ("mean", "max"):
            raise ValueError('aggregation must be "mean" or "max".')
        self._uacqr_aggregation = aggregation
        super().__init__(alpha=alpha, normalize_fn=self._uacqr_difficulty)

    def _uacqr_difficulty(self, y_pred: Tensor, x: Tensor) -> Tensor:
        del x
        n_feat = y_pred.shape[-1] // 2
        lower_pred = y_pred[..., :n_feat]
        upper_pred = y_pred[..., n_feat:]
        width = (upper_pred - lower_pred).clamp(min=self._uacqr_min_width)
        if self._uacqr_aggregation == "max":
            return width.max(dim=-1).values
        return width.mean(dim=-1)

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        if x is None:
            x = torch.zeros((y_pred.shape[0], 1), device=y_pred.device, dtype=y_pred.dtype)
        super().calibrate(y_pred, target, mask=mask, groups=groups, weights=weights, x=x)

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if x is None:
            x = torch.zeros((y_pred.shape[0], 1), device=y_pred.device, dtype=y_pred.dtype)
        return super().predict_interval(y_pred, groups=groups, x=x, test_weights=test_weights)


# ---------------------------------------------------------------------------
# Locally Valid and Discriminative Prediction Intervals (LVD)
# ---------------------------------------------------------------------------


class LocalConformal(ConformalPredictor):
    """Locally Valid and Discriminative (LVD) Conformal Predictor.

    Uses kernel regression to weigh calibration residuals based on the similarity
    between the test point and calibration points in feature space, achieving local
    coverage guarantees.

    Args:
        alpha: Miscoverage rate.
        K_obj: Optional custom kernel object implementing `K(x1, x2)` and `Ki(xi, Xs)`.
        bandwidth: Bandwidth parameter for the default Gaussian kernel.

    Example:
        >>> import torch
        >>> from torchregress.conformal import LocalConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(400, 1)
        >>> y = x[:, 0] + (0.1 + x[:, 0]) * torch.randn(400)  # noisier at large x
        >>> cp = LocalConformal(alpha=0.1, bandwidth=0.2)
        >>> cp = cp.fit(x[:200, 0], y[:200], x=x[:200])  # predictions, targets, features
        >>> lower, upper = interval(cp(x[200:, 0], x=x[200:]))
        >>> width, x_test = upper - lower, x[200:, 0]
        >>> bool(width[x_test > 0.8].mean() > width[x_test < 0.2].mean())
        True

    References
    ----------
    .. [1] Lin, Z., Trivedi, S., & Sun, J. (2021). Locally Valid and Discriminative Prediction
       Intervals for Deep Learning Models. In *NeurIPS 2021*.
       https://proceedings.neurips.cc/paper_files/paper/2021/file/46c7cb50b373877fb2f8d5c4517bb969-Paper.pdf
    """

    _unbounded = (
        "too little kernel weight from calibration rows near these rows; widen the "
        "bandwidth, raise alpha or calibrate on more rows"
    )

    def __init__(
        self,
        alpha: float = 0.1,
        K_obj: Optional[Any] = None,
        bandwidth: float = 1.0,
    ) -> None:
        super().__init__(alpha=alpha)
        self.K_obj = K_obj
        self.bandwidth = bandwidth
        self.X_cal: Optional[Tensor] = None
        self.resids: Optional[Tensor] = None
        self.weights_cal: Optional[Tensor] = None
        self.groups_cal: Optional[Tensor] = None

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        if x is None:
            raise ValueError("LocalConformal requires features `x` at calibration time.")

        # Apply mask
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            y_pred = y_pred[mask_1d]
            target = target[mask_1d]
            x = x[mask_1d]
            if groups is not None:
                groups = groups[mask_1d]
            if weights is not None:
                weights = weights[mask_1d]

        scores = torch.abs(y_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values

        # Sort residuals and features by residual score
        sorted_idx = torch.argsort(scores)
        sorted_scores = scores[sorted_idx]
        sorted_x = x[sorted_idx]

        # Append infinity to scores as per standard LVD to account for test point
        device = y_pred.device
        dtype = y_pred.dtype
        self.resids = torch.cat(
            [sorted_scores, torch.tensor([float("inf")], device=device, dtype=dtype)]
        )
        self.X_cal = sorted_x.detach().clone()
        self.weights_cal = weights[sorted_idx] if weights is not None else None
        self.groups_cal = groups[sorted_idx] if groups is not None else None
        self._is_calibrated = True

    # Test rows per kernel block: every (rows, n_cal) intermediate stays below
    # ~2**24 elements, so memory is O(n_cal) per block instead of O(n_test *
    # n_cal) -- the dense version needed tens of GB at 10^4 x 10^4.
    _BLOCK_ELEMS = 1 << 24

    def _local_quantiles(self, x: Tensor, groups: Optional[Tensor]) -> Tensor:
        """Weighted-residual quantile per test row, computed in row blocks."""
        assert self.X_cal is not None and self.resids is not None
        n_cal = int(self.X_cal.shape[0])
        block = max(1, self._BLOCK_ELEMS // max(1, n_cal + 1))
        out = [
            self._local_quantiles_block(
                x[i : i + block], None if groups is None else groups[i : i + block]
            )
            for i in range(0, x.shape[0], block)
        ]
        return torch.cat(out, dim=0) if out else self.resids.new_empty(0)

    def _local_quantiles_block(self, x: Tensor, groups: Optional[Tensor]) -> Tensor:
        assert self.X_cal is not None and self.resids is not None
        M = x.shape[0]
        N = self.X_cal.shape[0]
        device = x.device
        dtype = x.dtype

        # Compute kernel weights
        if self.K_obj is not None:
            try:
                kis, _ = self.K_obj.Ki(x, self.X_cal)
                if kis.dim() == 1:
                    kis = kis.unsqueeze(0)
            except Exception:
                kis_list = []
                for i in range(M):
                    ki, _ = self.K_obj.Ki(x[i], self.X_cal)
                    kis_list.append(ki)
                kis = torch.stack(kis_list, dim=0)
        else:
            dist_sq = torch.cdist(x.float(), self.X_cal.float(), p=2.0) ** 2
            dist_sq = dist_sq.to(dtype)
            kis = torch.exp(-dist_sq / (2 * self.bandwidth**2))

        # Apply Mondrian group mask if present
        if groups is not None and self.groups_cal is not None:
            group_mask = groups.unsqueeze(1) == self.groups_cal.unsqueeze(0).to(groups.device)
            kis = kis * group_mask.to(kis.dtype)

        # Append self-similarity of test point (usually 1.0)
        w_self = torch.ones((M, 1), device=device, dtype=dtype)
        weights_all = torch.cat([kis, w_self], dim=1)  # (M, N + 1)

        # Incorporate importance weights if present
        if self.weights_cal is not None:
            weights_all[:, :N] = weights_all[:, :N] * self.weights_cal.unsqueeze(0).to(device)

        # Normalize weights
        total_weights = weights_all.sum(dim=1, keepdim=True)
        total_weights = torch.max(total_weights, torch.tensor(1e-8, device=device, dtype=dtype))
        normalized_weights = weights_all / total_weights

        # Compute cumulative sum
        cum_weights = torch.cumsum(normalized_weights, dim=1)  # (M, N + 1)

        # Find the first index where the cumulative kernel mass reaches the
        # finite-sample level over the augmented N+1 set (Lin et al., 2021):
        # the k-th order statistic of the n+1 residuals corresponds to a
        # mass threshold of ceil((N+1)*(1-alpha))/(N+1).  When the cumulative
        # distribution never reaches ``q_level`` (e.g. floating-point error in
        # the final ``cum_weights`` entry, which should be 1.0 by construction),
        # ``argmax`` of an all-False mask returns 0 — silently picking the
        # smallest residual.  We append a sentinel True column so that the
        # search always returns the index of the appended ``self.resids``
        # ``inf`` entry (= the last valid index into ``resids``), which
        # surfaces as an unbounded interval rather than a wrongly-tight one.
        n_aug = N + 1
        k = math.ceil(n_aug * (1.0 - self.alpha))
        q_level = min(k / n_aug, 1.0)
        hits = cum_weights >= q_level
        sentinel = torch.ones((hits.shape[0], 1), dtype=torch.bool, device=hits.device)
        idx = torch.argmax(torch.cat([hits, sentinel], dim=1).to(torch.int8), dim=1)
        # ``idx`` is in ``[0, N+1]``.  Derive ``n_cal`` from the actual
        # ``X_cal`` length rather than ``resids.shape[0]`` so the clip is
        # robust to future changes that drop or extend the sentinel tail.
        n_cal = int(self.X_cal.shape[0])
        idx = idx.clamp(max=n_cal)

        # Fetch the corresponding quantiles
        resids_device = self.resids.to(device)
        q = resids_device[idx]  # (M,)
        return q

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if test_weights is not None:
            raise ValueError("LocalConformal does not support test_weights.")
        if not self._is_calibrated or self.resids is None or self.X_cal is None:
            raise RuntimeError("Predictor must be calibrated before making predictions.")
        if x is None:
            raise ValueError("LocalConformal requires test features `x` at prediction time.")

        q = self._local_quantiles(x, groups)

        # Broadcast q to y_pred shape
        q = q.view(-1, *([1] * (y_pred.dim() - 1)))

        return y_pred - q, y_pred + q

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError("Use predict_interval() directly.")


class LocalConformalMAD(LocalConformal):
    """Locally Valid and Discriminative Conformal Predictor with MAD scaling.

    Uses normalized residuals scaled by a predicted local standard deviation/MAD,
    achieving heteroscedastic local coverage.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import LocalConformalMAD
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(400, 1)
        >>> y = x[:, 0] + (0.1 + x[:, 0]) * torch.randn(400)
        >>> def model(rows):  # the spread of each row is its standard deviation
        ...     return Normal(x[rows, 0], 0.1 + x[rows, 0])
        >>> cp = LocalConformalMAD(alpha=0.1, bandwidth=0.2)
        >>> cp = cp.fit(model(slice(0, 200)), y[:200], x=x[:200])
        >>> lower, upper = interval(cp(model(slice(200, None)), x=x[200:]))
        >>> lower.shape
        torch.Size([200])

    References
    ----------
    .. [1] Lin, Z., Trivedi, S., & Sun, J. (2021). Locally Valid and Discriminative Prediction
       Intervals for Deep Learning Models. In *NeurIPS 2021*.
       https://proceedings.neurips.cc/paper_files/paper/2021/file/46c7cb50b373877fb2f8d5c4517bb969-Paper.pdf
    """

    def __init__(
        self,
        alpha: float = 0.1,
        K_obj: Optional[Any] = None,
        bandwidth: float = 1.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__(alpha=alpha, K_obj=K_obj, bandwidth=bandwidth)
        self.eps = eps

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        mad: Optional[Tensor] = None,
    ) -> None:
        if x is None:
            raise ValueError("LocalConformalMAD requires features `x` at calibration time.")
        if mad is None:
            raise ValueError(
                "LocalConformalMAD requires MAD/uncertainty estimates `mad` at calibration time."
            )

        # Apply mask
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            y_pred = y_pred[mask_1d]
            target = target[mask_1d]
            x = x[mask_1d]
            mad = mad[mask_1d]
            if groups is not None:
                groups = groups[mask_1d]
            if weights is not None:
                weights = weights[mask_1d]

        raw_scores = torch.abs(y_pred - target)
        if raw_scores.dim() > 1:
            raw_scores = raw_scores.max(dim=-1).values

        # Normalize residuals by MAD + eps
        mad_flat = mad.squeeze(-1) if mad.dim() > 1 else mad
        scores = raw_scores / (self.eps + torch.abs(mad_flat))

        # Sort normalized residuals and features together
        sorted_idx = torch.argsort(scores)
        sorted_scores = scores[sorted_idx]
        sorted_x = x[sorted_idx]

        device = y_pred.device
        dtype = y_pred.dtype
        self.resids = torch.cat(
            [sorted_scores, torch.tensor([float("inf")], device=device, dtype=dtype)]
        )
        self.X_cal = sorted_x.detach().clone()
        self.weights_cal = weights[sorted_idx] if weights is not None else None
        self.groups_cal = groups[sorted_idx] if groups is not None else None
        self._is_calibrated = True

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        mad: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if test_weights is not None:
            raise ValueError("LocalConformalMAD does not support test_weights.")
        if not self._is_calibrated or self.resids is None or self.X_cal is None:
            raise RuntimeError("Predictor must be calibrated before making predictions.")
        if x is None:
            raise ValueError("LocalConformalMAD requires test features `x` at prediction time.")
        if mad is None:
            raise ValueError(
                "LocalConformalMAD requires test MAD estimates `mad` at prediction time."
            )

        q = self._local_quantiles(x, groups)

        # Reshape q to broadcast with y_pred
        q = q.view(-1, *([1] * (y_pred.dim() - 1)))

        # Widen the interval by the test MAD
        mad_val = torch.abs(mad) + self.eps
        while mad_val.dim() < y_pred.dim():
            mad_val = mad_val.unsqueeze(-1)

        width = q * mad_val
        return y_pred - width, y_pred + width

    @records_fit
    def fit(  # type: ignore[override]
        self,
        pred: Prediction,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        mad: Optional[Tensor] = None,
    ) -> Self:
        """Calibrate on held-out rows (see :meth:`ConformalPredictor.fit`).

        ``x`` (features) is required. ``mad`` is the predicted spread of each row,
        ``[n]``; by default the standard deviation of a distribution ``pred`` (averaged
        over the components of a vector target).
        """
        return self._fit(pred, y, rows, groups=groups, weights=weights, x=x, mad=mad)

    def __call__(  # type: ignore[override]
        self,
        pred: Prediction,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        mad: Optional[Tensor] = None,
    ) -> Distribution:
        """Calibrated predictive distribution of new rows (see
        :meth:`ConformalPredictor.__call__`); ``x`` is required, ``mad`` as in :meth:`fit`.
        """
        return self._call(pred, groups=groups, x=x, mad=mad)

    def _spread(self, pred: Prediction, mad: Optional[Tensor]) -> Optional[Tensor]:
        if mad is None and isinstance(pred, Distribution):
            return _out.rows2d(_out.spread(pred, type(self).__name__)).mean(-1)
        return mad

    def _calibrate_on(
        self, pred: Prediction, target: Tensor, mad: Optional[Tensor] = None, **kwargs: Any
    ) -> None:
        self.calibrate(
            self._inputs(pred), _out.rows2d(target), mad=self._spread(pred, mad), **kwargs
        )

    def _interval_of(
        self, pred: Prediction, mad: Optional[Tensor] = None, **kwargs: Any
    ) -> Tuple[Tensor, Tensor]:
        return self.predict_interval(self._inputs(pred), mad=self._spread(pred, mad), **kwargs)


class CTI(LevelSetConformalPredictor):
    """Conformal Thresholded Intervals: density level sets, the smallest prediction sets.

    The score is the negative log-density, ``-log p(y | x)``, so the set of a row is
    the level set ``{y : -log p(y | x) <= q_hat}`` of its predictive distribution:
    the smallest set with the calibrated coverage, and a union of intervals when the
    predictive is multimodal. A call returns the input distribution unchanged,
    carrying that set. :func:`~torchregress.distributions.contains` tests membership,
    and :func:`~torchregress.distributions.interval` returns the smallest interval
    that holds the set (scalar targets), found on a ``grid_size`` grid over the
    input's quantile range and refined by bisection. For a vector target (an event
    shape) the set is a joint level set: ``contains`` works and ``interval`` raises.

    Args:
        alpha: Miscoverage rate.
        grid_size: Number of grid points of the interval search (default: 500).

    Example:
        >>> import torch
        >>> from torch.distributions import Categorical, MixtureSameFamily, Normal
        >>> from torchregress.conformal import CTI
        >>> from torchregress.distributions import contains, interval
        >>> _ = torch.manual_seed(0)
        >>> def predict(n):  # a bimodal predictive, modes at -2 and +2
        ...     modes = Normal(torch.tensor([-2.0, 2.0]).expand(n, 2), 0.5)
        ...     return MixtureSameFamily(Categorical(torch.ones(n, 2)), modes)
        >>> cp = CTI(alpha=0.1).fit(predict(500), predict(500).sample())
        >>> out = cp(predict(3))  # the same mixtures, carrying their level sets
        >>> contains(out, torch.tensor([2.0, 0.0, -2.0]))  # the gap between modes is out
        tensor([ True, False,  True])
        >>> lower, upper = interval(out)  # the smallest interval that holds each set
        >>> bool((lower < -2.5).all() and (upper > 2.5).all())
        True

    References
    ----------
    .. [1] Luo, R., & Zhou, Z. (2025). Conformal Thresholded Intervals for Efficient Regression.
       In *AAAI 2025*. https://arxiv.org/abs/2407.14495
    """

    def __init__(
        self,
        alpha: float = 0.1,
        grid_size: int = 500,
    ) -> None:
        super().__init__(alpha=alpha)
        self.grid_size = grid_size

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        # y_pred here is log p(y | x) values from calibration
        return -y_pred.view(-1)  # negative log-density as score

    # ty: ignore[invalid-method-override]  # subclass-specific first-parameter name; positional API stays compatible
    def calibrate(
        self,
        log_density_cal: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        """Calibrate CTI.

        Args:
            log_density_cal: Log-density values log p(y_cal | x_cal),
                shape ``(n_cal,)`` or ``(n_cal, 1)``.
            target: Calibration targets (used only for masking).
            mask: Optional mask.
            groups: Optional Mondrian groups.
            weights: Optional importance weights.
            x: Unused (density values already computed).
        """
        # Bypass normalize_fn — CTI uses density directly
        norm_fn_backup = self.normalize_fn
        self.normalize_fn = None
        super().calibrate(log_density_cal, target, mask=mask, groups=groups, weights=weights)
        self.normalize_fn = norm_fn_backup

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        # CTI intervals are built via predict_intervals_from_density instead
        raise NotImplementedError(
            "CTI intervals require a density function. "
            "Use predict_intervals_from_density() instead."
        )

    def predict_intervals_from_density(
        self,
        density_fn: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        y_min: float,
        y_max: float,
        *,
        groups: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Build prediction intervals from density level sets.

        For each test point, evaluates the density on a grid and returns
        the tightest [lower, upper] bounding box of the level set.

        Args:
            density_fn: ``(y_grid, x) -> log_density``.  ``y_grid`` has
                shape ``(grid_size,)`` and ``x`` has shape ``(n_features,)``.
                Returns ``(grid_size,)`` log-densities.
            x: Test inputs, shape ``(n_test, n_features)``.
            y_min: Lower bound of the evaluation grid.
            y_max: Upper bound of the evaluation grid.
            groups: Mondrian group ids of the test points (required when
                calibrated with ``groups``); each point uses its own group's
                threshold.

        Returns:
            (lower, upper) tensors of shape ``(n_test, 1)``; ``(-inf, +inf)``
            for points whose threshold is ``+inf``.
        """
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError("Call calibrate() first.")

        q = self._per_sample_q(x.shape[0], groups=groups, device=x.device, dtype=x.dtype)

        def eval_fn(y_grid: Tensor, x_batch: Tensor) -> Tensor:
            return -density_fn(y_grid, x_batch)

        # Try vectorized level-set search first; fall back to per-sample
        # loop if the user-provided density_fn does not support batching.
        try:
            return self._grid_search_level_set(eval_fn, x, q, y_min, y_max, self.grid_size)
        except Exception as exc:
            logger.debug(f"CTI grid search failed, falling back to per-sample loop: {exc}")

        n_test = x.shape[0]
        y_grid = torch.linspace(y_min, y_max, self.grid_size, device=x.device, dtype=x.dtype)
        lower = torch.full((n_test, 1), y_max, device=x.device, dtype=x.dtype)
        upper = torch.full((n_test, 1), y_min, device=x.device, dtype=x.dtype)

        for i in range(n_test):
            if torch.isposinf(q[i]):
                lower[i, 0] = float("-inf")
                upper[i, 0] = float("inf")
                continue
            log_dens = density_fn(y_grid, x[i])
            neg_log_dens = -log_dens
            in_set = neg_log_dens <= q[i]
            if in_set.any():
                indices = in_set.nonzero(as_tuple=True)[0]
                lower[i, 0] = y_grid[indices[0]]
                upper[i, 0] = y_grid[indices[-1]]
            else:
                mode_idx = log_dens.argmax()
                lower[i, 0] = y_grid[mode_idx]
                upper[i, 0] = y_grid[mode_idx]

        return lower, upper

    # Post-hoc protocol: the score is the input's negative log-density, and the call
    # returns the input carrying its level set.

    def _value_shape(self, pred: Prediction) -> torch.Size:
        who = type(self).__name__
        if not isinstance(pred, Distribution):
            raise TypeError(
                f"{who} takes distributions (it scores their log-density), got a tensor"
            )
        if len(pred.batch_shape) != 1:
            raise TypeError(
                f"{who} scores one density per row, so the batch shape must be [n], got "
                f"{tuple(pred.batch_shape)}; for a joint level set over the trailing axes, "
                "pass Independent(dist, k)"
            )
        return _out.value_shape(pred, who)

    def _calibrate_on(self, pred: Prediction, target: Tensor, **kwargs: Any) -> None:
        dist = cast(Distribution, pred)
        ref = _reference_tensor(dist)
        value = target.to(ref.dtype) if target.is_floating_point() else target
        with torch.no_grad():
            log_density = _out.log_density(dist, value)
        if bool(torch.isnan(log_density).any()):
            raise ValueError(f"{type(self).__name__}: some calibration log-densities are NaN")
        self.calibrate(log_density.reshape(-1, 1), _out.rows2d(target), **kwargs)

    def _output(self, pred: Prediction, **kwargs: Any) -> Distribution:
        dist = cast(Distribution, pred)
        threshold = self._thresholds(self._value_shape(dist)[0], _reference_tensor(dist), **kwargs)
        return _out.with_set(dist, _out.DensitySet(dist, threshold, self.alpha, self.grid_size))

    def _fit_tensor_base(self, pred: Prediction, target: Tensor) -> None:
        pass


# ---------------------------------------------------------------------------
# Distributional Conformal Prediction
# ---------------------------------------------------------------------------


class DistributionalConformal(LevelSetConformalPredictor):
    """PIT-band conformal prediction with approximate conditional coverage.

    Chernozhukov DCP-inspired score ``|2*F(y|x) - 1|`` used as a PIT-band
    nonconformity score.  Requires a model that outputs CDF values
    ``F(y | x)`` for each calibration/test point.

    Score: ``|2*F(y|x) - 1|`` (deterministic symmetric PIT-band score).
    Interval: invert the CDF at ``[(1-q_hat)/2, (1+q_hat)/2]`` after
        conformal adjustment of ``q_hat``.

    Args:
        alpha: Miscoverage rate.

    Called on a distribution, the set is its central interval at the calibrated
    PIT level, ``[F^{-1}((1 - q_hat) / 2), F^{-1}((1 + q_hat) / 2)]``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import DistributionalConformal
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400)
        >>> y = x + 0.5 * torch.randn(400)
        >>> def model(rows):  # too narrow: the noise has scale 0.5
        ...     return Normal(x[rows], 0.3)
        >>> dcp = DistributionalConformal(alpha=0.1).fit(model(slice(0, 200)), y[:200])
        >>> calibrated = dcp(model(slice(200, None)))
        >>> bool((calibrated.stddev > 0.4).all())
        True

    References
    ----------
    .. [1] Chernozhukov, V., Wüthrich, K., & Zhu, Y. (2021). Distributional Conformal Prediction.
       In *PNAS*, 118(48). https://arxiv.org/abs/1909.07889
    """

    _cross_fits = True

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        # y_pred here = F(y | x) = CDF values, shape (n,) or (n, 1)
        pit = y_pred.view(-1)
        # Symmetric PIT score: how far from uniform
        return torch.abs(2 * pit - 1)

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError(
            "Distributional CP intervals require CDF/ICDF functions. "
            "Use predict_intervals_from_cdf() instead."
        )

    def predict_intervals_from_cdf(
        self,
        icdf_fn: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        *,
        groups: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Build prediction intervals by inverting the calibrated CDF.

        Args:
            icdf_fn: Inverse CDF function ``(quantile_levels, x) -> y``.
                Can accept either a single input ``x`` (shape ``(features,)``)
                returning ``(2,)``, or a batch of inputs ``x`` (shape
                ``(batch, features)``) returning ``(batch, 2)``.
                ``quantile_levels`` has shape ``(2,)`` containing
                ``[alpha_low, alpha_high]``.
            x: Test inputs, shape ``(n_test, n_features)``.
            groups: Mondrian group ids of the test points (required when
                calibrated with ``groups``); each point uses its own group's
                threshold (``icdf_fn`` is called once per distinct threshold).

        Returns:
            (lower, upper) tensors of shape ``(n_test, 1)``.  An infinite
            threshold maps to the levels ``[0, 1]`` (the full support).
        """
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError("Call calibrate() first.")

        q_per_sample = self._per_sample_q(
            x.shape[0], groups=groups, device=x.device, dtype=torch.float64
        )
        unique_q = torch.unique(q_per_sample)
        if unique_q.numel() == 1:
            return self._invert_cdf_band(icdf_fn, x, float(unique_q[0]))

        lower = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        upper = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        for q_val in unique_q.tolist():
            idx = (q_per_sample == q_val).nonzero(as_tuple=True)[0]
            lo_g, hi_g = self._invert_cdf_band(icdf_fn, x[idx], float(q_val))
            lower[idx] = lo_g.to(lower.dtype)
            upper[idx] = hi_g.to(upper.dtype)
        return lower, upper

    def _invert_cdf_band(
        self,
        icdf_fn: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        q_val: float,
    ) -> Tuple[Tensor, Tensor]:
        """Invert the CDF at the PIT band ``[(1-q)/2, (1+q)/2]`` for one threshold."""
        # Conformal adjustment: widen the PIT quantile levels
        # q_hat is the quantile of |2*F(y)-1|, so the adjusted band is
        # [(1-q_hat)/2, (1+q_hat)/2], clipped to [0, 1]
        alpha_low = max((1 - q_val) / 2, 0.0)
        alpha_high = min((1 + q_val) / 2, 1.0)
        levels = torch.tensor([alpha_low, alpha_high], device=x.device, dtype=x.dtype)

        n_test = x.shape[0]

        # Try vectorized execution first
        try:
            bounds = icdf_fn(levels, x)
            if bounds.shape == (n_test, 2):
                return bounds[:, 0:1], bounds[:, 1:2]
        except Exception as e:
            logger.debug(f"DistributionalConformal vectorized execution failed: {e}")

        # Try auto-vectorization with vmap (handles user functions written for single samples)
        try:
            # Map over x (dim 0) but keep levels constant (None)
            vmapped_fn = torch.vmap(icdf_fn, in_dims=(None, 0))
            bounds = vmapped_fn(levels, x)
            if bounds.shape == (n_test, 2):
                return bounds[:, 0:1], bounds[:, 1:2]
        except Exception as e:
            logger.debug(
                f"DistributionalConformal vmap execution failed, falling back to loop: {e}"
            )

        lower = torch.empty(n_test, 1, device=x.device, dtype=x.dtype)
        upper = torch.empty(n_test, 1, device=x.device, dtype=x.dtype)

        for i in range(n_test):
            bounds = icdf_fn(levels, x[i])
            lower[i, 0] = bounds[0]
            upper[i, 0] = bounds[1]

        return lower, upper

    # Post-hoc protocol: the score is computed from the distribution's CDF, and the
    # set is its central interval at the calibrated PIT level.

    def _value_shape(self, pred: Prediction) -> torch.Size:
        who = type(self).__name__
        if not isinstance(pred, Distribution):
            raise TypeError(f"{who} takes distributions (it needs their CDF), got a tensor")
        shape = _out.value_shape(pred, who)
        if math.prod(shape[1:]) != 1:
            raise TypeError(
                f"{who} calibrates one scalar target per row, got targets of shape "
                f"{tuple(shape)}; take marginal(dist, j) for one component"
            )
        return shape

    def _pit(self, pred: Prediction, target: Tensor) -> Tensor:
        dist = cast(Distribution, pred)
        _out.continuous(dist, type(self).__name__)
        base = _out.scalar_base(dist)
        ref = _reference_tensor(base)
        with torch.no_grad():
            return _out.rows2d(_cdf(base, target.to(ref.dtype).reshape(base.batch_shape)))

    def _calibrate_on(self, pred: Prediction, target: Tensor, **kwargs: Any) -> None:
        self.calibrate(self._pit(pred, target), _out.rows2d(target), **kwargs)

    def _scores_of(self, pred: Prediction, target: Tensor, x: Optional[Tensor]) -> Tensor:
        return self._compute_scores(self._pit(pred, target), _out.rows2d(target))

    def _bounds_at(self, pred: Prediction, q: Tensor, x: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        dist = cast(Distribution, pred)
        shape = self._value_shape(dist)
        q = q.reshape(-1).to(torch.float64)
        try:  # every threshold at once, on the distribution expanded along them
            wide = dist.expand(torch.Size((q.numel(),)) + dist.batch_shape)
            level = q.reshape(-1, *([1] * len(shape))).expand(q.numel(), *shape)
            lower = _out.quantile_at(wide, ((1 - level) / 2).clamp(0.0, 1.0))
            upper = _out.quantile_at(wide, ((1 + level) / 2).clamp(0.0, 1.0))
        except (NotImplementedError, RuntimeError, TypeError, ValueError):
            lows, highs = [], []
            for qi in q:
                lows.append(_out.quantile_at(dist, ((1 - qi) / 2).clamp(0.0, 1.0).expand(shape)))
                highs.append(_out.quantile_at(dist, ((1 + qi) / 2).clamp(0.0, 1.0).expand(shape)))
            lower, upper = torch.stack(lows), torch.stack(highs)
        return lower.reshape(q.numel(), shape[0], -1), upper.reshape(q.numel(), shape[0], -1)

    def _interval_of(self, pred: Prediction, **kwargs: Any) -> Tuple[Tensor, Tensor]:
        dist = cast(Distribution, pred)
        shape = self._value_shape(dist)
        q = self._per_sample_q(
            shape[0],
            groups=kwargs.get("groups"),
            device=_out.device_of(dist),
            dtype=torch.float64,
            test_weights=kwargs.get("test_weights"),
        )
        lower = _out.quantile_at(dist, ((1 - q) / 2).clamp(0.0, 1.0).reshape(shape))
        upper = _out.quantile_at(dist, ((1 + q) / 2).clamp(0.0, 1.0).reshape(shape))
        return lower, upper

    def _fit_tensor_base(self, pred: Prediction, target: Tensor) -> None:
        pass


# ---------------------------------------------------------------------------
# Regression-as-Classification Conformal (R2CCP)
# ---------------------------------------------------------------------------


class R2CConformal(ConformalPredictor):
    """Conformal prediction via regression-as-classification.

    The model outputs probabilities over bins of the target. The score of a
    target is the probability of its bin plus that of every more probable bin, so
    the set of a row is its most probable bins, taken in order until the
    calibrated mass is reached. This naturally handles **multimodal, skewed, and
    heteroscedastic** targets.

    Predictions are a :class:`~torchregress.distributions.Histogram` with bins
    shared by every row, or bin probabilities ``[n, K]`` with ``bin_edges``. A
    call returns the histogram carrying its set:
    :func:`~torchregress.distributions.contains` tests whether a target's bin is in
    it, and :func:`~torchregress.distributions.interval` returns the span from the
    first to the last bin of the set. Targets outside the bin edges count in the end
    bins for calibration, and are outside every set.

    Args:
        alpha: Miscoverage rate.
        bin_edges: 1-D tensor of bin edges (length n_bins + 1), for bin
            probabilities given as a tensor.

    Example:
        >>> import torch
        >>> from torchregress.conformal import R2CConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400, 1)
        >>> y = (x + 0.5 * torch.randn(400, 1)).squeeze(-1)
        >>> bin_edges = torch.linspace(-4, 4, 41)  # 40 bins
        >>> centers = (bin_edges[1:] + bin_edges[:-1]) / 2
        >>> probs = torch.softmax(-((centers - x) ** 2) / 0.5, dim=-1)  # (n, n_bins)
        >>> cp = R2CConformal(alpha=0.1, bin_edges=bin_edges).fit(probs[:200], y[:200])
        >>> out = cp(probs[200:])  # a Histogram carrying its sets
        >>> lower, upper = interval(out)
        >>> type(out).__name__, lower.shape
        ('Histogram', torch.Size([200]))

    References
    ----------
    .. [1] Cabi, S., et al. (2024). Conformal Prediction via Regression-as-Classification.
       In *ICLR 2024*. https://arxiv.org/abs/2404.08168
    """

    def __init__(
        self,
        alpha: float = 0.1,
        bin_edges: Optional[Tensor] = None,
    ) -> None:
        super().__init__(alpha=alpha)
        self.bin_edges = bin_edges

    def _target_to_bin(self, target: Tensor) -> Tensor:
        """Map continuous targets to bin indices."""
        if self.bin_edges is None:
            raise ValueError("bin_edges must be set before calibration")
        target_flat = target.view(-1)
        # searchsorted returns the bin index
        bins = torch.searchsorted(self.bin_edges[1:], target_flat)
        bins = bins.clamp(max=self.bin_edges.shape[0] - 2)
        return bins

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        # y_pred: (n, n_bins) softmax probabilities
        # target: (n, 1) or (n,) continuous targets
        bin_idx = self._target_to_bin(target)  # (n,)

        # APS-style score: cumulative probability of bins with higher
        # probability than the true bin, plus the true bin's probability.
        # Vectorized: gather true bin probs, then compare all bins.
        true_prob = y_pred.gather(1, bin_idx.unsqueeze(1)).squeeze(1)  # (n,)
        # Mask bins strictly above true bin probability: (n, n_bins)
        above = y_pred > true_prob.unsqueeze(1)
        # Sum probability mass of bins above, plus true bin's own probability
        scores = (y_pred * above.float()).sum(dim=1) + true_prob

        return scores

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Predict intervals from softmax probabilities.

        Returns the bounding box [min(bins_in_set), max(bins_in_set)]
        using bin edge values (the interval spans the full bins).

        Args:
            y_pred: (n_test, n_bins) softmax probabilities.
            groups: Mondrian group ids of the test points (required when
                calibrated with ``groups``); each point uses its own group's
                threshold.
            x: Unused.
            test_weights: Optional per-test-point weights (see
                :meth:`ConformalPredictor.predict_interval`).

        Returns:
            (lower, upper) tensors of shape ``(n_test, 1)``; ``(-inf, +inf)``
            for points whose threshold is ``+inf``.
        """
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError("Call calibrate() first.")
        if self.bin_edges is None:
            raise ValueError("bin_edges must be set.")

        # Per-sample thresholds (one per Mondrian group / test weight).
        threshold = self._per_sample_q(
            y_pred.shape[0],
            groups=groups,
            device=y_pred.device,
            dtype=y_pred.dtype,
            test_weights=test_weights,
        ).unsqueeze(1)

        # Bin EDGES: lower = left edge of the first included bin,
        # upper = right edge of the last included bin (full bin spans).
        left_edges = self.bin_edges[:-1]
        right_edges = self.bin_edges[1:]

        # Vectorized: sort all samples at once, cumsum, then mask
        sorted_probs, sorted_idx = y_pred.sort(dim=-1, descending=True)
        cum_probs = sorted_probs.cumsum(dim=-1)  # (n_test, n_bins)

        # Mask: bins to include (cum_prob < threshold PLUS one more)
        # Shift cumsum right by one (first bin is always included)
        shifted = torch.cat(
            [
                torch.zeros(y_pred.shape[0], 1, device=y_pred.device, dtype=y_pred.dtype),
                cum_probs[:, :-1],
            ],
            dim=1,
        )
        included_mask = shifted < threshold  # (n_test, n_bins)

        # Map sorted indices back to bin indices, then to edges.
        # Use large/small sentinel for excluded bins
        left_sorted = left_edges[sorted_idx]  # (n_test, n_bins)
        right_sorted = right_edges[sorted_idx]  # (n_test, n_bins)
        INF = float("inf")
        # For lower: excluded bins → +inf, take min
        lower = torch.amin(torch.where(included_mask, left_sorted, INF), dim=-1, keepdim=True)
        # For upper: excluded bins → -inf, take max
        upper = torch.amax(torch.where(included_mask, right_sorted, -INF), dim=-1, keepdim=True)

        # Infinite threshold: the prediction set is the whole real line.
        inf_rows = torch.isposinf(threshold)
        lower = torch.where(inf_rows, torch.full_like(lower, -INF), lower)
        upper = torch.where(inf_rows, torch.full_like(upper, INF), upper)

        return lower, upper

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        # R2C uses its own predict_interval implementation
        raise NotImplementedError("Use predict_interval() directly.")

    # Post-hoc protocol: a histogram per row (or its bin probabilities); the call
    # returns the histogram carrying its set of bins.

    def _histogram(self, pred: Prediction) -> Histogram:
        who = type(self).__name__
        if isinstance(pred, Histogram):
            if pred.edges.dim() != 1:
                raise ValueError(
                    f"{who} needs bins shared by every row (edges [K + 1]), got edges of "
                    f"shape {tuple(pred.edges.shape)}"
                )
            if len(pred.batch_shape) != 1:
                raise ValueError(
                    f"{who} needs one histogram per row (batch shape [n]), got "
                    f"{tuple(pred.batch_shape)}"
                )
            return pred
        if isinstance(pred, Distribution):
            raise TypeError(
                f"{who} takes a Histogram, or bin probabilities [n, K] with bin_edges; got "
                f"{type(pred).__name__}"
            )
        probs = torch.as_tensor(pred)
        if self.bin_edges is None:
            raise ValueError(f"{who} needs bin_edges for bin probabilities, or a Histogram")
        k = self.bin_edges.numel() - 1
        if probs.dim() != 2 or probs.shape[1] != k:
            raise ValueError(
                f"{who}: bin probabilities must be [n, {k}] for {k} bins, got {tuple(probs.shape)}"
            )
        return Histogram(self.bin_edges.to(probs.device), probs)

    def _value_shape(self, pred: Prediction) -> torch.Size:
        return torch.Size(self._histogram(pred).batch_shape)

    def _calibrate_on(self, pred: Prediction, target: Tensor, **kwargs: Any) -> None:
        hist = self._histogram(pred)
        self.bin_edges = hist.edges
        self.calibrate(hist.probs, target.reshape(-1, 1), **kwargs)

    def _output(self, pred: Prediction, **kwargs: Any) -> Distribution:
        hist = self._histogram(pred)
        edges = cast(Tensor, self.bin_edges)
        if hist.edges.shape != edges.shape or (
            _values_checked() and not torch.allclose(hist.edges, edges.to(hist.edges))
        ):
            raise ValueError(f"{type(self).__name__} was fitted on other bins")
        threshold = self._thresholds(hist.batch_shape[0], hist.probs, **kwargs)
        base = pred if isinstance(pred, Distribution) else hist
        return _out.with_set(base, _out.BinSet(hist.edges, hist.probs, threshold, self.alpha))

    def _fit_tensor_base(self, pred: Prediction, target: Tensor) -> None:
        pass


# ---------------------------------------------------------------------------
# Multi-Target Conformal Prediction
# ---------------------------------------------------------------------------


class MultiTargetConformal(ConformalPredictor):
    """Per-dimension conformal prediction for multi-output regression.

    Calibrates separate quantile thresholds per output dimension, producing
    tighter intervals than a single global threshold.

    Args:
        alpha: Miscoverage rate.

    Example:
        >>> import torch
        >>> from torchregress.conformal import MultiTargetConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(200, 3)
        >>> cp = MultiTargetConformal(alpha=0.1).fit(y + 0.3 * torch.randn(200, 3), y)
        >>> lower, upper = interval(cp(torch.zeros(5, 3)))
        >>> lower.shape
        torch.Size([5, 3])
    """

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        # Not used directly — calibrate is overridden
        return torch.abs(y_pred - target)

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        """Calibrate per-dimension thresholds."""
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            y_pred = y_pred[mask_1d]
            target = target[mask_1d]

        scores = torch.abs(y_pred - target)
        n = scores.shape[0]
        if n == 0:
            raise ValueError("Calibration set is empty (after masking, if applicable).")
        k = math.ceil((n + 1) * (1.0 - self.alpha))
        if k > n:
            # Too few calibration points for alpha: infinite per-dim threshold.
            self.q_hat = torch.full_like(scores[0], float("inf"))
        else:
            self.q_hat = torch.sort(scores, dim=0).values[k - 1]
        self._is_calibrated = True

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        return y_pred - q, y_pred + q

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return per-dimension calibrated intervals (infinite where ``q_hat`` is ``+inf``)."""
        if test_weights is not None:
            raise ValueError("MultiTargetConformal does not support test_weights.")
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError("Call calibrate() first.")
        if isinstance(self.q_hat, dict):
            raise RuntimeError("MultiTargetConformal expects tensor q_hat, got grouped thresholds.")
        q = self.q_hat.to(y_pred.device)
        return self._build_intervals(y_pred, q)


# ---------------------------------------------------------------------------
# Density-/prevalence-aware Conformal Predictors
# ---------------------------------------------------------------------------


class DensityConformal(ConformalPredictor):
    """Density-adaptive split conformal prediction.

    Calibrates residual scores normalized by the local target density so that
    low-density regions receive wider intervals by default:
    ``s_i = |y_i - y_hat_i| / sqrt(f(y_hat_i))`` and
    ``C(x) = y_hat(x) +/- q_hat * sqrt(f(y_hat(x)))``.

    The density ``f`` is a Gaussian KDE over the calibration targets,
    evaluated at the PREDICTION ``y_hat`` both at calibration and at
    prediction time (the same function of ``y_hat`` in both stages, so the
    normalised test score is exchangeable with the calibration scores up to
    the dependence of the KDE reference on the calibration targets, an
    ``O(1/n)`` effect).  For the exact split-conformal guarantee pass
    ``density`` computed from an independent reference (e.g. training
    targets) to both :meth:`calibrate` and :meth:`predict_interval`.

    Args:
        alpha: Miscoverage rate.
        bandwidth: Gaussian KDE bandwidth for 1-D density estimates.
        min_density: Lower clamp for numerical stability.
        adapt_prediction: If True, estimate density at prediction time from y_pred.

    Example:
        >>> import torch
        >>> from torchregress.conformal import DensityConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(400)
        >>> pred = y + 0.3 * torch.randn(400)
        >>> cp = DensityConformal(alpha=0.1).fit(pred[:200], y[:200])
        >>> lower, upper = interval(cp(pred[200:]))
        >>> lower.shape
        torch.Size([200])
    """

    def __init__(
        self,
        alpha: float = 0.1,
        bandwidth: float = 0.25,
        min_density: float = 1e-4,
        adapt_prediction: bool = True,
    ) -> None:
        if bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        super().__init__(alpha=alpha, normalize_fn=self._density_normalizer)
        self.bandwidth = bandwidth
        self.min_density = min_density
        self.adapt_prediction = adapt_prediction
        self._reference_target_1d: Optional[Tensor] = None
        self._calibration_density_mean: Optional[float] = None

    def _density_normalizer(self, y_pred: Tensor, x: Tensor) -> Tensor:
        return x.clamp(min=self.min_density).sqrt()

    def _kde_density_1d(self, query: Tensor, reference: Tensor) -> Tensor:
        q = query.reshape(-1, 1)
        r = reference.reshape(1, -1)
        # Query blocks bound the (rows, n_ref) kernel matrix (O(n_ref) memory).
        block = max(1, (1 << 24) // max(1, r.shape[1]))
        parts = []
        for i in range(0, q.shape[0], block):
            z = (q[i : i + block] - r) / self.bandwidth
            kernel = torch.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
            parts.append(kernel.mean(dim=1))
        density = (torch.cat(parts) if parts else q.new_empty(0)) / self.bandwidth
        return density.clamp(min=self.min_density)

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        scores = torch.abs(y_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values
        return scores

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if difficulty is not None:
            width = q * difficulty.view(-1, *([1] * (y_pred.dim() - 1)))
        else:
            width = q
        return y_pred - width, y_pred + width

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        density: Optional[Tensor] = None,
    ) -> None:
        """Calibrate density-normalised residual scores.

        Args:
            y_pred: Predictions on the calibration set.
            target: Calibration targets.
            mask: Optional validity mask (applied once, to every per-sample
                input including ``density``).
            groups: Optional Mondrian groups.
            weights: Optional importance weights.
            x: Unused (the density plays the role of the difficulty input).
            density: Optional per-sample density at the predictions, shape
                ``(n_cal,)`` BEFORE masking.  Default: KDE over the (unmasked)
                calibration targets evaluated at ``y_pred``.
        """
        target_1d = _to_1d(target.detach())
        pred_1d = _to_1d(y_pred.detach())
        reference = target_1d
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            reference = target_1d[mask_1d]

        self._reference_target_1d = reference.detach()

        if density is None:
            # Same density function of y_hat as in predict_interval().
            density = self._kde_density_1d(pred_1d, reference)
        if density.shape[0] != target_1d.shape[0]:
            raise ValueError("density must have length equal to calibration batch size")

        valid_density = density if mask is None else density[mask_1d]
        self._calibration_density_mean = float(valid_density.mean().item())
        # ConformalPredictor.calibrate masks y_pred/target/density exactly once.
        super().calibrate(
            y_pred,
            target,
            mask=mask,
            groups=groups,
            weights=weights,
            x=density,
        )

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        density: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Predict density-adaptive intervals ``y_hat +/- q_hat * sqrt(f(y_hat))``.

        Args:
            y_pred: Test predictions.
            groups: Mondrian groups (when calibrated with groups).
            x: Unused.
            density: Optional density at ``y_pred`` (same reference as used
                in :meth:`calibrate`).
            test_weights: Optional per-test-point weights (see
                :meth:`ConformalPredictor.predict_interval`).

        Returns:
            ``(lower, upper)``; infinite where the threshold is ``+inf``.
        """
        if density is None and self.adapt_prediction:
            if self._reference_target_1d is not None:
                pred_1d = _to_1d(y_pred.detach())
                ref = self._reference_target_1d.to(y_pred.device)
                density = self._kde_density_1d(pred_1d, ref)
        if density is None:
            fill = self._calibration_density_mean if self._calibration_density_mean else 1.0
            density = torch.full(
                (y_pred.shape[0],),
                fill_value=float(fill),
                dtype=y_pred.dtype,
                device=y_pred.device,
            )
        return super().predict_interval(y_pred, groups=groups, x=density, test_weights=test_weights)

    @records_fit
    def fit(  # type: ignore[override]
        self,
        pred: Prediction,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        density: Optional[Tensor] = None,
    ) -> Self:
        """Calibrate on held-out rows (see :meth:`ConformalPredictor.fit`).

        ``density`` is the target density at each prediction, ``[n]``; by default a
        Gaussian KDE over the calibration targets.
        """
        return self._fit(pred, y, rows, groups=groups, weights=weights, density=density)

    def __call__(  # type: ignore[override]
        self,
        pred: Prediction,
        *,
        groups: Optional[Tensor] = None,
        density: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Distribution:
        """Calibrated predictive distribution of new rows (see
        :meth:`ConformalPredictor.__call__`); ``density`` as in :meth:`fit`."""
        return self._call(pred, groups=groups, density=density, test_weights=test_weights)


class PrevalenceAdjustedCP(ConformalPredictor):
    """Group-prevalence adjusted split conformal prediction.

    Rare groups receive tighter miscoverage rates (larger intervals), while common
    groups use less conservative thresholds.

    Args:
        alpha: Global miscoverage rate.
        n_bins: Number of target bins when explicit groups are not provided.
        min_group_size: Minimum per-group sample count.

    Without ``groups``, the rows are grouped by bins of the target's range,
    assigned by their predictions (at calibration as at prediction time).

    Example:
        >>> import torch
        >>> from torchregress.conformal import PrevalenceAdjustedCP
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(400)
        >>> pred, groups = y + 0.3 * torch.randn(400), torch.randint(0, 2, (400,))
        >>> cp = PrevalenceAdjustedCP(alpha=0.1).fit(pred[:200], y[:200], groups=groups[:200])
        >>> lower, upper = interval(cp(pred[200:], groups=groups[200:]))
        >>> lower.shape
        torch.Size([200])
    """

    def __init__(
        self,
        alpha: float = 0.1,
        n_bins: int = 5,
        min_group_size: int = 8,
    ) -> None:
        super().__init__(alpha=alpha)
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        self.n_bins = n_bins
        self.min_group_size = min_group_size
        self._bin_edges: Optional[Tensor] = None

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        scores = torch.abs(y_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values
        return scores

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        return y_pred - q, y_pred + q

    def _auto_groups(self, y_pred: Tensor, target: Tensor) -> Tensor:
        """Bins of the target's range, with the rows assigned by their predictions.

        Prediction time can only assign rows by their predictions, so calibration does
        the same: assigning calibration rows by their targets would compare scores of
        differently selected rows and void the group-wise guarantee.
        """
        target_1d = _to_1d(target.detach())
        quantiles = torch.linspace(0.0, 1.0, self.n_bins + 1, device=target.device)
        # Linear-interpolation quantile edges, written out to keep this
        # module free of interpolated-quantile calls in the conformal path.
        sorted_t = torch.sort(target_1d).values
        n_t = sorted_t.numel()
        positions = quantiles * (n_t - 1)
        lo_idx = positions.long().clamp(max=n_t - 1)
        hi_idx = (lo_idx + 1).clamp(max=n_t - 1)
        frac = positions - lo_idx.to(target_1d.dtype)
        edges = sorted_t[lo_idx] * (1.0 - frac) + sorted_t[hi_idx] * frac
        # Ensure strictly increasing edges for bucketize.
        edges = torch.unique(edges, sorted=True)
        if edges.numel() < 3:
            edges = torch.linspace(
                target_1d.min() - 1e-6,
                target_1d.max() + 1e-6,
                self.n_bins + 1,
                device=target.device,
            )
        self._bin_edges = edges
        return torch.bucketize(_to_1d(y_pred.detach()), edges[1:-1])

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        if mask is not None:
            mask_1d = mask.all(dim=-1) if mask.dim() > 1 else mask
            y_pred = y_pred[mask_1d]
            target = target[mask_1d]
            if groups is not None:
                groups = groups[mask_1d]
            if weights is not None:
                weights = weights[mask_1d]

        if groups is None:
            groups = self._auto_groups(y_pred, target)

        scores = self._compute_scores(y_pred, target)
        unique_groups = groups.unique()
        n_total = max(int(scores.shape[0]), 1)
        q_map: Dict[Any, Tensor] = {}

        for g in unique_groups.tolist():
            g_mask = groups == g
            g_scores = scores[g_mask]
            if g_scores.numel() == 0:
                continue
            if g_scores.numel() < self.min_group_size:
                q_level = 1.0 - self.alpha
            else:
                prevalence = g_scores.numel() / n_total
                alpha_g = max(self.alpha * math.sqrt(prevalence), 1e-3)
                q_level = 1.0 - alpha_g
            g_weights = weights[g_mask] if weights is not None else None
            q_map[g] = _weighted_quantile(g_scores, q_level, g_weights)

        if not q_map:
            raise ValueError("No groups available for prevalence-adjusted calibration")

        self.q_hat = q_map
        self._groups_list = list(q_map.keys())
        self._is_calibrated = True

    def predict_interval(
        self,
        y_pred: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if test_weights is not None:
            raise ValueError("PrevalenceAdjustedCP does not support test_weights.")
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError("Predictor must be calibrated before making predictions.")
        if not isinstance(self.q_hat, dict):
            raise RuntimeError("PrevalenceAdjustedCP expects groupwise q_hat values.")
        # Typed local binding: ty cannot narrow ``self.q_hat`` through the
        # Tensor|dict union, so help it with an explicit cast.
        q_map = cast(Dict[Any, Tensor], self.q_hat)
        if groups is None:
            if self._bin_edges is None:
                raise ValueError("groups must be provided when no calibration bin edges exist")
            pred_1d = _to_1d(y_pred.detach())
            edges = self._bin_edges.to(y_pred.device)
            groups = torch.bucketize(pred_1d, edges[1:-1])

        # each row the threshold of its group, the largest one for groups not seen at fit
        values = torch.stack(
            [v.to(device=y_pred.device, dtype=y_pred.dtype) for v in q_map.values()]
        )
        match = groups.reshape(-1, 1) == torch.as_tensor(list(q_map), device=groups.device)
        # index, not a masked sum: a small group's threshold can be inf, and 0 * inf
        # would turn every other row's threshold into nan
        q_per_sample = torch.where(
            match.any(1), values[match.to(torch.int64).argmax(1)], values.max()
        )
        q = q_per_sample.view(-1, *([1] * (y_pred.dim() - 1)))
        return self._build_intervals(y_pred, q)


class MonteCarloConformal(ConformalPredictor):
    """Conformal prediction from Monte-Carlo predictive samples.

    Uses the mean (or median) as the point predictor and the standard deviation
    as the difficulty normalizer: of Monte Carlo draws ``[S, n, ...]`` (draw axis
    first), or of any distribution.

    Example:
        >>> import torch
        >>> from torchregress.conformal import MonteCarloConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(400)
        >>> draws = y + 0.3 * torch.randn(30, 400)  # [S, n], e.g. MC dropout
        >>> cp = MonteCarloConformal(alpha=0.1).fit(draws[:, :200], y[:200])
        >>> calibrated = cp(draws[:, 200:])  # the draws, rescaled about each row
        >>> type(calibrated).__name__, interval(calibrated)[0].shape
        ('Empirical', torch.Size([200]))

    References
    ----------
    .. [1] Gibbs, I., Cherian, J. J., & Candès, E. J. (2025). Conformal prediction
       with conditional guarantees. In *JRSSB 2025*. https://arxiv.org/abs/2305.12616
    """

    _cross_fits = True

    def __init__(
        self,
        alpha: float = 0.1,
        center: str = "mean",
        min_uncertainty: float = 1e-6,
    ) -> None:
        self.center = center.lower()
        if self.center not in {"mean", "median"}:
            raise ValueError("center must be 'mean' or 'median'")
        self.min_uncertainty = min_uncertainty
        super().__init__(alpha=alpha, normalize_fn=self._uncertainty_normalizer)

    def _uncertainty_normalizer(self, y_pred: Tensor, x: Tensor) -> Tensor:
        return x.clamp(min=self.min_uncertainty)

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        scores = torch.abs(y_pred - target)
        if scores.dim() > 1:
            scores = scores.max(dim=-1).values
        return scores

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if difficulty is not None:
            width = q * difficulty.view(-1, *([1] * (y_pred.dim() - 1)))
        else:
            width = q
        return y_pred - width, y_pred + width

    def _extract_center_and_uncertainty(self, mc_samples: Tensor) -> Tuple[Tensor, Tensor]:
        if mc_samples.dim() < 2:
            raise ValueError("mc_samples must have shape [n_samples, batch, ...]")
        if self.center == "median":
            center = _median(mc_samples, dim=0)
        else:
            center = mc_samples.mean(dim=0)
        uncertainty = mc_samples.std(dim=0, unbiased=False).clamp(min=self.min_uncertainty)
        return center, uncertainty

    # ty: ignore[invalid-method-override]  # subclass-specific first-parameter name; positional API stays compatible
    def calibrate(
        self,
        mc_samples: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        center, uncertainty = self._extract_center_and_uncertainty(mc_samples)
        super().calibrate(
            center,
            target,
            mask=mask,
            groups=groups,
            weights=weights,
            x=uncertainty,
        )

    # ty: ignore[invalid-method-override]  # subclass-specific first-parameter name; positional API stays compatible
    def predict_interval(
        self,
        mc_samples: Tensor,
        *,
        groups: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        center, uncertainty = self._extract_center_and_uncertainty(mc_samples)
        return super().predict_interval(
            center, groups=groups, x=uncertainty, test_weights=test_weights
        )

    @records_fit
    def fit(  # type: ignore[override]
        self,
        pred: Prediction,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        cv: Union[int, Tensor, None] = None,
    ) -> Self:
        """Calibrate on held-out rows (see :meth:`ConformalPredictor.fit`, also for
        ``cv``).

        ``pred`` is a distribution (its mean or median, and its standard deviation),
        or draws ``[S, n, ...]`` with the draw axis first. Its scores
        ``|y - mean| / sd`` read the spread of the distribution itself, so with
        ``cv`` a recalibrated spread (a variance temperature, say) fitted on the same
        rows is cross-fitted too.
        """
        return self._fit(pred, y, rows, cv=cv, groups=groups, weights=weights)

    def __call__(  # type: ignore[override]
        self,
        pred: Prediction,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Distribution:
        """Calibrated predictive distribution of new rows (see
        :meth:`ConformalPredictor.__call__`); draws give an
        :class:`~torchregress.distributions.Empirical` distribution."""
        return self._call(pred, groups=groups, test_weights=test_weights)

    def _value_shape(self, pred: Prediction) -> torch.Size:
        if isinstance(pred, Distribution):
            return super()._value_shape(pred)
        draws = torch.as_tensor(pred)
        if draws.dim() < 2:
            raise ValueError(
                "MonteCarloConformal takes a distribution, or draws [S, n, ...] with the "
                f"draw axis first; got shape {tuple(draws.shape)}"
            )
        return torch.Size(draws.shape[1:])

    def _keyed(self, pred: Prediction) -> Prediction:
        return pred if isinstance(pred, Distribution) else Empirical(torch.as_tensor(pred))

    def _moments(self, pred: Prediction) -> Tuple[Tensor, Tensor]:
        if isinstance(pred, Distribution):
            who = type(self).__name__
            if self.center == "median":
                shape = self._value_shape(pred)
                level = torch.full(shape, 0.5, device=_out.device_of(pred))
                center = _out.quantile_at(pred, level)
            else:
                center = _out.center(pred, who)
            uncertainty = _out.spread(pred, who).clamp(min=self.min_uncertainty)
        else:
            center, uncertainty = self._extract_center_and_uncertainty(torch.as_tensor(pred))
        return _out.rows2d(center), _out.rows2d(uncertainty)

    def _calibrate_on(self, pred: Prediction, target: Tensor, **kwargs: Any) -> None:
        center, uncertainty = self._moments(pred)
        ConformalPredictor.calibrate(self, center, _out.rows2d(target), x=uncertainty, **kwargs)

    def _scores_of(self, pred: Prediction, target: Tensor, x: Optional[Tensor]) -> Tensor:
        center, uncertainty = self._moments(pred)
        scores = self._compute_scores(center, _out.rows2d(target))
        difficulty = _row_difficulty(
            self._uncertainty_normalizer(center, uncertainty), scores.shape[0]
        )
        return scores / difficulty.clamp(min=1e-8)

    def _bounds_at(self, pred: Prediction, q: Tensor, x: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        center, uncertainty = self._moments(pred)
        difficulty = _row_difficulty(
            self._uncertainty_normalizer(center, uncertainty), center.shape[0]
        )
        return self._each_threshold(center, q, difficulty.clamp(min=1e-8))

    def _interval_of(self, pred: Prediction, **kwargs: Any) -> Tuple[Tensor, Tensor]:
        center, uncertainty = self._moments(pred)
        return ConformalPredictor.predict_interval(self, center, x=uncertainty, **kwargs)

    def _fit_tensor_base(self, pred: Prediction, target: Tensor) -> None:
        pass

    def _tensor_base(self, pred: Tensor) -> Distribution:
        return Empirical(torch.as_tensor(pred))


# ---------------------------------------------------------------------------
# Loss wrappers
# ---------------------------------------------------------------------------


class SLSConformal(LevelSetConformalPredictor):
    """Super-Level-Set (SLS) Conformal Predictor.

    SLS conformalizes a learned frontier, not a predictive distribution, so it is
    fitted on the features of held-out rows, ``fit(x, y)``, and a call on features,
    ``cp(x)``, returns their regions: an :class:`~torchregress.joint.SLSRegion`
    (membership, volumes, uniform draws, bounding boxes).

    Uses the ratio of the learned frontier function G(X, Y) to the predicted
    conditional quantile q_tau(X) as the nonconformity score:
    S = G(X, Y) / q_tau(X)

    The prediction set is the level set:
    {y : G(X, y) <= r * q_tau(X)}
    where r is the calibrated threshold ensuring (1 - alpha) marginal coverage.

    Args:
        sls_loss: An instance of `SLSLoss` containing the trained frontier and quantile networks.
        alpha: Miscoverage rate.
        grid_size: Number of grid points for constructing level-set intervals at prediction time.

    Example:
        >>> import torch
        >>> from torchregress.conformal import SLSConformal
        >>> from torchregress.losses import SLSLoss
        >>> _ = torch.manual_seed(0)
        >>> sls = SLSLoss(d=2, context_dim=8, hidden_dim=16)  # train it with your network first
        >>> context_cal, y_cal = torch.randn(200, 8), torch.randn(200, 2)
        >>> cp = SLSConformal(sls, alpha=0.1).fit(context_cal, y_cal)  # held-out rows
        >>> region = cp(torch.randn(5, 8))  # the regions of 5 new rows
        >>> region.contains(torch.randn(5, 2)).shape  # is each y in its set?
        torch.Size([5])

    References
    .. [1] Braun, Jordan, Bach (2026). Super-Level-Set Conformal Prediction.
       arXiv:2605.06210
    """

    def __init__(
        self,
        sls_loss: Any,
        alpha: float = 0.1,
        grid_size: int = 500,
    ) -> None:
        super().__init__(alpha=alpha)
        self.sls_loss = sls_loss
        self.grid_size = grid_size

    def _eval_frontier(self, target: Tensor, context: Tensor) -> Tuple[Tensor, Tensor]:
        """Side-effect-free inference-state frontier (learned mixture weights)."""
        evaluate = getattr(self.sls_loss, "evaluate_frontier", None)
        if callable(evaluate):
            return cast(Tuple[Tensor, Tensor], evaluate(target, context))
        return cast(Tuple[Tensor, Tensor], self.sls_loss.frontier(target, context))

    def _compute_scores(self, y_pred: Tensor, target: Tensor) -> Tensor:
        # Here, y_pred is the context/features X, and target is Y
        with torch.no_grad():
            G, _ = self._eval_frontier(target, y_pred)
            quantiles = self.sls_loss.quantile_net(y_pred)
            q_tau = quantiles[..., 1]  # target quantile is at index 1
        scores = G / q_tau.clamp(min=1e-8)
        return scores.view(-1)

    def calibrate(
        self,
        y_pred: Tensor,
        target: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> None:
        """Calibrate the conformal correction factor r.

        Args:
            y_pred: Features X for the calibration set.
            target: True target values Y for the calibration set.
            mask: Optional mask.
            groups: Optional Mondrian groups.
            weights: Optional importance weights.
            x: Unused (y_pred serves as the features X).
        """
        super().calibrate(y_pred, target, mask=mask, groups=groups, weights=weights)

    def _build_intervals(
        self,
        y_pred: Tensor,
        q: Tensor,
        difficulty: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError(
            "SLS prediction regions require evaluating a frontier function on a grid. "
            "Use predict_interval_from_grid() instead."
        )

    def fit(  # type: ignore[override]
        self,
        x: Tensor,
        y: Tensor,
        *,
        rows: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Self:
        """Calibrate the factor ``r`` on held-out rows.

        Args:
            x: Features of the rows, ``[n, context_dim]``.
            y: Their targets, ``[n, d]``.
            rows: Optional integer ids of the rows.
            groups: Optional ``[n]`` Mondrian group ids.
            weights: Optional ``[n]`` importance weights.

        Raises:
            ValueError: when the rows are too few for ``alpha``.
        """
        who = type(self).__name__
        context = torch.as_tensor(x)
        target = torch.as_tensor(y)
        d = int(self.sls_loss.d)
        if context.dim() != 2 or target.shape != (context.shape[0], d):
            raise ValueError(
                f"{who} needs features [n, context_dim] and targets [n, {d}], got "
                f"{tuple(context.shape)} and {tuple(target.shape)}"
            )
        keys, ids = row_keys(context, target, rows)
        check_fresh(context, keys, ids, who, cross_fits=False)
        self.calibrate(context, target, groups=groups, weights=weights)
        _out.require_finite(self.q_hat, self.alpha, context.shape[0], who, weights is not None)
        self._rows = (keys, ids)
        self._n_cal = int(context.shape[0])
        return self

    def __call__(  # type: ignore[override]
        self,
        x: Tensor,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Any:
        """The calibrated regions of new rows, an :class:`~torchregress.joint.SLSRegion`.

        Args:
            x: Features of the rows, ``[m, context_dim]``.
            groups: ``[m]`` group ids, required after a Mondrian calibration.
            test_weights: Optional ``[m]`` weights of the new rows.
        """
        from torchregress.joint.adapters import SLSRegion

        who = type(self).__name__
        if not self._is_calibrated:
            raise RuntimeError(f"{who} must be fitted before use: call fit(x, y) first")
        region = SLSRegion(self, torch.as_tensor(x), groups=groups, test_weights=test_weights)
        _out.require_bounded(region.threshold, self.alpha, who)
        return region

    def _frontier_level(
        self,
        x: Tensor,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tensor:
        """Calibrated frontier level ``r(x) q_tau(x)`` of each test point, ``[n]``.

        ``+inf`` where the calibrated factor ``r`` is ``+inf``.
        """
        if not self._is_calibrated or self.q_hat is None:
            raise RuntimeError("Call calibrate() first.")
        r = self._per_sample_q(
            x.shape[0], groups=groups, device=x.device, dtype=x.dtype, test_weights=test_weights
        )
        with torch.no_grad():
            q_tau = self.sls_loss.quantile_net(x)[..., 1].reshape(-1)
        # inf * q_tau stays +inf for q_tau > 0 (clamped like the scores).
        return r * q_tau.clamp(min=1e-8)

    def _frontier_values(self, x: Tensor, y: Tensor) -> Tensor:
        """Frontier ``G(x_i, y)``: ``y [n, d] -> [n]``, ``y [*S, n, d] -> [*S, n]``."""
        with torch.no_grad():
            if y.dim() == 2:
                return self._eval_frontier(y, x)[0].reshape(-1)
            n, d = y.shape[-2:]
            flat = y.reshape(-1, n, d)  # candidate-major, so the contexts are tiled
            s = flat.shape[0]
            context = x.unsqueeze(0).expand(s, n, x.shape[-1]).reshape(s * n, x.shape[-1])
            values = self._eval_frontier(flat.reshape(s * n, d), context)[0]
            return values.reshape(y.shape[:-1])

    def contains(
        self,
        x: Tensor,
        y: Tensor,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> Tensor:
        """Membership ``G(x, y) <= r(x) q_tau(x)``: ``y [n, d] -> [n]``, ``[*S, n, d] -> [*S, n]``.

        The set that :meth:`predict_interval_from_grid` bounds.  For volumes,
        uniform draws, bounding boxes and corner plots wrap it as a
        :class:`~torchregress.joint.SLSRegion` (``torchregress.joint.as_joint(self, x)``).

        Args:
            x: Test features ``[n, context_dim]``.
            y: Candidate targets ``[n, d]`` or ``[*S, n, d]`` (candidates first).
            groups: Mondrian group ids (required when calibrated with ``groups``).
            test_weights: Optional ``[n]`` test-point weights (per-point weighted
                thresholds, as in :meth:`predict_interval`).
        """
        level = self._frontier_level(x, groups=groups, test_weights=test_weights)
        return self._frontier_values(x, y) <= level

    def predict_interval_from_grid(
        self,
        x: Tensor,
        y_min: float,
        y_max: float,
        *,
        groups: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Build prediction intervals from SLS level sets.

        Evaluates the frontier function on a grid and returns the tightest [lower, upper]
        bounding box of the level set {y : G(x, y) <= r * q_tau(x)}.

        Args:
            x: Test inputs/features, shape (n_test, context_dim).
            y_min: Lower bound of the evaluation grid.
            y_max: Upper bound of the evaluation grid.
            groups: Mondrian group ids of the test points (required when
                calibrated with ``groups``); each point uses its own group's
                threshold.

        Returns:
            (lower, upper) tensors of shape (n_test, 1); ``(-inf, +inf)`` for
            points whose calibrated factor ``r`` is ``+inf``.
        """
        threshold = self._frontier_level(x, groups=groups)

        with torch.no_grad():

            def eval_fn(y_grid: Tensor, x_batch: Tensor) -> Tensor:
                # Explicitly reshape to matching batch dims for the frontier
                # function (preserves the contract from the original
                # implementation).
                n_test_b = x_batch.shape[0]
                x_exp = x_batch.unsqueeze(1).expand(-1, self.grid_size, -1)
                x_exp = x_exp.reshape(-1, x_batch.shape[-1])
                y_exp = y_grid.unsqueeze(0).expand(n_test_b, -1).reshape(-1, self.sls_loss.d)
                G_flat, _ = self._eval_frontier(y_exp, x_exp)
                return G_flat.reshape(n_test_b, self.grid_size)

            return self._grid_search_level_set(eval_fn, x, threshold, y_min, y_max, self.grid_size)


class ConformalizedDensity:
    """Split-conformal level sets for any conditional log-density.

    This is the built-in conformal calibration for normalizing flows and other
    density estimators: calibrate the nonconformity score
    ``s_i = -log p(y_i | x_i)`` on a held-out split, then report the level set
    ``{y : -log p(y | x) <= q_hat}``.  The finite-sample marginal guarantee is
    the standard split-conformal one.

    For scalar targets :meth:`predict_interval` uses :class:`CTI`'s grid level
    search and returns the tightest enclosing interval.  For multi-target
    targets the threshold and :meth:`contains` are exact level-set membership;
    a scalar interval is intentionally not manufactured.  For multi-target
    predictives with missing targets, nuisance targets, HPD or latent scores,
    see :class:`~torchregress.joint.JointConformal` with
    :class:`~torchregress.joint.DensityScore` (same score).

    The density callable is evaluated in row chunks of at most ``chunk_size``
    ``(context, y)`` pairs (calibration, :meth:`contains`, and
    ``chunk_size // grid_size`` contexts per call in :meth:`predict_interval`),
    so peak memory does not grow with the split size.  Scores are per row, so
    the result does not depend on ``chunk_size`` as long as the callable is
    row-wise (row ``i`` of its output depends only on row ``i`` of its inputs).

    Args:
        alpha: Miscoverage rate.
        grid_size: Number of grid points for scalar interval construction.
        chunk_size: Maximum number of ``(context, y)`` rows passed to the
            density callable in one call (default ``131072``).  Lower it if a
            single call does not fit in (GPU) memory.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import ConformalizedDensity
        >>> _ = torch.manual_seed(0)
        >>> context = torch.randn(200, 1)
        >>> y = context + 0.5 * torch.randn(200, 1)
        >>> def score(c, t):  # -log p(t | c); a flow's -log_prob works the same way
        ...     return -Normal(c, 0.5).log_prob(t)
        >>> cp = ConformalizedDensity(alpha=0.1)
        >>> cp.calibrate(score, context, y)
        >>> lower, upper = cp.predict_interval(score, context[:5], -5.0, 5.0)
        >>> lower.shape
        torch.Size([5, 1])
    """

    def __init__(
        self, alpha: float = 0.1, grid_size: int = 500, *, chunk_size: int = 131_072
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")
        self.alpha = float(alpha)
        self.cti = CTI(alpha=alpha, grid_size=int(grid_size))
        self.chunk_size = int(chunk_size)
        self._is_calibrated = False

    @property
    def threshold(self) -> Optional[Tensor]:
        """Calibrated negative-log-density threshold (``None`` before calibration)."""
        return self.cti.q_hat if isinstance(self.cti.q_hat, Tensor) else None

    def _rowwise(
        self, fn: Callable[[Tensor, Tensor], Tensor], context: Tensor, target: Tensor
    ) -> Tensor:
        """Evaluate ``fn(context, target)`` in row chunks, detached and flattened."""
        n = context.shape[0]
        step = self.chunk_size
        if n <= step:
            return fn(context, target).detach().reshape(-1)
        if target.shape[0] != n:
            raise ValueError(
                f"context and target must have the same number of rows, got {n} and "
                f"{target.shape[0]}"
            )
        return torch.cat(
            [
                fn(context[i : i + step], target[i : i + step]).detach().reshape(-1)
                for i in range(0, n, step)
            ]
        )

    def calibrate(
        self,
        negative_log_density: Callable[[Tensor, Tensor], Tensor],
        context: Tensor,
        target: Tensor,
        *,
        groups: Optional[Tensor] = None,
    ) -> None:
        """Calibrate from a callable returning ``-log p(y | context)``.

        Pass ``groups`` for Mondrian (group-conditional) thresholds; use the
        same group ids at prediction time.
        """
        log_density = -self._rowwise(negative_log_density, context, target)
        if not torch.isfinite(log_density).all():
            raise ValueError("negative log-density must be finite on the calibration split")
        # CTI computes the nonconformity score itself as -log_density.
        self.cti.calibrate(
            log_density,
            target.reshape(target.shape[0], -1),
            groups=groups,
        )
        self._is_calibrated = True

    def calibrate_log_prob(
        self,
        log_prob: Callable[[Tensor, Tensor], Tensor],
        context: Tensor,
        target: Tensor,
        *,
        groups: Optional[Tensor] = None,
    ) -> None:
        """Convenience alias taking ``log p`` instead of negative log-density."""
        log_density = self._rowwise(log_prob, context, target)
        if not torch.isfinite(log_density).all():
            raise ValueError("log-density must be finite on the calibration split")
        self.cti.calibrate(
            log_density,
            target.reshape(target.shape[0], -1),
            groups=groups,
        )
        self._is_calibrated = True

    def contains(
        self,
        negative_log_density: Callable[[Tensor, Tensor], Tensor],
        context: Tensor,
        target: Tensor,
        *,
        groups: Optional[Tensor] = None,
    ) -> Tensor:
        """Boolean level-set membership for each row (works for multi-target)."""
        if not self._is_calibrated:
            raise RuntimeError("Call calibrate() first.")
        score = self._rowwise(negative_log_density, context, target)
        q = self.cti._per_sample_q(
            score.numel(), groups=groups, device=score.device, dtype=score.dtype
        )
        return score <= q

    def predict_interval(
        self,
        negative_log_density: Callable[[Tensor, Tensor], Tensor],
        context: Tensor,
        y_min: float,
        y_max: float,
        *,
        groups: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Scalar level-set intervals; raises for multi-target contexts.

        Each context is evaluated on the same ``grid_size`` grid over
        ``[y_min, y_max]``; contexts are batched, ``chunk_size // grid_size``
        (at least one) per density call.
        """
        if not self._is_calibrated:
            raise RuntimeError("Call calibrate() first.")
        if context.dim() != 2:
            raise ValueError("context must be [N, C]")
        n = context.shape[0]
        grid_size = int(self.cti.grid_size)
        if n == 0:
            empty = context.new_empty((0, 1))
            return empty, empty.clone()
        q = self.cti._per_sample_q(n, groups=groups, device=context.device, dtype=context.dtype)
        rows = max(1, self.chunk_size // grid_size)

        def eval_fn(y_grid: Tensor, ctx: Tensor) -> Tensor:
            b = ctx.shape[0]
            c = ctx.unsqueeze(1).expand(b, grid_size, ctx.shape[1]).reshape(b * grid_size, -1)
            y = y_grid.reshape(1, grid_size).expand(b, grid_size).reshape(-1, 1)
            return negative_log_density(c, y).reshape(b, grid_size)

        lower, upper = [], []
        for start in range(0, n, rows):
            lo, hi = LevelSetConformalPredictor._grid_search_level_set(
                eval_fn,
                context[start : start + rows],
                q[start : start + rows],
                y_min,
                y_max,
                grid_size,
            )
            lower.append(lo)
            upper.append(hi)
        return torch.cat(lower), torch.cat(upper)


class ContrastiveFlowConformal(ConformalizedDensity):
    """Conformal level sets around a :class:`ContrastiveFlowLoss` positive flow.

    ``ContrastiveFlowLoss`` exposes the positive-context conditional density
    through :meth:`log_prob`; its contrastive objective changes the training
    signal, not the split-conformal coverage guarantee.  For a likelihood-ratio
    regime (``temperature=1``, ``margin=0``) this is the flow density; outside
    that regime the level set is still a valid conformal score but should not be
    read as a calibrated likelihood ratio.

    Args:
        flow_loss: A fitted :class:`~torchregress.losses.ContrastiveFlowLoss`
            (or any object with ``log_prob(context, target)``).
        alpha: Miscoverage rate.
        grid_size: Grid size for scalar interval inversion.
        chunk_size: Maximum number of ``(context, y)`` rows per ``log_prob``
            call; see :class:`ConformalizedDensity`.

    Examples:
        >>> import torch
        >>> from torchregress.conformal import ContrastiveFlowConformal
        >>> class GaussianFlow:  # anything with log_prob(context, target)
        ...     def log_prob(self, context, target):
        ...         return torch.distributions.Normal(context, 1.0).log_prob(target).sum(-1)
        ...
        >>> _ = torch.manual_seed(0)
        >>> ctx = torch.randn(300, 1)
        >>> y = ctx + torch.randn(300, 1)
        >>> cp = ContrastiveFlowConformal(GaussianFlow(), alpha=0.1, grid_size=200)
        >>> cp.calibrate(ctx, y)
        >>> lo, hi = cp.predict_interval(torch.zeros(2, 1), y_min=-6.0, y_max=6.0)
        >>> (hi - lo).round(decimals=1)
        tensor([[3.4000],
                [3.4000]])
    """

    def __init__(
        self,
        flow_loss: Any,
        alpha: float = 0.1,
        grid_size: int = 500,
        *,
        chunk_size: int = 131_072,
    ) -> None:
        super().__init__(alpha=alpha, grid_size=grid_size, chunk_size=chunk_size)
        self.flow_loss = flow_loss

    def calibrate(  # type: ignore[override]
        self, context: Tensor, target: Tensor, *, groups: Optional[Tensor] = None
    ) -> None:
        """Calibrate on held-out contexts/targets using the positive flow density."""
        super().calibrate_log_prob(self.flow_loss.log_prob, context, target, groups=groups)

    def predict_interval(  # type: ignore[override]
        self,
        context: Tensor,
        y_min: float,
        y_max: float,
        *,
        groups: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Scalar intervals from the conformal flow level set."""
        return super().predict_interval(
            lambda c, y: -self.flow_loss.log_prob(c, y), context, y_min, y_max, groups=groups
        )

    def contains(  # type: ignore[override]
        self, context: Tensor, target: Tensor, *, groups: Optional[Tensor] = None
    ) -> Tensor:
        """Level-set membership for scalar or multi-target flows."""
        return super().contains(
            lambda c, y: -self.flow_loss.log_prob(c, y), context, target, groups=groups
        )
