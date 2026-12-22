r"""Joint conformal regions of any predictive distribution over several targets.

A :class:`ConformalScore` says how atypical a target vector is under a prediction,
:class:`JointConformal` calibrates it, and a :class:`JointRegion` is the set of targets below
the calibrated threshold. :class:`CrossConformalRegion` does the same with the fold models of a
cross-validation, built by :meth:`JointRegressor.region
<torchregress.joint.JointRegressor.region>` with ``cv``.

Monte Carlo scores (:class:`HPDScore`, :class:`SampleBallScore`) are valid only when
calibration and test scores are computed the same way: each :class:`JointRegion` draws its own
reference set once, with the ``n_samples`` stored on the score, so its membership test is
deterministic.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Optional, Union

import numpy as np
import torch
from scipy.special import gammaln
from scipy.stats import chi2
from torch import Tensor
from torch.distributions import Distribution
from torch.types import _size

from .._rows import check_fresh, mark, not_fitted, records_fit, row_keys
from ..conformal import _outputs as _out
from ..conformal._thresholds import Calibration, rank
from ..distributions.masking import masked_quadratic
from ..utils.numerics import safe_cholesky
from ..utils.validation import alpha_levels, to_tensor
from ._common import flat_draws, sample_shape_of
from .predictive import GaussianJoint, JointPredictive, as_joint

__all__ = [
    "ConformalScore",
    "CrossConformalRegion",
    "DensityScore",
    "HPDScore",
    "JointConformal",
    "JointRegion",
    "LatentScore",
    "MahalanobisScore",
    "MaxResidualScore",
    "SampleBallScore",
]

_State = dict[str, Tensor]
# Latent scales of the defensive importance-sampling proposal for volumes.
_IS_LATENT_SCALES = (1.0, 2.0, 4.0)
# Elements per chunk for O(n * S * K) intermediate tensors.
_CHUNK_ELEMS = 1 << 22


# ═══════════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _nan_as_inf(scores: Tensor) -> Tensor:
    """``NaN`` scores become ``+inf`` (other values, ``+inf`` included, are kept)."""
    return torch.where(torch.isnan(scores), torch.full_like(scores, math.inf), scores)


#: Below this survival probability the masked Mahalanobis score switches from
#: ``-log Q(a, x)`` to the large-``x`` expansion of the upper incomplete gamma.
_SF_SWITCH = 1e-280


def _chi2_tail_terms(a: Any, x: Any) -> Any:
    """``1 + (a-1)/x + (a-1)(a-2)/x^2 + (a-1)(a-2)(a-3)/x^3`` (works on tensors and arrays)."""
    t1 = (a - 1.0) / x
    t2 = t1 * (a - 2.0) / x
    return 1.0 + t1 + t2 + t2 * (a - 3.0) / x


def _chi2_neg_log_sf(quad: Tensor, dof: Tensor) -> Tensor:
    r"""``-log P(chi2_dof > quad)``, accurate far into the tail.

    Computed in double precision (on the host for MPS, which has none) as
    :math:`-\log Q(k/2, q/2)`; where :math:`Q` drops below ``1e-280`` the
    expansion :math:`\Gamma(a, x) \approx x^{a-1} e^{-x}\,(1 + (a-1)/x + \dots)`
    takes over, so the value keeps growing with ``quad`` instead of overflowing.
    """
    host = quad.device.type == "mps"
    q = (quad.cpu() if host else quad).to(torch.float64).clamp(min=0.0)
    a = 0.5 * (dof.cpu() if host else dof).to(q).clamp(min=1.0)
    x = 0.5 * q
    sf = torch.special.gammaincc(a, x)
    cdf = torch.special.gammainc(a, x)
    # -log1p(-F) keeps typical rows apart where 1 - F rounds to 1 (small F, large k).
    direct = torch.where(cdf < 0.5, -torch.log1p(-cdf), -torch.log(sf))
    xs = x.clamp(min=1.0)
    series = _chi2_tail_terms(a, xs).clamp(min=1e-300)
    asymptotic = x - (a - 1.0) * torch.log(xs) + torch.lgamma(a) - torch.log(series)
    out = torch.where(sf > _SF_SWITCH, direct, asymptotic)
    return out.to(device=quad.device, dtype=quad.dtype)


def _chi2_isf_from_neg_log(t: np.ndarray, dof: int) -> np.ndarray:
    """Inverse of :func:`_chi2_neg_log_sf` in ``quad`` for ``dof`` degrees of freedom."""
    t = np.asarray(t, dtype=np.float64)
    out = np.where(np.isinf(t), np.inf, 0.0)
    finite = np.isfinite(t)
    with np.errstate(under="ignore"):
        p = np.exp(-np.where(finite, t, 0.0))
    direct = finite & (p > _SF_SWITCH)
    low = direct & (p > 0.5)  # small t: F = -expm1(-t) keeps its digits
    out[low] = chi2.ppf(-np.expm1(-t[low]), dof)
    high = direct & ~low
    out[high] = chi2.isf(p[high], dof)
    tail = finite & ~direct
    if tail.any():
        a, target = 0.5 * dof, t[tail]
        x = target + max(a - 1.0, 0.0) * np.log(target)  # start near the solution
        for _ in range(60):
            f = x - (a - 1.0) * np.log(x) + gammaln(a) - np.log(_chi2_tail_terms(a, x)) - target
            x = np.maximum(x - f / (1.0 - (a - 1.0) / x), 0.5 * x)
        out[tail] = 2.0 * x
    return out


def _like_input(out: Tensor, y: Tensor) -> Tensor:
    """Scores ``[n, S]`` of the flattened candidates of ``y`` back to ``y.shape[:-1]``."""
    return out.T.reshape(y.shape[:-1])


# ═══════════════════════════════════════════════════════════════════════════════
# scores
# ═══════════════════════════════════════════════════════════════════════════════


class ConformalScore(ABC):
    """Conformity score :math:`s(x, y)`: small means typical under the predictive.

    Subclasses implement :meth:`_evaluate`, and :meth:`_prepare` when the score
    needs per-row reference quantities (draws, moments).  A
    :class:`JointRegion` prepares them once and keeps them, so its membership
    test is a fixed function of ``y``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import ConformalScore
        >>> class L1Score(ConformalScore):  # custom score: L1 distance to the centre
        ...     name = "l1"
        ...     def _evaluate(self, predictive, y, mask, state):
        ...         return (y - predictive.center).abs().sum(-1)  # y: [n, d] or [*S, n, d]
        ...
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> L1Score().score(dist, torch.tensor([[1.0, -2.0], [0.5, 0.5]]))
        tensor([3., 1.])
    """

    name: str = "score"
    #: The score accepts a missing-target mask (``True`` = observed).
    supports_mask: bool = False
    #: With a mask, rows with different observed targets are scored on one scale, so a
    #: threshold calibrated on rows with missing targets also applies to a complete row.
    mask_comparable: bool = False

    def check(self, predictive: JointPredictive) -> None:
        """Raise a clear error if the predictive lacks a needed capability."""

    def check_mask(self, predictive: JointPredictive) -> None:
        """Raise if the score cannot handle missing targets for this predictive."""
        if not self.supports_mask:
            raise ValueError(f"{type(self).__name__} does not support missing-target masks")

    def score(self, predictive: Distribution, y: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Scores: ``y [n, d] -> [n]``, ``y [*S, n, d] -> [*S, n]``.

        Monte Carlo scores draw a fresh reference set on every call.
        """
        joint = as_joint(predictive)
        self.check(joint)
        y = joint._check(y)
        if mask is not None:
            self.check_mask(joint)
            mask = joint._check_mask(y, mask, density=False)
        with torch.no_grad():
            return self._evaluate(joint, y, mask, self._prepare(joint))

    def _prepare(self, predictive: JointPredictive) -> _State:
        return {}

    @abstractmethod
    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        """Scores of ``y`` given the prepared ``state``."""

    def _closed_log_volume(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> Optional[Tensor]:
        """Closed-form log-volume ``[n, L]`` of the region, if any."""
        return None

    def _closed_box(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> Optional[tuple[Tensor, Tensor]]:
        """Exact bounding box ``([n, L, d], [n, L, d])``, if any."""
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class DensityScore(ConformalScore):
    r"""Negative log density, :math:`s(x, y) = -\log \hat p(y \mid x)` (DR-CP).

    The region is a density level set
    :math:`\{y : \hat p(y \mid x) \ge e^{-\hat t}\}`, the smallest-volume region
    when the predictive is correct (Lei et al. 2018; Dheur et al. 2025).  With a
    mask the score is the negative log density of the observed sub-vector, which
    needs a predictive with ``exact_marginals``.  That value depends on how many
    targets are observed (each one adds about 1.4 nats for a standard normal), so a
    region calibrated with a mask answers ``contains(y, mask=...)`` only: for a
    complete row without a mask, and for volumes, draws and boxes, calibrate on
    complete rows.  The threshold is shared across
    rows, so rows with a broad predictive get a low density level; for an
    adaptive level use :class:`HPDScore`.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import DensityScore
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> y = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        >>> torch.allclose(DensityScore().score(dist, y), -dist.log_prob(y))
        True
    """

    name = "density"
    supports_mask = True

    def check(self, predictive: JointPredictive) -> None:
        if not predictive.has_density:
            raise ValueError(
                f"DensityScore needs a predictive with a density; {predictive!r} has none"
            )

    def check_mask(self, predictive: JointPredictive) -> None:
        if not predictive.exact_marginals:
            raise ValueError(
                "DensityScore with a mask needs a predictive with exact_marginals; "
                f"{predictive!r} cannot integrate out missing targets"
            )

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        return -predictive.log_prob(y, mask)


class HPDScore(ConformalScore):
    r"""Highest-predictive-density level (HPD-split, C-HDR).

    .. math::
        s(x, y) = h(x, y) = P_{Y' \sim \hat p(\cdot \mid x)}
        \big[\hat p(Y' \mid x) > \hat p(y \mid x)\big] \in [0, 1],

    estimated from ``n_samples`` reference draws per row (ties count one half).
    The region is the HPD set of :math:`\hat p(\cdot \mid x)` with mass
    :math:`\hat t`, so its density level adapts to each row (Izbicki, Shimizu,
    Stern 2022).  The estimate is Monte Carlo: calibration and test scores must
    use the same ``n_samples``, which is why it is stored here.

    The Monte Carlo level takes only the values :math:`j / (2M)`; when the
    predictive is too narrow many calibration points sit above every draw and
    share :math:`h = 1`, and the region would then be the whole space.  Ties are
    broken deterministically by the density,

    .. math::
        s(x, y) = \hat h(x, y) + \frac{1}{2M}\Big(\tfrac12
        + \tfrac1\pi \arctan\big(-\log \hat p(y \mid x)\big)\Big),

    which is strictly increasing in :math:`-\log \hat p(y \mid x)` within a
    row (so the region is still an HPD set) and within :math:`1/(2M)` of
    :math:`\hat h`.

    Args:
        n_samples: Reference draws per row.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import HPDScore
        >>> _ = torch.manual_seed(0)
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> y = torch.tensor([[0.0, 0.0], [3.0, 3.0]])
        >>> s = HPDScore(n_samples=4000).score(dist, y)
        >>> s.round(decimals=1)  # HPD level: 0 at the mode, near 1 far out
        tensor([0., 1.])
    """

    name = "hpd"

    def __init__(self, n_samples: int = 256) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        self.n_samples = int(n_samples)

    def check(self, predictive: JointPredictive) -> None:
        if not predictive.has_density:
            raise ValueError(f"HPDScore needs a predictive with a density; {predictive!r} has none")

    def _prepare(self, predictive: JointPredictive) -> _State:
        draws = predictive.sample((self.n_samples,))
        ref = predictive.log_prob(draws)  # [M, n]
        return {"ref": ref.T.sort(dim=1).values.contiguous()}  # [n, M]

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        ref = state["ref"]
        lp = predictive.log_prob(y)
        lp2 = lp.reshape(-1, predictive.batch_size).T.to(ref).contiguous()  # [n, S]
        right = torch.searchsorted(ref, lp2, right=True)
        left = torch.searchsorted(ref, lp2)
        m = ref.shape[1]
        h = ((m - right) + 0.5 * (right - left)).to(ref.dtype) / m
        tie_break = (0.5 + torch.atan(-lp2) / math.pi) / (2 * m)
        return _like_input(h + tie_break, y)

    def __repr__(self) -> str:
        return f"HPDScore(n_samples={self.n_samples})"


class LatentScore(ConformalScore):
    r"""Latent norm, :math:`s(x, y) = \lVert T^{-1}(y; x) \rVert_2` (L-CP).

    :math:`T^{-1}` is the predictive's map to a standard-normal latent space
    (``to_latent``).  The region is the pre-image of a latent ball of radius
    :math:`\hat t`; for a Gaussian predictive it is the Mahalanobis ellipsoid.
    Exact and about a hundred times cheaper than sampling scores (Dheur et al.
    2025).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import LatentScore
        >>> dist = MultivariateNormal(torch.zeros(2, 2), 4.0 * torch.eye(2))
        >>> LatentScore().score(dist, torch.tensor([[6.0, 8.0], [0.0, 0.0]]))  # |y| / 2
        tensor([5., 0.])
    """

    name = "latent"

    def check(self, predictive: JointPredictive) -> None:
        if not predictive.has_latent:
            raise ValueError(
                f"LatentScore needs a predictive with a latent map; {predictive!r} has none"
            )

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        return torch.linalg.vector_norm(predictive.to_latent(y), dim=-1)


class MahalanobisScore(ConformalScore):
    r"""Standardized residual (ellipsoid), from the predictive mean and covariance.

    Without a mask,

    .. math::
        s(x, y) = \sqrt{(y - m)^\top \Sigma^{-1} (y - m)},
        \qquad m = \hat{\mathbb E}[Y \mid x],\ \Sigma = \widehat{\mathrm{Cov}}[Y \mid x].

    With a mask (observed set :math:`O`, :math:`k = |O|`) the quadratic form of
    the observed sub-vector is mapped through the :math:`\chi^2_k` log survival
    function,

    .. math::
        s(x, y) = -\log\Big(1 - F_{\chi^2_k}\big((y_O - m_O)^\top \Sigma_{OO}^{-1}
        (y_O - m_O)\big)\Big),

    so that rows with different numbers of observed targets share one scale
    (Braun et al. 2025, who use :math:`F_{\chi^2_k}` itself; the log survival
    function orders rows the same way but does not round to the constant 1 for
    distant rows, which tied calibration scores and made the region the whole
    space).  It is computed in double precision, with an asymptotic expansion
    far in the tail.  The guarantee then holds for test points with the
    same missingness mechanism.  A region calibrated with a mask keeps this scale
    at test time (a test row without a mask is treated as fully observed).  For
    heads whose moments are Monte Carlo the moments are drawn once per call
    (calibration) and once per region (test).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import MahalanobisScore
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> MahalanobisScore().score(dist, torch.tensor([[3.0, 4.0], [0.0, 0.0]]))  # 5 and 0
        tensor([5., 0.])
    """

    name = "mahalanobis"
    supports_mask = True
    mask_comparable = True  # every pattern is on the chi-square log-survival scale

    def _prepare(self, predictive: JointPredictive) -> _State:
        cov = predictive.covariance_matrix  # first: Monte Carlo moments then draw once for both
        mean = predictive.mean
        if torch.compiler.is_compiling():  # cannot branch on the factorization: a failure raises
            return {"mean": mean, "cov": cov, "chol": torch.linalg.cholesky(cov)}
        chol, info = torch.linalg.cholesky_ex(cov)
        singular = info != 0
        if bool(singular.any()):
            # A constant target, or fewer draws than targets: the jittered matrix is the
            # covariance of that row on both paths (the masked one factorises sub-blocks).
            chol = safe_cholesky(cov)
            cov = torch.where(singular[:, None, None], chol @ chol.mT, cov)
        return {"mean": mean, "cov": cov, "chol": chol}

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        mean, cov = state["mean"].to(y), state["cov"].to(y)
        resid = flat_draws(y) - mean  # [S, n, d]
        if mask is None:
            chol = state["chol"].to(y)
            z = torch.linalg.solve_triangular(chol, resid.permute(1, 2, 0), upper=False)
            return _like_input(z.square().sum(1).sqrt(), y)
        # Exact marginalisation of the missing targets.
        quad, k = masked_quadratic(resid, cov, mask)
        level = _chi2_neg_log_sf(quad, k)
        return torch.where(k > 0, level, torch.zeros_like(level)).reshape(y.shape[:-1])

    @staticmethod
    def _radius(threshold: Tensor, masked: bool, d: int) -> Tensor:
        if not masked:
            return threshold
        t = threshold.detach().cpu().double().clamp(min=0.0).numpy()
        r2 = torch.as_tensor(
            _chi2_isf_from_neg_log(t, d), dtype=threshold.dtype, device=threshold.device
        )
        return r2.sqrt()

    def _closed_log_volume(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> Optional[Tensor]:
        d = int(state["mean"].shape[-1])
        r = self._radius(threshold, masked, d)
        log_ball = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
        half_log_det = state["chol"].diagonal(dim1=-2, dim2=-1).log().sum(-1).to(r)
        return log_ball + d * r.log() + half_log_det.unsqueeze(-1)

    def _closed_box(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> Optional[tuple[Tensor, Tensor]]:
        d = int(state["mean"].shape[-1])
        r = self._radius(threshold, masked, d).unsqueeze(-1)  # [n, L, 1]
        mean = state["mean"].to(r).unsqueeze(1)
        half = r * state["cov"].diagonal(dim1=-2, dim2=-1).sqrt().to(r).unsqueeze(1)
        return mean - half, mean + half


class MaxResidualScore(ConformalScore):
    r"""Largest standardized absolute residual (a box with a joint guarantee).

    .. math::
        s(x, y) = \max_j \frac{\lvert y_j - m_j \rvert}{s_j},
        \qquad s_j = \sqrt{\Sigma_{jj}},

    with the maximum over observed targets only under a mask.  The region is the
    box :math:`\prod_j [m_j - \hat t s_j, m_j + \hat t s_j]`.  A maximum over
    fewer targets is smaller, so a threshold calibrated with a mask is too small for
    a complete row: such a region answers ``contains(y, mask=...)`` only, and the
    box, its volume and draws need a calibration on complete rows.  A target with
    zero predicted spread contributes 0 when its residual is 0 and ``+inf``
    otherwise.

    Why one calibrated maximum gives a *joint* guarantee:
    :math:`Y \in \text{box}` if and only if :math:`s(X, Y) \le \hat t`, and the
    conformal argument applies to that single scalar, so
    :math:`P(\text{all } d \text{ targets inside}) \ge 1 - \alpha`.  Calibrating
    each target separately at :math:`1 - \alpha` only controls each marginal;
    the probability that *all* are covered is only bounded below by
    :math:`1 - d\alpha` (Bonferroni) and falls short of :math:`1 - \alpha`
    unless the targets are perfectly dependent.

    The *max-rank* variant (rank each target's residual first, then take the
    maximum rank) needs the corrected order statistic of Schlembach, Smirnov and
    Winands (COPA 2026): the usual score-space implementation is one order
    statistic too small.  Max-rank is not implemented here.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import MaxResidualScore
        >>> cov = torch.diag(torch.tensor([1.0, 4.0, 9.0]))  # standard deviations 1, 2, 3
        >>> dist = MultivariateNormal(torch.zeros(1, 3), cov)
        >>> MaxResidualScore().score(dist, torch.tensor([[1.0, 4.0, 3.0]]))  # max(1/1, 4/2, 3/3)
        tensor([2.])
    """

    name = "max_residual"
    supports_mask = True

    def _prepare(self, predictive: JointPredictive) -> _State:
        std = predictive.variance.sqrt()  # first: Monte Carlo moments then draw once for both
        mean = predictive.mean
        return {"mean": mean, "std": std}

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        mean, std = state["mean"].to(y), state["std"].to(y)
        resid = (y - mean).abs()
        # A target with zero predicted spread: no residual is no excess (0, not 0 / 0),
        # any residual is infinitely far.
        r = torch.where(resid == 0, torch.zeros_like(resid), resid / std)
        if mask is not None:
            r = torch.where(mask, r, torch.zeros_like(r))
        return r.amax(dim=-1)

    def _closed_log_volume(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> Optional[Tensor]:
        log_std = state["std"].to(threshold).log().sum(-1, keepdim=True)  # [n, 1]
        d = int(state["std"].shape[-1])
        return d * (2.0 * threshold).log() + log_std

    def _closed_box(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> Optional[tuple[Tensor, Tensor]]:
        t = threshold.unsqueeze(-1)  # [n, L, 1]
        mean = state["mean"].to(t).unsqueeze(1)
        half = t * state["std"].to(t).unsqueeze(1)
        return mean - half, mean + half


class SampleBallScore(ConformalScore):
    r"""Distance to the nearest predictive draw (PCP; Wang et al. 2023).

    .. math::
        s(x, y) = \min_{k \le K} \lVert y - \hat Y_k \rVert_2,
        \qquad \hat Y_k \sim \hat p(\cdot \mid x),

    so the region is a union of :math:`K` balls of radius :math:`\hat t`.  It
    needs only draws (implicit generators, forests).  Monte Carlo: calibration
    draws a fresh set per call; a :class:`JointRegion` draws ``n_samples`` once
    and keeps them, so calibration and test scores are computed the same way
    and membership is deterministic.

    Args:
        n_samples: Draws per row, :math:`K`.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.joint import SampleBallScore
        >>> _ = torch.manual_seed(0)
        >>> dist = Empirical(torch.randn(200, 2, 2), event_dims=1)  # 200 draws of 2 rows
        >>> y = torch.tensor([[0.0, 0.0], [5.0, 5.0]])
        >>> s = SampleBallScore(n_samples=64).score(dist, y)
        >>> bool(s[0] < s[1])  # far from every draw scores high
        True
    """

    name = "sample_ball"

    def __init__(self, n_samples: int = 64) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        self.n_samples = int(n_samples)

    def _prepare(self, predictive: JointPredictive) -> _State:
        # Kept row-major, [n, K, d], for the batched distances below.
        return {"draws": predictive.sample((self.n_samples,)).movedim(0, 1).contiguous()}

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        draws = state["draws"].to(y)
        y3 = flat_draws(y).movedim(0, 1)  # [n, S, d]
        n, s, _ = y3.shape
        chunk = max(1, _CHUNK_ELEMS // max(1, n * draws.shape[1]))
        parts = [torch.cdist(y3[:, i : i + chunk], draws).amin(dim=-1) for i in range(0, s, chunk)]
        return _like_input(torch.cat(parts, dim=1), y)

    def __repr__(self) -> str:
        return f"SampleBallScore(n_samples={self.n_samples})"


def default_score(predictive: JointPredictive, masked: bool = False) -> ConformalScore:
    """The score of a prediction that names none (``masked``: some targets are missing)."""
    if masked or isinstance(predictive, GaussianJoint):
        return MahalanobisScore()
    return HPDScore() if predictive.has_density else SampleBallScore()


# ═══════════════════════════════════════════════════════════════════════════════
# calibration
# ═══════════════════════════════════════════════════════════════════════════════


class JointConformal:
    r"""Conformal regions of several targets, from one score of the whole vector.

    A :class:`ConformalScore` :math:`s(x, y)` is small for targets that are typical under the
    prediction. With :math:`\hat t` the :math:`\lceil (n + 1)(1 - \alpha) \rceil`-th smallest
    score of the :math:`n` calibration rows, the region of a new row is

    .. math::
        R_\alpha(x) = \{\, y : s(x, y) \le \hat t \,\}, \qquad
        P\bigl(Y_{n+1} \in R_\alpha(X_{n+1})\bigr) \ge 1 - \alpha,

    if the calibration rows and the new row are exchangeable, whatever the model. The coverage is
    that of the whole vector, on average over rows. ``groups``, ``weights`` and ``x`` work as in
    :mod:`torchregress.conformal`.

    A call returns the predictions carrying their regions:
    :func:`~torchregress.distributions.contains` tests joint membership, and
    :func:`~torchregress.distributions.interval` gives the bounding boxes where they have a closed
    form (:class:`MahalanobisScore`, :class:`MaxResidualScore`). :meth:`region` returns the
    :class:`JointRegion` itself, for volumes and draws.

    Args:
        alpha: Miscoverage rate, or several (nested regions, in that order).
        score: The conformity score. Default: :class:`MahalanobisScore` for a Gaussian (its
            ellipsoids are the sets of highest density) and for calibration rows with missing
            targets, otherwise :class:`HPDScore`, whose sets follow several modes, for a
            prediction with a density, and :class:`SampleBallScore` for draws.

    Attributes:
        score_: The score of the fit.
        threshold_: The threshold :math:`\hat t`, ``[]``; one per level for several, and a
            leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.distributions import contains, interval
        >>> from torchregress.joint import JointConformal
        >>> _ = torch.manual_seed(0)
        >>> cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
        >>> def predict(n):
        ...     return MultivariateNormal(torch.zeros(n, 2), cov)
        >>> cp = JointConformal(alpha=0.1).fit(predict(500), predict(500).sample())
        >>> out = cp(predict(2000))  # the predictions, carrying their ellipses
        >>> round(contains(out, predict(2000).sample()).float().mean().item(), 2)
        0.91
        >>> lower, upper = interval(out)  # bounding boxes
        >>> lower.shape
        torch.Size([2000, 2])

    References:
        Dheur, Fontana, Estievenart, Desobry & Ben Taieb (2025). A Unified Comparative Study
        with Generalized Conformity Scores for Multi-Output Conformal Regression. *ICML*.
        https://arxiv.org/abs/2501.10533

        Braun, Berta, Jordan & Bach (2025). Multivariate Standardized Residuals for Conformal
        Prediction. https://arxiv.org/abs/2507.20941
    """

    _fit_call = "fit(pred, y)"

    def __init__(
        self,
        alpha: Union[float, Sequence[float]] = 0.1,
        score: Optional[ConformalScore] = None,
    ) -> None:
        if not (score is None or isinstance(score, ConformalScore)):
            raise TypeError(f"score must be a ConformalScore, got {score!r}")
        self.alpha = alpha
        self.score = score
        self._alphas, self._scalar = alpha_levels(alpha)
        self.threshold_: Optional[Tensor] = None
        self.groups_: Optional[Tensor] = None
        self._calibration: Optional[Calibration] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    def _calibrate(
        self, pred: JointPredictive, y: Tensor, *, mask: Optional[Tensor] = None, **kwargs: Any
    ) -> JointConformal:
        """The thresholds of :meth:`fit`, without its checks of the calibration rows."""
        score = self.score_ = self.score or default_score(pred, mask is not None)
        score.check(pred)
        y = pred._check(y)
        if y.dim() != 2:
            raise ValueError(f"calibration y must be [n, d], got {tuple(y.shape)}")
        if mask is not None:
            score.check_mask(pred)
            mask = pred._check_mask(y, mask, density=False)
        with torch.no_grad():
            scores = score._evaluate(pred, y, mask, score._prepare(pred))
        scores = _nan_as_inf(scores)  # a failed score counts as atypical (see JointRegion)
        if mask is not None:  # rows with nothing observed say nothing
            keep = mask.any(-1).to(scores.device)
            scores = scores[keep]
            for name in ("groups", "weights", "x"):
                if kwargs.get(name) is not None:
                    value = to_tensor(kwargs[name])
                    kwargs[name] = value[keep.to(value.device)]
        cal = self._calibration = Calibration(scores, self._alphas, type(self).__name__, **kwargs)
        table = cal.table[:, :, 0]
        table = table[:, 0] if self._scalar else table
        self.groups_ = cal.group_ids
        self.threshold_ = table[0] if cal.group_ids is None else table
        self._masked = mask is not None
        self._event_dim = pred.event_dim
        return self

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: Tensor,
        *,
        mask: Optional[Tensor] = None,
        groups: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
        bandwidth: Optional[float] = None,
        rows: Optional[Tensor] = None,
    ) -> JointConformal:
        """Calibrate on held-out rows.

        Args:
            pred: Predictions of ``n`` rows that the model was not trained on.
            y: Their targets ``[n, d]``.
            mask: ``[n, d]``, ``True`` where a target is observed, for scores with
                ``supports_mask`` (and, for :class:`DensityScore`, predictions with
                ``exact_marginals``). The guarantee then holds for new rows with the same
                missingness, scored with their mask (``region.contains(y, mask=...)``). Only
                :class:`MahalanobisScore` puts all patterns on one scale, and so also gives
                regions of complete rows.
            groups: ``[n]`` integers, for one threshold per group.
            weights: ``[n]`` weights of the rows, for covariate shift: the density ratio of the
                new inputs to these inputs, on any scale.
            x: ``[n, p]`` features, for thresholds that count the rows near a new row more.
            bandwidth: Width of these neighbourhoods, in standard deviations of each feature.
                Default: ``n ** (-1 / (p + 4))``.
            rows: Integer ids of the rows, if these are what tells a repeated row, rather than
                equal predictions and targets.

        Raises:
            ValueError: If a step upstream of ``pred`` was fitted on some of these rows, or if
                they are too few for ``alpha``.
        """
        joint = self._joint(pred)
        target = joint._check(y)
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, type(self).__name__, cross_fits=False)
        self._calibrate(
            joint, target, mask=mask, groups=groups, weights=weights, x=x, bandwidth=bandwidth
        )
        assert self._calibration is not None
        self._calibration.require_bounded()
        self._rows = (keys, ids)
        return self

    def __call__(
        self,
        pred: Distribution,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> Distribution:
        """The predictions of new rows, carrying their calibrated regions.

        Args:
            pred: Predictions of ``m`` new rows.
            groups: ``[m]`` groups of the new rows, after a fit with ``groups``.
            test_weights: ``[m]`` weights of the new rows, on the scale of ``weights``.
                Default: the mean weight of the calibration rows.
            x: ``[m, p]`` features of the new rows, after a fit with ``x``.

        Raises:
            ValueError: If a region is the whole space of the targets, because too little weight
                is left to the calibration rows.
        """
        call = {"groups": groups, "test_weights": test_weights, "x": x}
        region = self._bounded_region(pred, **call)
        out = _out.with_set(pred, _out.RegionSet(region, self._alphas))
        if self._scalar:
            _out.set_level(out, self._alphas[0])
        return mark(out, pred, self, **call)

    def _joint(self, pred: Any) -> JointPredictive:
        return as_joint(pred)

    def _make_region(self, *args: Any) -> JointRegion:
        return JointRegion(*args)

    def _bounded_region(self, pred: Any, **call: Any) -> JointRegion:
        """:meth:`region`, refused when some row's region is the whole target space."""
        region = self.region(pred, **call)
        hint = _out.UNBOUNDED_HINT if call["x"] is None else _out.LOCAL_HINT
        _out.require_bounded(
            region.threshold.amax(-1), min(self._alphas), type(self).__name__, hint
        )
        return region

    def region(
        self,
        pred: Distribution,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
        x: Optional[Tensor] = None,
    ) -> JointRegion:
        """The regions themselves, for volumes, draws and bounding boxes. Takes the arguments of
        the call; a row left with too little calibration weight gets an infinite threshold."""
        if self._calibration is None:
            raise not_fitted(self, self._fit_call)
        joint = self._joint(pred)
        self.score_.check(joint)
        if joint.event_dim != self._event_dim:
            raise ValueError(
                f"calibrated on {self._event_dim} targets, but the prediction has "
                f"{joint.event_dim}: a threshold belongs to the target vector it was calibrated "
                "on (for a subset, fit on marginal(pred, dims))"
            )
        threshold = self._calibration.at(
            joint.batch_size, groups=groups, test_weights=test_weights, x=x
        )[:, :, 0]
        with torch.no_grad():
            state = self.score_._prepare(joint)
        return self._make_region(
            joint, self.score_, self.alpha, threshold, state, self._masked, self._scalar
        )


# ═══════════════════════════════════════════════════════════════════════════════
# regions
# ═══════════════════════════════════════════════════════════════════════════════


class JointRegion:
    r"""Calibrated joint regions :math:`R_\alpha(x_i) = \{y : s(x_i, y) \le t_i\}`.

    Built by :meth:`JointConformal.region`; one region per row and level.

    **Targets of interest and nuisance targets.**  To obtain a region for a
    subset of targets only (integrating out the nuisance ones), calibrate and
    build the region on ``marginal(predictive, dims)`` with targets
    ``y[:, dims]``.  The guarantee then applies to the sub-vector ``y[:, dims]``.

    Attributes:
        predictive: Predictive of the rows.
        score: The conformity score.
        alpha: Level(s), as given to :class:`JointConformal`.
        threshold: ``[n, L]`` per-row thresholds (after weights and groups).
        mask_region: Optional region used by :meth:`contains` when a mask is
            passed (set by :meth:`JointRegressor.region
            <torchregress.joint.JointRegressor.region>` when the conformal rows
            had missing targets: this region is then calibrated on complete rows
            and ``mask_region`` on the masked scores).

    A score that is ``NaN`` (a failed evaluation) counts as ``+inf``, in
    calibration and in membership alike: such a point is outside every region
    with a finite threshold and inside a region whose threshold is ``+inf``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import JointConformal, LatentScore
        >>> _ = torch.manual_seed(0)
        >>> dist = MultivariateNormal(torch.zeros(300, 2), torch.eye(2))
        >>> y_cal = dist.sample()  # [n, d]
        >>> cp = JointConformal([0.5, 0.1], LatentScore()).fit(dist, y_cal)
        >>> new = MultivariateNormal(torch.zeros(3, 2), torch.eye(2))
        >>> region = cp.region(new)  # nested 50% and 90% regions of 3 rows
        >>> region.n_levels
        2
        >>> region.contains(torch.zeros(3, 2))  # the mode is inside both levels
        tensor([[True, True],
                [True, True],
                [True, True]])
        >>> log_vol, _ = region.log_volume()  # closed form for a Gaussian latent ball
        >>> log_vol.shape
        torch.Size([3, 2])
        >>> lower, upper = region.bounding_box()
        >>> lower.shape  # [n, levels, d]
        torch.Size([3, 2, 2])
        >>> region.sample((5,), level=1).shape  # draws from inside the 90% region, [S, n, d]
        torch.Size([5, 3, 2])
    """

    def __init__(
        self,
        predictive: JointPredictive,
        score: ConformalScore,
        alpha: Union[float, Sequence[float]],
        threshold: Tensor,
        state: _State,
        masked: bool,
        scalar: bool,
    ) -> None:
        self.predictive = predictive
        self.score = score
        self.alpha = alpha
        self.threshold = threshold
        self._state = state
        self._masked = masked
        self._scalar = scalar
        self.mask_region: Optional[JointRegion] = None

    @property
    def n_levels(self) -> int:
        return int(self.threshold.shape[1])

    def _squeeze(self, out: Tensor, axis: int) -> Tensor:
        return out.select(axis, 0) if self._scalar else out

    def _level(self, level: Optional[int]) -> int:
        if level is None:
            if self.n_levels != 1:
                raise ValueError("several levels: pass level= (an index into alpha)")
            return 0
        if not 0 <= level < self.n_levels:
            raise ValueError(f"level must be in [0, {self.n_levels}), got {level}")
        return level

    def _scores(self, y: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if self._masked and mask is None:
            mask = torch.ones(
                self.predictive.batch_size,
                self.predictive.event_dim,
                dtype=torch.bool,
                device=y.device,
            )
        with torch.no_grad():
            return _nan_as_inf(self.score._evaluate(self.predictive, y, mask, self._state))

    @property
    def covers_complete_rows(self) -> bool:
        """Whether the threshold applies to complete rows.

        ``False`` for a region calibrated with a mask by a score without
        ``mask_comparable`` (:class:`DensityScore`, :class:`MaxResidualScore`): it
        answers ``contains(y, mask=...)`` only, and ``contains(y)``,
        :meth:`log_volume`, :meth:`sample` and :meth:`bounding_box` raise.
        """
        return not self._masked or self.score.mask_comparable

    def _require_complete_rows(self, what: str) -> None:
        """Refuse a complete-row use of a threshold that is only valid with a mask."""
        if not self.covers_complete_rows:
            raise ValueError(
                f"{what} needs a threshold for complete rows, but this region was calibrated "
                f"on rows with missing targets with {self.score!r}, whose values depend on how "
                "many targets are observed (on complete rows such a 90% region covered 33% "
                "in a five-target example). Pass mask= to contains(), fit on complete "
                "rows, or use MahalanobisScore, which puts every pattern on one scale."
            )

    def _inside(self, y: Tensor) -> Tensor:
        """Membership of fully observed ``y [*S, n, d]``: ``[*S, n, L]``."""
        self._require_complete_rows("membership of complete rows")
        s = self._scores(y)
        return s.unsqueeze(-1) <= self.threshold.to(s)

    def contains(self, y: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Membership: ``y [n, d] -> [n, L]``, ``[*S, n, d] -> [*S, n, L]``.

        The level axis ``L`` is dropped for a scalar ``alpha``.

        Args:
            y: Targets.
            mask: Boolean ``[n, d]`` (``True`` = observed); only for a region
                calibrated with a mask.  A row with nothing observed is inside.
        """
        y = self.predictive._check(y)
        if mask is not None and self.mask_region is not None:
            return self.mask_region.contains(y, mask)
        if mask is not None:
            if not self._masked:
                raise ValueError("this region was calibrated without a mask; pass none")
            mask = self.predictive._check_mask(y, mask, density=False)
        else:
            self._require_complete_rows("contains() without a mask")
        s = self._scores(y, mask)
        inside = s.unsqueeze(-1) <= self.threshold.to(s)
        if mask is not None:
            inside = inside | (~mask.any(-1)).unsqueeze(-1)
        return self._squeeze(inside, -1)

    def log_volume(self, n_samples: int = 1024) -> tuple[Tensor, Tensor]:
        r"""Log Lebesgue volume of each region and its standard error, ``[n]`` or ``[n, L]``.

        Closed forms for the Mahalanobis ellipsoid
        (:math:`\log V = \log V_d + d \log r + \tfrac12 \log\det\Sigma`, with
        :math:`V_d` the unit-ball volume) and the max-residual box
        (:math:`\sum_j \log(2 \hat t s_j)`); their standard error is zero.
        Otherwise importance sampling from the predictive (Dheur et al. 2025),

        .. math::
            \hat V = \frac1K \sum_{k=1}^K
            \frac{\mathbf 1[Y_k \in R]}{\hat p(Y_k \mid x)},
            \qquad Y_k \sim \hat p(\cdot \mid x),

        unbiased for the volume of :math:`R \cap \mathrm{supp}\,\hat p`, with the
        delta-method standard error
        :math:`\mathrm{se}(\log \hat V) = \mathrm{sd}(w_k) / (\sqrt K\, \bar w)`.
        When the region reaches far into the tails of :math:`\hat p` (a
        predictive that is too narrow) the weights are heavy-tailed: the
        estimate is then biased low and its standard error too small.  For
        predictives with a latent map the proposal is therefore a defensive
        mixture: one third of the draws from :math:`\hat p` and the rest from
        the push-forward of latent normals with scale 2 and 4, weighted by the
        mixture density (deterministic-mixture importance sampling, Owen and
        Zhou 2000).
        For a :class:`SampleBallScore` on a predictive without density the
        volume is estimated by uniform sampling in the bounding box of the
        balls (accurate in low ``d`` only).  ``+inf`` for an infinite threshold;
        ``-inf`` (standard error ``nan``) when no draw falls inside.
        """
        self._require_complete_rows("log_volume()")
        t = self.threshold
        closed = self.score._closed_log_volume(self._state, t, self._masked)
        if closed is not None:
            est, se = closed, torch.zeros_like(closed)
        elif self.predictive.has_density:
            est, se = self._importance_log_volume(n_samples)
        elif isinstance(self.score, SampleBallScore):
            est, se = self._box_mc_log_volume(n_samples)
        else:
            raise ValueError(
                f"no closed-form volume for {self.score!r} and {self.predictive!r} has no "
                "density for importance sampling"
            )
        infinite = torch.isinf(t) & (t > 0)
        est = torch.where(infinite.to(est.device), torch.full_like(est, math.inf), est)
        se = torch.where(infinite.to(se.device), torch.zeros_like(se), se)
        return self._squeeze(est, -1), self._squeeze(se, -1)

    def _importance_log_volume(self, n_samples: int) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            if self.predictive.has_latent:
                draws, log_q = self._latent_mixture_draws(n_samples)
            else:
                draws = self.predictive.sample((n_samples,))
                log_q = self.predictive.log_prob(draws)  # [K, n]
            inside = self._inside(draws) & torch.isfinite(log_q).unsqueeze(-1)  # [K, n, L]
        neg = (-log_q).unsqueeze(-1).expand_as(inside)
        terms = torch.where(inside, neg, torch.full_like(neg, -math.inf))
        est = torch.logsumexp(terms, dim=0) - math.log(n_samples)  # [n, L]
        ratio = (terms - est).exp()  # w_k / mean(w)
        se = ratio.std(dim=0) / math.sqrt(n_samples)
        return est, se

    def _latent_mixture_draws(self, n_samples: int) -> tuple[Tensor, Tensor]:
        r"""Draws and log proposal density for the defensive latent-scale mixture.

        Latent draws :math:`z_k \sim \mathcal N(0, c_k^2 I)` with the scales
        :math:`c \in \{1, 2, 4\}` allocated in turn (fractions :math:`\pi_c`),
        pushed through ``from_latent``.  With :math:`r^2 = \lVert z \rVert^2`,
        :math:`q(y) / \hat p(y) = \sum_c \pi_c\, c^{-d} \exp\big(r^2 (1 - c^{-2}) / 2\big)`.
        """
        probe = self.predictive.sample()
        n, d = self.predictive.batch_size, self.predictive.event_dim
        scales = torch.tensor(_IS_LATENT_SCALES, dtype=probe.dtype, device=probe.device)
        component = torch.arange(n_samples, device=probe.device) % scales.numel()
        # Actual allocation fractions keep the estimator unbiased for any K.
        log_frac = (torch.bincount(component, minlength=scales.numel()).to(probe) / n_samples).log()
        z = torch.randn(n_samples, n, d, dtype=probe.dtype, device=probe.device)
        z = z * scales[component].view(-1, 1, 1)
        draws = self.predictive.from_latent(z)
        lp = self.predictive.log_prob(draws)
        r2 = z.square().sum(-1, keepdim=True)  # [K, n, 1]
        log_ratio = torch.logsumexp(
            log_frac - d * scales.log() + 0.5 * r2 * (1.0 - scales.pow(-2)), dim=-1
        )
        return draws, lp + log_ratio

    def _box_mc_log_volume(self, n_samples: int) -> tuple[Tensor, Tensor]:
        draws = self._state["draws"]  # [n, K, d]
        n, _, d = draws.shape
        ests, ses = [], []
        for level in range(self.n_levels):
            t = self.threshold[:, level].to(draws)  # [n]
            lo = draws.amin(dim=1) - t.unsqueeze(-1)
            hi = draws.amax(dim=1) + t.unsqueeze(-1)
            u = torch.rand(n_samples, n, d, device=draws.device, dtype=draws.dtype)
            pts = lo + (hi - lo) * u  # [M, n, d]
            inside = self._scores(pts) <= t
            frac = inside.to(draws.dtype).mean(dim=0)
            ests.append((hi - lo).log().sum(-1) + frac.log())
            ses.append(((1.0 - frac) / (n_samples * frac)).sqrt())
        return torch.stack(ests, dim=-1), torch.stack(ses, dim=-1)

    def _propose(self, n_draws: int, level: int) -> tuple[Tensor, Tensor]:
        """One rejection round: candidate draws ``[B, n, d]`` and which are kept ``[B, n]``."""
        with torch.no_grad():
            draws = self.predictive.sample((n_draws,))
        return draws, self._inside(draws)[..., level]

    def sample(
        self,
        sample_shape: _size = torch.Size(),
        *,
        level: Optional[int] = None,
        max_rounds: int = 50,
    ) -> Tensor:
        """Draws ``[*sample_shape, n, d]`` from the predictive restricted to the region.

        Rejection sampling: batches of ``2 S`` predictive draws per round are
        kept when inside the region, for at most ``max_rounds`` rounds.
        Fallback when acceptance is tiny: a row that is still short is filled
        by resampling its accepted draws with replacement (no longer
        independent), and a row with no accepted draw is filled with ``nan``;
        both cases emit a ``RuntimeWarning``.

        Args:
            sample_shape: Draws per row, such as ``(S,)`` (draws first, as for a
                predictive).
            level: Index into ``alpha`` (required with several levels).
            max_rounds: Rejection rounds.
        """
        shape = sample_shape_of(sample_shape)
        n_samples = shape.numel()
        lvl = self._level(level)
        n, d = self.predictive.batch_size, self.predictive.event_dim
        out: Optional[Tensor] = None
        count: Optional[Tensor] = None
        for _ in range(max_rounds):
            draws, inside = self._propose(2 * n_samples, lvl)  # [B, n, d], [B, n]
            if out is None or count is None:
                out = torch.full(
                    (n_samples, n, d), math.nan, dtype=draws.dtype, device=draws.device
                )
                count = torch.zeros(n, dtype=torch.long, device=draws.device)
            rank = inside.long().cumsum(dim=0) - 1 + count
            keep = inside & (rank < n_samples)
            cols, rows = keep.nonzero(as_tuple=True)
            out[rank[cols, rows], rows] = draws[cols, rows]
            count = count + keep.sum(dim=0)
            if bool((count >= n_samples).all()):
                break
        assert out is not None and count is not None
        short = count < n_samples
        if bool(short.any()):
            warnings.warn(
                f"{int(short.sum())} row(s) accepted fewer than {n_samples} draws in "
                f"{max_rounds} rounds; resampling accepted draws (nan where none)",
                RuntimeWarning,
                stacklevel=2,
            )
            pos = torch.arange(n_samples, device=out.device).unsqueeze(1)
            src = torch.rand(n_samples, n, device=out.device) * count.clamp(min=1)
            src = src.long().clamp(max=n_samples - 1)
            filled = torch.gather(out, 0, src.unsqueeze(-1).expand(n_samples, n, d))
            need = (pos >= count) & (count > 0)
            out = torch.where(need.unsqueeze(-1), filled, out)
        return out.reshape(shape + (n, d))

    def bounding_box(self, n_samples: int = 2048) -> tuple[Tensor, Tensor]:
        """Lower and upper corners ``[n, d]`` (``[n, L, d]`` with several levels).

        Exact for the box and the ellipsoid.  Otherwise the coordinate-wise
        range of ``n_samples`` accepted draws (:meth:`sample`), an inner
        estimate of the true box; ``-inf``/``+inf`` for an infinite threshold.
        """
        self._require_complete_rows("bounding_box()")
        closed = self.score._closed_box(self._state, self.threshold, self._masked)
        if closed is not None:
            lower, upper = closed
        else:
            lows, ups = [], []
            for level in range(self.n_levels):
                draws = self.sample((n_samples,), level=level)
                lows.append(draws.amin(dim=0))
                ups.append(draws.amax(dim=0))
            lower, upper = torch.stack(lows, dim=1), torch.stack(ups, dim=1)
            infinite = (torch.isinf(self.threshold) & (self.threshold > 0)).unsqueeze(-1)
            infinite = infinite.to(lower.device)
            lower = torch.where(infinite, torch.full_like(lower, -math.inf), lower)
            upper = torch.where(infinite, torch.full_like(upper, math.inf), upper)
        return self._squeeze(lower, 1), self._squeeze(upper, 1)

    def __repr__(self) -> str:
        return (
            f"JointRegion(score={self.score!r}, alpha={self.alpha}, "
            f"n={self.predictive.batch_size}, d={self.predictive.event_dim})"
        )


class _CrossScore(ConformalScore):
    r"""Rank of a candidate among the out-of-fold calibration scores.

    :math:`r(y) = \sum_k \#\{i \in S_k : s_i < t_k(y)\}`, with :math:`t_k(y)` the
    score of :math:`y` under fold predictive :math:`k` (``bases[k]``).  Holds the
    fold predictives of the test rows, their prepared states and the sorted fold
    scores, so it belongs to one :class:`CrossConformalRegion`.
    """

    supports_mask = True

    def __init__(
        self,
        bases: Sequence[ConformalScore],
        fold_predictives: Sequence[JointPredictive],
        fold_states: Sequence[_State],
        fold_scores: Sequence[Tensor],
    ) -> None:
        self.bases = list(bases)
        self.mask_comparable = all(b.mask_comparable for b in self.bases)
        names = list(dict.fromkeys(b.name for b in self.bases))
        self.name = "cross-" + "/".join(names)
        self.fold_predictives = list(fold_predictives)
        self._fold_states = list(fold_states)
        self._sorted = [s.sort().values.contiguous() for s in fold_scores]

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        rank: Optional[Tensor] = None
        for base, pred, fold_state, ref in zip(
            self.bases, self.fold_predictives, self._fold_states, self._sorted
        ):
            t = _nan_as_inf(base._evaluate(pred, y.to(pred.dtype), mask, fold_state))
            below = torch.searchsorted(ref.to(t), t.contiguous(), right=False)
            rank = below if rank is None else rank + below.to(rank.device)
        assert rank is not None
        return rank.to(y.dtype)

    def __repr__(self) -> str:
        return f"_CrossScore(bases={self.bases!r})"


class CrossConformalRegion(JointRegion):
    r"""Cross-conformal regions (Vovk 2015) from ``K`` fold models.

    Every calibration row :math:`i` belongs to one fold :math:`k(i)` and is
    scored by the fold predictive that was fitted without that fold,
    :math:`s_i = s(\hat p_{k(i)}(\cdot \mid x_i), y_i)`.  A candidate :math:`y` at a
    test row :math:`x` gets the :math:`K` scores
    :math:`t_k(y) = s(\hat p_k(\cdot \mid x), y)` and the p-value

    .. math::
        p(y) = \frac{1 + \sum_{i=1}^N \mathbf 1\big[s_i \ge t_{k(i)}(y)\big]}{N + 1},
        \qquad R_\alpha(x) = \{\, y : p(y) > \alpha \,\}.

    Equivalently :math:`r(y) = \sum_k \#\{i \in S_k : s_i < t_k(y)\} \le
    \lceil (N + 1)(1 - \alpha) \rceil - 1`, which is how membership is computed:
    ``threshold`` holds that rank bound (``+inf`` when every point is inside)
    and ``score`` is the rank (``score.name`` is ``"cross-"`` and the names of the
    fold scores), whose ``score.bases`` are the conformity scores of the fold
    predictives, one per fold (they may differ: ``score="auto"`` picks per fold
    predictive).  With :math:`K = 1` this is the split conformal set.

    **Guarantee.**  Barber, Candès, Ramdas and Tibshirani (2021, Theorem 4 and
    Remark 1) prove, for exchangeable data, folds of equal size :math:`N/K` and
    a fitting procedure that treats its training rows symmetrically,

    .. math::
        P\big(Y \in R_\alpha(X)\big) \ge 1 - 2\alpha
        - \min\Big\{\frac{2(1 - 1/K)}{N/K + 1}, \frac{1 - K/N}{K + 1}\Big\}
        \ge 1 - 2\alpha - \sqrt{2/N}.

    Their proof is written for the absolute residual and uses the score only
    through comparisons of :math:`s_i` with :math:`t_{k(i)}`, so it applies to
    any score computed from the fold model.  The bound is not :math:`1 - \alpha`:
    realised coverage is typically close to :math:`1 - \alpha` (and varies less
    across data sets than a split region on a fraction of the rows), but only
    :math:`1 - 2\alpha` minus the term above is proved.

    Volumes and draws: :meth:`sample` and :meth:`bounding_box` reject draws of
    ``predictive`` (the average of the fold predictives), and :meth:`log_volume`
    importance-samples from it (densities), or samples uniformly in a box that
    encloses the union of the fold sample-ball sets (draws only).

    Args:
        predictive: Predictive of the test rows used to propose points (the
            equal-weight mixture of the fold predictives).
        score: Conformity score of the fold predictives, or one per fold.
        alpha: Miscoverage level(s).
        fold_predictives: The ``K`` fold predictives of the test rows.
        fold_scores: ``K`` one-dimensional tensors: the out-of-fold calibration
            scores of the rows of each fold (``NaN`` counts as ``+inf``).
        masked: The calibration scores were computed with a missing-target mask
            (``score.supports_mask`` required); test candidates are then scored
            as fully observed unless :meth:`contains` gets a mask.

    Attributes:
        n_calibration_: Calibration scores :math:`N` (all folds).

    Example:
        >>> import torch
        >>> from torchregress.joint import CrossConformalRegion, JointRegressor
        >>> _ = torch.manual_seed(0)
        >>> x, y = torch.randn(150, 2), torch.randn(150, 2)
        >>> model = JointRegressor("gaussian", hidden=(16,), max_epochs=10, cv=3, device="cpu")
        >>> model = model.fit(x, y)
        >>> region = model.region(x[:4], alpha=0.2)  # cross-conformal: every row calibrates
        >>> isinstance(region, CrossConformalRegion), region.contains(y[:4]).shape
        (True, torch.Size([4]))
    """

    def __init__(
        self,
        predictive: Distribution,
        score: Union[ConformalScore, Sequence[ConformalScore]],
        alpha: Union[float, Sequence[float]],
        fold_predictives: Sequence[Distribution],
        fold_scores: Sequence[Tensor],
        *,
        masked: bool = False,
    ) -> None:
        joint, folds = as_joint(predictive), [as_joint(p) for p in fold_predictives]
        if len(folds) != len(fold_scores) or not folds:
            raise ValueError("one score tensor is needed per fold predictive")
        n, d = joint.batch_size, joint.event_dim
        if any(p.batch_size != n or p.event_dim != d for p in folds):
            raise ValueError("fold predictives must have the rows and targets of predictive")
        bases = [score] * len(folds) if isinstance(score, ConformalScore) else list(score)
        if len(bases) != len(folds):
            raise ValueError("one score is needed per fold predictive")
        for base in bases:
            if masked and not base.supports_mask:
                raise ValueError(f"{type(base).__name__} does not support missing-target masks")
        alphas, scalar = alpha_levels(alpha)
        for base, pred in zip(bases, folds):
            base.check(pred)
        scores = [_nan_as_inf(s.detach().reshape(-1)) for s in fold_scores]
        with torch.no_grad():
            states = [base._prepare(pred) for base, pred in zip(bases, folds)]
        n_cal = sum(int(s.numel()) for s in scores)
        n_inf = sum(int(torch.isposinf(s).sum()) for s in scores)
        bounds = []
        for a in alphas:
            k = rank(n_cal, a)
            # r(y) <= N - n_inf for every y: the region is everything once that fits.
            bounds.append(math.inf if n_cal - n_inf <= k - 1 else float(k - 1))
        threshold = torch.tensor(bounds, dtype=joint.dtype).expand(n, len(alphas)).clone()
        cross = _CrossScore(bases, folds, states, scores)
        super().__init__(joint, cross, alpha, threshold, {}, masked, scalar)
        self.n_calibration_ = n_cal

    def log_volume(self, n_samples: int = 1024) -> tuple[Tensor, Tensor]:
        r"""Log Lebesgue volume of each region and its standard error, ``[n]`` or ``[n, L]``.

        Monte Carlo only (no closed form for a cross-conformal set).  With a
        density, importance sampling from ``predictive`` as in
        :meth:`JointRegion.log_volume` (unbiased for the part of the region
        inside its support).  For draws-only fold predictives with a
        :class:`SampleBallScore`, uniform points in a box that contains the
        region: a point farther than the largest finite score of every fold
        from that fold's draws has the largest possible rank, so it is outside
        any region with a finite threshold.  ``+inf`` for an infinite threshold.
        """
        t = self.threshold
        score = self.score
        assert isinstance(score, _CrossScore)
        if self.predictive.has_density:
            est, se = self._importance_log_volume(n_samples)
        elif all(isinstance(b, SampleBallScore) for b in score.bases):
            est, se = self._enclosing_box_log_volume(n_samples)
        else:
            raise ValueError(
                f"no volume for {score.bases!r} on {self.predictive!r}: it has no density "
                "for importance sampling"
            )
        infinite = torch.isinf(t) & (t > 0)
        est = torch.where(infinite.to(est.device), torch.full_like(est, math.inf), est)
        se = torch.where(infinite.to(se.device), torch.zeros_like(se), se)
        return self._squeeze(est, -1), self._squeeze(se, -1)

    def _enclosing_box_log_volume(self, n_samples: int) -> tuple[Tensor, Tensor]:
        score = self.score
        assert isinstance(score, _CrossScore)
        lows, highs = [], []
        for state, ref in zip(score._fold_states, score._sorted):
            finite = ref[torch.isfinite(ref)]
            if finite.numel() == 0:
                continue
            reach = float(finite.max())
            draws = state["draws"]
            lows.append(draws.amin(dim=1) - reach)
            highs.append(draws.amax(dim=1) + reach)
        n, d = self.predictive.batch_size, self.predictive.event_dim
        if not lows:  # every score infinite: the threshold is infinite too
            nan = torch.full((n, self.n_levels), math.nan)
            return nan, nan
        lo = torch.stack(lows).amin(0)
        hi = torch.stack(highs).amax(0)
        u = torch.rand(n_samples, n, d, device=lo.device, dtype=lo.dtype)
        pts = lo + (hi - lo) * u  # [S, n, d]
        inside = self._inside(pts).to(lo.dtype)  # [S, n, L]
        frac = inside.mean(dim=0)
        est = (hi - lo).log().sum(-1, keepdim=True) + frac.log()
        se = ((1.0 - frac) / (n_samples * frac)).sqrt()
        return est, se

    def __repr__(self) -> str:
        score = self.score
        assert isinstance(score, _CrossScore)
        return (
            f"CrossConformalRegion(scores={score.bases!r}, "
            f"alpha={self.alpha}, n={self.predictive.batch_size}, "
            f"d={self.predictive.event_dim})"
        )
