r"""Recalibration of joint predictive distributions on held-out rows.

``recal.fit(dist, y)`` takes the predictions and targets of calibration rows, and
``recal(dist)`` corrects any prediction of the same model:

* :class:`ScaleRecalibrator` widens or narrows each target by one factor. The cheapest
  correction, for a model that is over- or under-confident by about as much everywhere.
* :class:`~torchregress.calibration.PITCalibrator` gives each target the CDF that its
  calibration rows ask for, which corrects shapes too. It has a finite-sample guarantee.
* :class:`LatentRecalibrator` corrects how far the residuals lie from the centre, over all
  targets together (Dheur and Ben Taieb 2025).

The first two leave the dependence between targets unchanged. None gives calibration at each
individual :math:`x`: they correct what is wrong on average over the calibration rows, for test
rows exchangeable with them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, Literal, Optional

import torch
from scipy.special import gammaincinv
from torch import Tensor
from torch.distributions import Distribution
from torch.types import _size

from .._rows import mark, not_fitted, records_fit, row_keys
from .._state import _Saved
from ..distributions._recalibrated import _Spline
from ..distributions.pytree import _register
from ..utils.numerics import lbfgs, seeded, to_f64
from ._common import fixed_moment_seed, moment_draws
from .predictive import JointPredictive, as_joint, rescale

__all__ = ["LatentRecalibrator", "ScaleRecalibrator", "latent_calibration_error"]

_F64 = torch.float64
_SEED = 0  # of the draws behind the moments of a predictive without closed forms
_LOG_TINY = -700.0  # log of the smallest latent norm (exp(-700) > 0 in float64)


def _targets(joint: JointPredictive, y: Any) -> Tensor:
    """Targets ``[n, d]`` in the dtype and on the device of ``joint``."""
    y = joint._check(y)
    if y.dim() != 2:
        raise ValueError(f"y must be [n, d], got {tuple(y.shape)}")
    return y


# ═══════════════════════════════════════════════════════════════════════════════
# per-target scale
# ═══════════════════════════════════════════════════════════════════════════════


class ScaleRecalibrator(_Saved):
    r"""One scale factor per target about the centre of the prediction.

    The recalibrated distribution is the law of

    .. math::
        Y' = c(x) + s \odot \big(Y - c(x)\big), \qquad Y \sim p(\cdot \mid x),

    with factors :math:`s \in \mathbb R^d_{>0}` shared by all rows, and :math:`c(x)` the
    ``center`` of :class:`~torchregress.joint.JointPredictive`: the mean or, for a flow, the image
    of the latent origin, which costs no draws. Its density is
    :math:`\log p'(y) = \log p\big(c + (y - c) / s\big) - \sum_j \log s_j` and its covariance
    :math:`S\, \Sigma(x)\, S` with :math:`S = \mathrm{diag}(s)`. The factors are

    * ``"variance"``: :math:`s_j^2 = \frac1{n_j}\sum_i (y_{ij} - c_{ij})^2 / \mathbb E\big[
      (Y_{ij} - c_{ij})^2\big]` over the :math:`n_j` rows where target ``j`` is observed;
    * ``"nll"``: the :math:`s` with the highest log density of the calibration rows, found by
      L-BFGS on :math:`\log s`, and by a search that compares values where the density has steps,
      as between quantiles. It needs a density, and exact marginals where targets are missing.

    A target whose residuals are all zero keeps :math:`s_j = 1`.

    Args:
        objective: ``"variance"`` or ``"nll"``.
        n_samples: Draws behind the mean and variance of a prediction without closed forms.
        max_iter: L-BFGS iterations for ``"nll"``.

    Attributes:
        scale_: Fitted factors ``[d]``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import ScaleRecalibrator
        >>> _ = torch.manual_seed(0)
        >>> y = 2.0 * torch.randn(400, 2)  # the true spread is 2
        >>> too_narrow = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
        >>> recal = ScaleRecalibrator().fit(too_narrow, y)
        >>> recal.scale_.round(decimals=1)  # about 2 per target
        tensor([1.9000, 2.2000])
        >>> recal(too_narrow).batch_shape
        torch.Size([400])
    """

    def __init__(
        self,
        objective: Literal["variance", "nll"] = "variance",
        n_samples: int = 1024,
        max_iter: int = 100,
    ):
        if objective not in ("variance", "nll"):
            raise ValueError(f"objective must be 'variance' or 'nll', got {objective!r}")
        self.objective = objective
        self.n_samples, self.max_iter = int(n_samples), int(max_iter)
        self.scale_: Optional[Tensor] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @contextmanager
    def _fixed_draws(self) -> Generator[None]:
        """Moments without gradients, from draws that depend on the prediction alone."""
        with torch.no_grad(), seeded(_SEED), fixed_moment_seed(_SEED):
            with moment_draws(self.n_samples):
                yield

    @records_fit
    def fit(
        self,
        dist: Distribution,
        y: Tensor,
        mask: Optional[Tensor] = None,
        *,
        rows: Optional[Tensor] = None,
    ) -> ScaleRecalibrator:
        """Fit the factors on calibration rows: predictions ``dist``, targets ``y [n, d]`` and an
        optional boolean ``mask [n, d]`` (``True`` = observed). ``rows`` are optional integer row
        ids."""
        joint = as_joint(dist)
        y = _targets(joint, y)
        if mask is None:
            seen = torch.ones_like(y, dtype=torch.bool)
        else:
            seen = joint._check_mask(y, mask, density=self.objective == "nll")
            if not bool(seen.any(0).all()):
                raise ValueError("every target needs at least one observed calibration value")
        with self._fixed_draws():
            # The variance first: moments from draws then draw once for both.
            var = joint.variance if self.objective == "variance" else None
            centre = joint.center.detach()
            expected = 1.0 if var is None else var + (joint.mean - centre).square()
        resid = torch.where(seen, y - centre, 0.0)
        ratio = (resid.square() / expected).sum(0) / seen.sum(0)
        free = torch.isfinite(ratio) & (ratio > 0)
        scale = torch.where(free, ratio.sqrt(), 1.0)
        if self.objective == "nll":
            if not joint.has_density:
                raise ValueError("objective='nll' needs a prediction with a density")

            def loss(log_s: Tensor) -> Tensor:
                log_p = joint.log_prob(centre + resid / log_s.exp(), None if mask is None else seen)
                return -(log_p - torch.where(seen, log_s, 0.0).sum(-1)).mean()

            scale = self._minimise(loss, free.to(ratio)).exp()
        self.scale_ = scale.detach()
        self._rows = row_keys(dist, y, rows)
        return self

    def _minimise(self, loss: Callable[[Tensor], Tensor], free: Tensor) -> Tensor:
        """``log s`` with the lowest ``loss``, zero where ``free`` is (and one elsewhere)."""

        def value(log_s: Tensor) -> float:
            with torch.no_grad():
                out = float(loss(log_s))
            return out if math.isfinite(out) else math.inf

        none = torch.zeros_like(free)
        fitted = free * lbfgs(lambda t: loss(free * t), none, max_iter=self.max_iter)
        best_value, best = min(((value(t), t) for t in (fitted, none)), key=lambda pair: pair[0])

        # A density with steps, as between quantiles, has only the slope of the Jacobian. The
        # values along a common factor then show another one: search by values there.
        at = best.clone().requires_grad_()
        with torch.enable_grad():
            slope = float((free * torch.autograd.grad(loss(at), at)[0]).sum())
        rise = (value(best + 0.05 * free) - value(best - 0.05 * free)) / 0.1
        if abs(rise - slope) <= 0.1 * (float(free.sum()) + abs(slope)):
            return best
        single = torch.eye(len(free)).to(free)[free > 0] if len(free) <= 64 else []
        for size in (0.4, 0.2, 0.1, 0.05, 0.025):
            moved = True
            while moved:
                moved = False
                for step in (free, *single):
                    for trial in (best + size * step, best - size * step):
                        new = value(trial)
                        if new < best_value - 1e-9:
                            best, best_value, moved = trial, new, True
                            break
        return best

    def __call__(self, dist: Distribution) -> Distribution:
        """The law of :math:`c + s \\odot (Y - c)`, with all that ``dist`` can do. A mean that
        comes from draws always comes from the same ones, so the result is reproducible."""
        if self.scale_ is None:
            raise not_fitted(self)
        joint, d = as_joint(dist), len(self.scale_)
        if joint.event_dim != d:
            raise ValueError(f"dist has {joint.event_dim} targets, the fitted one had {d}")
        with self._fixed_draws():
            centre = joint.center.detach()
        scale = self.scale_.to(centre)
        return mark(rescale(joint, (1.0 - scale) * centre, scale), dist, self)


# ═══════════════════════════════════════════════════════════════════════════════
# latent norm
# ═══════════════════════════════════════════════════════════════════════════════


def _latent_joint(dist: Distribution) -> JointPredictive:
    joint = as_joint(dist)
    if not joint.has_latent:
        raise ValueError(f"{type(dist).__name__} has no map to a standard-normal latent space")
    return joint


def _log_norm(z: Tensor) -> Tensor:
    return to_f64(z).norm(dim=-1).log().clamp_min(_LOG_TINY)


def latent_calibration_error(dist: Distribution, y: Tensor) -> Tensor:
    r"""Latent calibration error of a predictive with a latent map (Dheur and Ben Taieb 2025).

    With :math:`L_i = \lVert T(y_i; x_i)\rVert_2` the norm of the latent residual,
    :math:`U_i = F_{\chi_d}(L_i)` is uniform for a calibrated prediction. The error is

    .. math::
        \int_0^1 \big|\hat F_U(a) - a\big|\, \mathrm da ,

    exact for the empirical CDF :math:`\hat F_U` of the ``n`` values. For a calibrated
    prediction it is about :math:`0.31/\sqrt n` (the mean absolute Brownian bridge), not zero.

    Args:
        dist: Distribution over the targets with a latent map
            (see :func:`~torchregress.joint.as_joint`): a Gaussian, independent targets, a flow.
        y: Targets ``[n, d]``.

    Returns:
        A float64 scalar.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import latent_calibration_error
        >>> _ = torch.manual_seed(0)
        >>> pred = MultivariateNormal(torch.zeros(2000, 2), torch.eye(2))
        >>> calibrated = latent_calibration_error(pred, torch.randn(2000, 2))
        >>> too_wide = latent_calibration_error(pred, 0.5 * torch.randn(2000, 2))
        >>> round(calibrated.item(), 2), round(too_wide.item(), 2)
        (0.01, 0.29)
    """
    joint = _latent_joint(dist)
    y = _targets(joint, y)
    with torch.no_grad():
        squared = to_f64(joint.to_latent(y)).square().sum(-1)
    half_d = torch.full((), 0.5 * joint.event_dim, dtype=_F64, device=squared.device)
    u = torch.special.gammainc(half_d, 0.5 * squared).sort().values  # the chi-square CDF
    edges = torch.cat([u.new_zeros(1), u, u.new_ones(1)])
    level = torch.arange(len(u) + 1, device=u.device, dtype=_F64) / len(u)

    def antiderivative(a: Tensor) -> Tensor:  # d/da [0.5 (a - c)|a - c|] = |a - c|
        return 0.5 * (a - level) * (a - level).abs()

    return (antiderivative(edges[1:]) - antiderivative(edges[:-1])).sum()


class LatentRecalibratedJoint(JointPredictive):
    r"""A predictive whose latent norm went through an increasing map :math:`r`.

    With :math:`T` the latent map of ``base`` and
    :math:`R(z) = r(\lVert z\rVert)\, z / \lVert z\rVert`, it is the law of
    :math:`T^{-1}(R(Z))` for :math:`Z \sim \mathcal N(0, I_d)`, with latent map
    :math:`R^{-1} \circ T`. The radial map stretches one direction by :math:`r'(l)` and
    :math:`d - 1` by :math:`r(l) / l`, so with :math:`l' = \lVert T(y)\rVert` and
    :math:`l = r^{-1}(l')`

    .. math::
        \log f'(y) = \log f(y) - \tfrac12(l^2 - l'^2) - (d - 1)\log\frac{l'}{l} - \log r'(l).

    ``spline`` holds :math:`g` in :math:`\log r = g(\log l)`, where the last two terms are
    :math:`-d \log(l' / l) - \log g'(\log l)`.
    """

    has_latent = True

    def __init__(self, base: JointPredictive, spline: _Spline) -> None:
        self.base, self.spline = base, spline
        super().__init__(base.batch_shape, base.event_shape)
        self.has_density = base.has_density

    def _radial(self, z: Tensor, inverse: bool) -> Tensor:
        log_norm = _log_norm(z)
        ratio = (self.spline(log_norm, inverse)[0] - log_norm).exp()
        return (to_f64(z) * ratio.unsqueeze(-1)).to(z)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        z = torch.randn(self._extended_shape(sample_shape), device=self.device, dtype=self.dtype)
        with torch.no_grad():
            return self.from_latent(z)

    def to_latent(self, y: Tensor) -> Tensor:
        return self._radial(self.base.to_latent(self._check(y)), inverse=True)

    def from_latent(self, z: Tensor) -> Tensor:
        return self.base.from_latent(self._radial(self._check(z), inverse=False))

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        y = self._check(value)
        if mask is not None:
            self._check_mask(y, mask)  # raises: a radial map mixes the targets
        log_new = _log_norm(self.base.to_latent(y))
        log_old, log_slope = self.spline(log_new, inverse=True)
        change = 0.5 * ((2.0 * log_new).exp() - (2.0 * log_old).exp())
        change = change - self.event_dim * (log_new - log_old) - log_slope
        return self.base.log_prob(y) + change.to(y)


_register(
    LatentRecalibratedJoint,
    lambda d: (("base",), [d.base], d.spline),
    lambda c, spline: LatentRecalibratedJoint(c[0], spline),
    dump=lambda spline: spline.args,
    load=lambda args: _Spline(*args),
)


class LatentRecalibrator(_Saved):
    r"""Recalibrates the norm of the latent residuals (Dheur and Ben Taieb 2025).

    For a prediction with a latent map :math:`T` to a standard normal, the norm
    :math:`L = \lVert T(Y; X)\rVert_2` follows the :math:`\chi_d` distribution when the
    prediction is calibrated. ``fit`` estimates the CDF :math:`\hat F_L` of :math:`L` on
    calibration rows, and the recalibrated distribution is the law of

    .. math::
        T^{-1}\!\left(r(\lVert Z\rVert)\,\frac{Z}{\lVert Z\rVert}\right), \quad
        Z \sim \mathcal N(0, I_d), \qquad r(l) = \hat F_L^{-1}\big(F_{\chi_d}(l)\big),

    whose latent norm has CDF :math:`\hat F_L`. It keeps the density and the latent map. In
    :math:`\log l` and :math:`\log r`, the map is a monotone rational-quadratic spline through
    the :math:`\chi_d` quantiles and the empirical ones at levels :math:`(k + \tfrac12) / K`,
    linear (a power law) beyond them.

    The map is radial: it corrects over- and under-confidence and the weight of the tails, not
    the direction or shape of the residuals, and it is fitted on average over :math:`x`.
    :func:`latent_calibration_error` measures what it corrects.

    Args:
        n_knots: Number of knots :math:`K`. Default :math:`n^{1/3} / 2`, between 4 and 20. The
            noise of the density grows like :math:`\sqrt{K / n}`.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import LatentRecalibrator, latent_calibration_error
        >>> _ = torch.manual_seed(0)
        >>> y = 1.5 * torch.randn(400, 2)
        >>> pred = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
        >>> recal = LatentRecalibrator().fit(pred, y)
        >>> before, after = (latent_calibration_error(d, y) for d in (pred, recal(pred)))
        >>> bool(after < before)
        True

    References:
        - Dheur, V., & Ben Taieb, S. (2025). Multivariate Latent Recalibration for Conditional
          Normalizing Flows. *NeurIPS*. https://arxiv.org/abs/2505.16636
    """

    def __init__(self, n_knots: Optional[int] = None) -> None:
        if n_knots is not None and n_knots < 2:
            raise ValueError("n_knots must be at least 2")
        self.n_knots = n_knots
        self.spline_: Optional[_Spline] = None
        self._rows: tuple[Optional[Tensor], Optional[Tensor]] = (None, None)

    @records_fit
    def fit(
        self, dist: Distribution, y: Tensor, *, rows: Optional[Tensor] = None
    ) -> LatentRecalibrator:
        """Fit ``r`` on calibration rows ``y [n, d]`` (``rows``: optional integer row ids)."""
        joint = _latent_joint(dist)
        y = _targets(joint, y)
        with torch.no_grad():
            log_norm = _log_norm(joint.to_latent(y))
        k = self.n_knots or min(20, max(4, round(0.5 * len(y) ** (1.0 / 3.0))))
        levels = (torch.arange(k, dtype=_F64) + 0.5) / k
        expected = 2.0 * torch.as_tensor(gammaincinv(0.5 * joint.event_dim, levels.numpy()))
        found = torch.quantile(log_norm, levels.to(log_norm.device)).cpu()
        step = 1e-9 * torch.arange(k, dtype=_F64)  # repeated norms: keep it increasing
        found = torch.cummax(found - step, dim=0).values + step
        self.spline_ = _Spline(0.5 * expected.log(), found)
        self._rows = row_keys(dist, y, rows)
        return self

    def __call__(self, dist: Distribution) -> Distribution:
        """The recalibrated distribution, with a density where ``dist`` has one."""
        if self.spline_ is None:
            raise not_fitted(self)
        return mark(LatentRecalibratedJoint(_latent_joint(dist), self.spline_), dist, self)
