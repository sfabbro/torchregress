"""Conformal regions of a super-level-set model (Braun, Jordan & Bach 2026)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.types import _size

from ..distributions.pytree import _register
from ..losses.sls import SLSLoss
from ..utils.validation import to_tensor
from .predictive import JointPredictive
from .regions import ConformalScore, JointConformal, JointRegion, _State

__all__ = ["SLSConformal"]


class _Contexts(JointPredictive):
    """The rows of a super-level-set model: their contexts, and no distribution."""

    def __init__(self, context: Tensor, n_targets: int) -> None:
        self.context = context
        super().__init__(context.shape[:1], torch.Size([n_targets]), validate_args=False)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        raise NotImplementedError(
            "a super-level-set model has regions but no predictive distribution; "
            "region.sample draws from inside them"
        )


_register(
    _Contexts, lambda d: (("context",), [d.context], d.event_dim), lambda c, d: _Contexts(c[0], d)
)


class _FrontierScore(ConformalScore):
    """The frontier of a target in units of the level learned for its row."""

    name = "sls"

    def __init__(self, loss: SLSLoss) -> None:
        self.loss = loss

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        assert isinstance(predictive, _Contexts)
        return self.loss.frontier(predictive.context, y) / self.loss.level(predictive.context)

    def __repr__(self) -> str:
        return "SLSFrontier()"


class _FrontierRegion(JointRegion):
    """Super-level sets: volumes and draws come from the geometry of the frontier.

    Each component of the frontier is an ellipsoid bent by a volume-preserving flow, so its
    level set has a volume in closed form, and uniform points of the ellipsoid pulled back
    through the flow are uniform in the set. The soft minimum of several components lies above
    the smallest, so the region lies inside the union of their sets.
    """

    def _pieces(self, level: int) -> tuple[Tensor, Tensor]:
        """Squared radius and log volume ``[K, n]`` of the set of each component."""
        assert isinstance(self.predictive, _Contexts) and isinstance(self.score, _FrontierScore)
        loss, context, d = self.score.loss, self.predictive.context, self.predictive.event_dim
        edge = self.threshold[:, level].to(context) * loss.level(context)
        log_radius = edge.log() + 2.0 / d * loss.log_weights(context).mT
        factors = torch.stack([c.ellipsoid(context)[1] for c in loss.components])  # type: ignore[operator]
        half_log_det = factors.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        log_ball = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
        return log_radius.exp(), log_ball + 0.5 * d * log_radius - half_log_det

    def _directions(self, n_draws: int) -> Tensor:
        """Uniform points ``[B, n, d]`` of the unit sphere."""
        assert isinstance(self.predictive, _Contexts)
        context = self.predictive.context
        shape = (n_draws, context.shape[0], self.predictive.event_dim)
        return F.normalize(torch.randn(shape, dtype=context.dtype, device=context.device), dim=-1)

    def _place(self, points: Tensor, k: int, radius: Tensor) -> Tensor:
        """The map of the unit ball ``[B, n, d]`` onto the set of component ``k``."""
        assert isinstance(self.predictive, _Contexts) and isinstance(self.score, _FrontierScore)
        context, component = self.predictive.context, self.score.loss.components[k]
        centre, factor = component.ellipsoid(context)  # type: ignore[operator]
        z = torch.linalg.solve_triangular(factor.mT, points.unsqueeze(-1), upper=True)
        z = centre + radius.sqrt().unsqueeze(-1) * z.squeeze(-1)
        return component.pull(z, context)  # type: ignore[operator, no-any-return]

    def _draw_union(self, n_draws: int, level: int) -> tuple[Tensor, Tensor, Tensor]:
        """Uniform points ``[B, n, d]`` of the union of the sets, a component chosen by its
        volume; how many sets hold each, ``[B, n]``; and the log volumes ``[K, n]``."""
        assert isinstance(self.predictive, _Contexts) and isinstance(self.score, _FrontierScore)
        context, components = self.predictive.context, self.score.loss.components
        radius, log_volume = self._pieces(level)
        share = torch.softmax(torch.nan_to_num(log_volume, posinf=0.0).mT, dim=-1)
        pick = torch.multinomial(share, n_draws, replacement=True).mT
        ball = self._directions(n_draws)
        ball = ball * torch.rand_like(ball[..., :1]) ** (1.0 / ball.shape[-1])
        draws, count = torch.zeros_like(ball), torch.zeros_like(ball[..., 0])
        for k in range(len(components)):
            y = self._place(ball, k, radius[k])
            draws = torch.where((pick == k).unsqueeze(-1), y, draws)
        for k, component in enumerate(components):
            count = count + (component(draws, context)[0] <= radius[k]).to(count)
        return draws, count.clamp_min(1.0), log_volume

    def _propose(self, n_draws: int, level: int) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            draws, count, _ = self._draw_union(n_draws, level)
        kept = torch.rand_like(count) < 1.0 / count  # else points in several sets count twice
        bounded = torch.isfinite(self.threshold[:, level]).to(kept.device)
        return draws, self._inside(draws)[..., level] & kept & bounded

    def bounding_box(self, n_samples: int = 512) -> tuple[Tensor, Tensor]:
        """Lower and upper corners, as for any :class:`JointRegion`.

        The region of one component is the image of a ball, so ``n_samples`` points of its
        boundary give the box. Several components need draws from inside the region.
        """
        assert isinstance(self.score, _FrontierScore)
        if len(self.score.loss.components) > 1:
            return super().bounding_box(n_samples)
        with torch.no_grad():
            sphere = self._directions(n_samples)
            edges = [self._place(sphere, 0, self._pieces(i)[0][0]) for i in range(self.n_levels)]
        edge = torch.stack(edges, dim=2)  # [B, n, L, d]
        unbounded = torch.isinf(self.threshold).unsqueeze(-1).to(edge.device)
        lower = torch.where(unbounded, -math.inf, edge.amin(dim=0))
        upper = torch.where(unbounded, math.inf, edge.amax(dim=0))
        return self._squeeze(lower, 1), self._squeeze(upper, 1)

    def log_volume(self, n_samples: int = 1024) -> tuple[Tensor, Tensor]:
        """Log volume of each region and its standard error, ``[n]`` or ``[n, L]``.

        Exact for one component. For several, the unbiased estimate from ``n_samples`` uniform
        points of the union of their sets.
        """
        estimates, errors = [], []
        for level in range(self.n_levels):
            with torch.no_grad():
                estimate = self._pieces(level)[1]
                error = torch.zeros_like(estimate[0])
                if len(estimate) > 1:
                    draws, count, estimate = self._draw_union(n_samples, level)
                    weight = self._inside(draws)[..., level] / count
                    error = weight.std(0) / (math.sqrt(n_samples) * weight.mean(0))
                    estimate = torch.logsumexp(estimate, 0, keepdim=True) + weight.mean(0).log()
            unbounded = torch.isinf(self.threshold[:, level]).to(error.device)
            estimates.append(torch.where(unbounded, math.inf, estimate[0]))
            errors.append(torch.where(unbounded, 0.0, error))
        return self._squeeze(torch.stack(estimates, -1), -1), self._squeeze(
            torch.stack(errors, -1), -1
        )


class SLSConformal(JointConformal):
    r"""Conformal regions of a trained :class:`~torchregress.losses.SLSLoss`.

    The loss learns a frontier :math:`G(c, y)` and the level :math:`q(c)` that should hold
    :math:`1 - \alpha` of the targets of a row with context :math:`c`. ``fit(x, y)`` finds on
    held-out rows the factor :math:`r` by which that level must grow, the conformal quantile
    of :math:`G(c, y) / q(c)`, and ``cp(x)`` returns the regions

    .. math:: R(c) = \{\, y : G(c, y) \le r\, q(c) \,\},

    which hold a new target with probability at least :math:`1 - \alpha` on average over rows
    exchangeable with the calibration rows. Groups and weights work as in
    :class:`JointConformal`.

    A super-level-set model has regions but no predictive distribution, so both calls take its
    contexts ``x`` (what the loss was trained on) in the place of a distribution, and the call
    returns the :class:`JointRegion` itself: ``contains``, ``log_volume``, ``sample`` (uniform in
    the region) and ``bounding_box``. The volume is exact for one component and an unbiased
    estimate for several.

    Args:
        loss: The trained loss.
        alpha: Miscoverage level, or several. Default: the level the loss was trained for.

    Example:
        >>> import torch
        >>> from torchregress.joint import SLSConformal
        >>> from torchregress.losses import SLSLoss
        >>> _ = torch.manual_seed(0)
        >>> loss_fn = SLSLoss(n_targets=2, context_dim=8, hidden_dim=16)  # train it first
        >>> x, y = torch.randn(200, 8), torch.randn(200, 2)  # held-out rows
        >>> region = SLSConformal(loss_fn).fit(x, y)(torch.randn(5, 8))  # 90% regions
        >>> region.contains(torch.zeros(5, 2)).shape, region.sample((100,)).shape
        (torch.Size([5]), torch.Size([100, 5, 2]))
        >>> log_volume, standard_error = region.log_volume()
        >>> bool((standard_error == 0).all())  # exact
        True

    Reference:
        Braun, Jordan & Bach (2026), "Super-Level-Set Regression: Conditional Quantiles via
        Volume Minimization", arXiv:2605.06210.
    """

    _fit_call = "fit(x, y)"

    def __init__(
        self, loss: SLSLoss, alpha: Optional[Union[float, Sequence[float]]] = None
    ) -> None:
        super().__init__(loss.alpha if alpha is None else alpha, _FrontierScore(loss))
        self.loss = loss

    def _joint(self, predictive: Any) -> JointPredictive:
        context = to_tensor(predictive).to(next(self.loss.parameters()))
        if context.dim() != 2 or context.shape[1] != self.loss.context_dim:
            raise ValueError(
                f"SLSConformal takes contexts [n, {self.loss.context_dim}], "
                f"got {tuple(context.shape)}"
            )
        return _Contexts(context, self.loss.n_targets)

    def _make_region(self, *args: Any) -> JointRegion:
        return _FrontierRegion(*args)

    def __call__(  # type: ignore[override]
        self,
        x: Any,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Optional[Tensor] = None,
    ) -> JointRegion:
        """The calibrated regions of rows with contexts ``x [m, C]``.

        Args:
            x: Contexts of the new rows.
            groups: ``[m]`` groups of the new rows, after a fit with ``groups``.
            test_weights: ``[m]`` weights of the new rows, on the scale of ``weights``.
                Default: the mean weight of the calibration rows.
        """
        return self._bounded_region(x, groups=groups, test_weights=test_weights, x=None)
